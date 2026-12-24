"""Audit every Stage 5 sample and export a configurable training-label index."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

from stage1_2_data_audit import DEFAULT_CONFIG, read_csv, require
from radar_cappi import CRS_GRID
from radar_inventory import OUT
from stage5_dataset_build import DEFAULT_OUT, MASKS, OUTCOMES, SCHEMA, compatible_run, data_status, nominal_slots, sample_paths, sha256
from pipeline_utils import atomic_csv, atomic_json, day_range

QA_OUT = OUT / "rework_stage6"
FILTER_THRESHOLDS = (0, 0.001, 0.01, 0.05, 0.10)


def json_file(path):
    return json.loads(path.read_bytes())


def utc(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() == timedelta(0), f"Timestamp is not UTC: {value}")
    return parsed


def validate_metadata(row, info, config, provenance):
    identity = info["identity"]
    slot, day = row["sat_slot"], row["date_utc"]
    require(identity["schema_version"] == SCHEMA and identity["sample_id"] == row["sample_id"] == slot
            and identity["date_utc"] == day, "Sample ID, schema or date mismatch")
    run = {key: identity[key] for key in ("versions", "config_sha256")}
    require(compatible_run(run, provenance), "Incompatible dataset provenance")
    for key, value in config["grid"].items():
        require(identity["grid"][key] == value, f"Grid setting mismatch: {key}")
    grid = identity["grid"]
    require(grid["y_orientation"] == "south_to_north" and CRS.from_wkt(grid["crs_wkt"]) == CRS_GRID
            and grid["coordinate_units"] == {"x": "m", "y": "m", "latitude": "degrees_north", "longitude": "degrees_east"},
            "Grid CRS, orientation or units mismatch")
    radar = identity["radar"]
    require(radar["cappi"] == config["radar"] and radar["dtype"] == "float32"
            and radar["mask_source"] in ("CAPPI", "RAW_reconstructed_and_verified"), "Radar settings, dtype or mask provenance mismatch")
    for field in ("radar_file", "radar_start_utc", "radar_end_utc"):
        require(radar[field] == row[field], f"Radar metadata disagrees with index: {field}")
    ahi, expected = identity["himawari"], config["himawari"]
    require(ahi["sat_slot"] == slot and ahi["nominal_frame_time_utc"] == row["nominal_frame_time_utc"]
            and ahi["dtype"] == "float32", "Himawari frame ID, nominal time or dtype mismatch")
    require(all(ahi[k] == expected[k] for k in ("units", "channels", "segments"))
            and ahi["resampling"] == expected["resampling_final"], "Himawari channels, segments, units or resampling mismatch")
    require(ahi["scanline_time_utc"] is None and ahi["scanline_time_status"] == "not_extracted", "Unexpected scanline time metadata")
    nominal = utc(row["nominal_frame_time_utc"])
    require(nominal.strftime("%Y%m%d_%H%M") == slot and nominal.second == nominal.microsecond == 0, "Nominal time disagrees with slot")
    matching = identity["matching"]
    require(all(matching[k] == v for k, v in config["matching"].items()) and row["time_basis"] == matching["time_basis"],
            "Matching settings or time basis mismatch")
    window = ahi[matching["time_basis"]]
    require(window == {"start": row["sat_obs_start_utc"], "end": row["sat_obs_end_utc"]}, "Himawari window disagrees with index")
    sat_start, sat_end = utc(window["start"]), utc(window["end"])
    radar_start, radar_end = utc(radar["radar_start_utc"]), utc(radar["radar_end_utc"])
    require(nominal <= sat_start < sat_end <= nominal + timedelta(minutes=10), "Invalid Himawari observation window")
    require(radar_start < radar_end and radar_start.date() == radar_end.date() == nominal.date(), "Invalid radar observation window")
    starts, ends, names = [], [], []
    for segment in ahi["segment_windows"]:
        start, end = utc(segment["start_utc"]), utc(segment["end_utc"])
        source = f"HS_H09_{slot}_{segment['channel']}_FLDK_R20_S{segment['segment']}10.DAT.bz2"
        require(sat_start <= start < end <= sat_end and segment["source"] == source, "Invalid segment time or source name")
        starts.append(start)
        ends.append(end)
        names.append(source)
    expected_names = {f"HS_H09_{slot}_{c}_FLDK_R20_S{s}10.DAT.bz2" for c in ahi["channels"] for s in ahi["segments"]}
    require(len(names) == len(expected_names) and set(names) == expected_names and min(starts) == sat_start and max(ends) == sat_end,
            "Segment list or aggregate observation window mismatch")
    require(Counter(Path(s["path"]).name for s in ahi["sources"]) == Counter(names), "Source path list disagrees with segment list")
    overlap = (min(sat_end, radar_end) - max(sat_start, radar_start)).total_seconds()
    delta = abs(((sat_start - radar_start) + (sat_end - radar_end)).total_seconds()) / 2
    require(overlap > 0 and delta <= matching["max_midpoint_difference_seconds"] and int(row["candidate_count"]) > 0, "Temporal eligibility rule failed")
    for key, value in (("overlap_sec", overlap), ("midpoint_diff_sec", delta)):
        require(abs(matching[key] - value) < 1e-9 and abs(float(row[key]) - value) < 1e-9, f"Incorrect {key}")
    require(identity["quality_rule"] == config["quality"], "Quality policy mismatch")
    return tuple(sorted(names)), delta, overlap


def target_coordinates(grid):
    ny, nx = grid["shape_yx"]
    x, y = ((np.arange(n) - (n - 1) / 2) * grid["cell_m"] for n in (nx, ny))
    lon, lat = Transformer.from_crs(CRS_GRID, 4326, always_xy=True).transform(*np.meshgrid(x, y))
    return {"x": x, "y": y, "latitude": lat, "longitude": lon}


def read_arrays(path, expected_sha, slot, channels, coordinates):
    # Read a sample once from disk and use the same ZIP payload for hash and arrays.
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_sha, "NPZ SHA-256 mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        expected = {"sample_id", "channels", "DBZH", "brightness_temperature", "brightness_temperature_valid_mask", *MASKS, *coordinates}
        require(set(archive.files) == expected and len(archive.files) == len(expected), "NPZ variable set mismatch")
        values = {name: archive[name] for name in expected}
    require(values["sample_id"].shape == () and values["sample_id"].item() == slot, "NPZ sample ID mismatch")
    require(values["channels"].tolist() == channels, "NPZ channel order mismatch")
    for key, value in coordinates.items():
        actual = values[key]
        require(actual.shape == value.shape and actual.dtype == np.float64 and np.allclose(actual, value, rtol=0, atol=1e-6),
                f"Invalid grid coordinate: {key}")
    shape = coordinates["latitude"].shape
    dbzh, bt = values["DBZH"], values["brightness_temperature"]
    require(dbzh.shape == shape and bt.shape == (len(channels), *shape)
            and dbzh.dtype == bt.dtype == np.float32, "Radar or temperature shape/dtype mismatch")
    require(not np.isinf(dbzh).any() and not np.isinf(bt).any(), "Infinite radar or satellite value")
    for key in MASKS:
        mask = values[key]
        require(mask.shape == shape and mask.dtype == np.uint8 and mask.max() <= 1, f"Invalid binary radar mask: {key}")
    obs, beam, valid = (values[k] for k in MASKS)
    require(np.array_equal(valid, np.isfinite(dbzh)) and not (valid > beam).any() and not (beam > obs).any(), "Inconsistent radar masks")
    sat_mask = values["brightness_temperature_valid_mask"]
    require(sat_mask.dtype == np.uint8 and np.array_equal(sat_mask, np.isfinite(bt)), "Inconsistent Himawari mask")
    valid_pixels = int(valid.sum())
    return {"radar_valid_pixels": valid_pixels, "radar_valid_fraction": valid_pixels / valid.size,
            "radar_observed_pixels": int(obs.sum()), "beam_support_pixels": int(beam.sum()),
            "dbzh_min": float(np.nanmin(dbzh)) if valid_pixels else "", "dbzh_max": float(np.nanmax(dbzh)) if valid_pixels else "",
            **{f"{name}_valid_pixels": int(sat_mask[i].sum()) for i, name in enumerate(channels)}}


def eligible(row, threshold):
    return row["radar_valid_pixels"] > 0 and row["radar_valid_fraction"] >= threshold


def validate_sample(root, row, config, provenance, coordinates):
    npz, sidecar = sample_paths(root, row["sat_slot"])
    for path, key in ((npz, "npz_path"), (sidecar, "json_path")):
        require(path.relative_to(root).as_posix() == row[key], f"Unexpected {key}")
    info = json_file(sidecar)
    sources, delta, overlap = validate_metadata(row, info, config, provenance)
    metrics = read_arrays(npz, info["npz_sha256"], row["sat_slot"], config["himawari"]["channels"], coordinates)
    pixels, fraction = metrics["radar_valid_pixels"], metrics["radar_valid_fraction"]
    flag = data_status(pixels, config["quality"])
    require(pixels == int(row["radar_valid_pixels"]) == info["quality"]["radar_valid_pixels"]
            and fraction == float(row["radar_valid_fraction"]) == info["quality"]["radar_valid_fraction"]
            and flag == row["data_status"] == info["quality"]["data_status"], "Radar coverage disagrees with metadata or index")
    return sources, {**{key: row[key] for key in ("sample_id", "date_utc", "sat_slot", "nominal_frame_time_utc", "radar_file",
                                                "radar_start_utc", "radar_end_utc", "npz_path", "json_path")},
                     "midpoint_diff_sec": delta, "overlap_sec": overlap, "data_status": flag, **metrics}


def check_index(root, rows, days, errors):
    def check(test, detail):
        if not test:
            errors.append(detail)

    slots = Counter(row["sat_slot"] for row in rows)
    expected = [slot for day in days for slot in nominal_slots(day)]
    check(slots == Counter(expected), "Index does not contain exactly one row for every nominal slot in the period")
    check(all(row["status"] in OUTCOMES and row["date_utc"] == f"{row['sat_slot'][:4]}-{row['sat_slot'][4:6]}-{row['sat_slot'][6:8]}"
              and row["sample_id"] == row["sat_slot"] for row in rows), "Invalid index status, date or sample ID")
    good = [row for row in rows if row["status"] == "success"]
    check(len({row["radar_file"] for row in good}) == len(good), "Radar file reused in multiple pairs")
    check(not any(row["npz_path"] or row["json_path"] for row in rows if row["status"] != "success"),
          "Unsuccessful rows must have empty artifact paths")
    for key, extension in (("npz_path", "npz"), ("json_path", "json")):
        actual = {f.relative_to(root).as_posix() for f in (root / "samples").glob(f"*/*.{extension}")}
        declared = {row[key] for row in good}
        check(len(declared) == len(good) and declared == actual,
              f"{extension}: {len(declared - actual)} missing, {len(actual - declared)} unindexed, {len(good) - len(declared)} repeated paths")
    for status in OUTCOMES:
        check(read_csv(root / "logs" / f"{status}.csv") == [r for r in rows if r["status"] == status], f"{status} log disagrees with index")
    radar = read_csv(root / "logs" / "radar.csv")
    summary = read_csv(root / "daily_summary.csv")
    check(Counter(row["date_utc"] for row in summary) == Counter(days), "Daily summary has missing or repeated dates")
    check(not list((root / "logs/day_errors").glob("*.json")), "Run still has unresolved daily errors")
    month_index, month_radar = [], []
    for day in days:
        day_index = root / "index_by_day" / f"{day}.csv"
        day_radar = root / "radar_by_day" / f"{day}.csv"
        check(day_index.is_file() and day_radar.is_file(), f"{day}: daily index or radar log is missing")
        if day_index.is_file() and day_radar.is_file():
            month_index.extend(read_csv(day_index))
            month_radar.extend(read_csv(day_radar))
    check(month_index == rows and month_radar == radar, "Combined indexes disagree with daily indexes")
    for entry in summary:
        day = entry["date_utc"]
        day_rows = [row for row in rows if row["date_utc"] == day]
        count = Counter(row["status"] for row in day_rows)
        flags = Counter(row["data_status"] for row in day_rows)
        radar_count = Counter(row["status"] for row in radar if row["date_utc"] == day)
        expected_counts = {"target_frames": len(day_rows), **{k: count[k] for k in OUTCOMES},
                           "radar_read_error": radar_count["read_error"], "radar_unmatched": radar_count["unmatched"],
                           "zero_valid_dbzh": flags["zero_valid_dbzh"], "low_valid_fraction": flags["low_valid_fraction"]}
        check(all(int(entry[key]) == value for key, value in expected_counts.items()), f"{day}: summary counts disagree with logs or index")


def distribution(values):
    if not values:
        return {}
    return dict(zip(("min", "p05", "median", "p95", "max"), np.quantile(values, [0, .05, .5, .95, 1]).tolist()))


def filter_statistics(rows, thresholds, grid_cells):
    total_pixels = sum(r["radar_valid_pixels"] for r in rows)
    return [{"min_valid_fraction": threshold, "min_valid_pixels": max(1, int(np.ceil(threshold * grid_cells))),
             "eligible_samples": len(keep), "audited_samples": len(rows),
             "sample_retention_fraction": len(keep) / len(rows) if rows else None,
             "eligible_label_pixels": sum(r["radar_valid_pixels"] for r in keep), "audited_label_pixels": total_pixels,
             "label_pixel_retention_fraction": sum(r["radar_valid_pixels"] for r in keep) / total_pixels if total_pixels else None}
            for threshold in thresholds for keep in [[row for row in rows if eligible(row, threshold)]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out-dir", type=Path, default=QA_OUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--min-valid-fraction", type=float, default=0.001, help="Minimum grid fraction of valid target DBZH; zero-label targets are always excluded")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.min_valid_fraction <= 1 or args.workers < 1:
        parser.error("Use a fraction between 0 and 1 and a positive worker count")
    root, out = args.input_dir.resolve(), args.out_dir.resolve()
    if out.is_relative_to(root) or root.is_relative_to(out):
        parser.error("Use an output directory separate from the Stage 5 dataset")
    config, provenance = json_file(args.config), json_file(root / "provenance.json")
    require(provenance["config_sha256"] == sha256(args.config), "Config SHA-256 differs from dataset provenance")
    days = day_range(*config["period_utc"])
    rows = read_csv(root / "index.csv")
    errors, issues, audited = [], [], []
    try:
        check_index(root, rows, days, errors)
    except (OSError, KeyError, ValueError) as exc:
        errors.append(f"Could not reconcile index and logs: {exc}")
    good = [row for row in rows if row["status"] == "success"]
    coordinates = target_coordinates(config["grid"])

    def audit(row):
        try:
            source, measured = validate_sample(root, row, config, provenance, coordinates)
            return source, measured, None
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, zipfile.BadZipFile) as exc:
            return None, None, {"sample_id": row["sample_id"], "date_utc": row["date_utc"], "severity": "error",
                                "reason": "invalid_sample", "detail": f"{type(exc).__name__}: {exc}"}

    seen_sources = {}
    print(f"Auditing {len(good)} NPZ/JSON pairs", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (sources, measured, issue) in enumerate(pool.map(audit, good), 1):
            if issue:
                issues.append(issue)
            else:
                previous = seen_sources.setdefault(sources, measured["sample_id"])
                if previous != measured["sample_id"]:
                    errors.append(f"Himawari sources reused by {previous} and {measured['sample_id']}")
                flag = measured["data_status"]
                include = eligible(measured, args.min_valid_fraction)
                measured.update(training_target_eligible=int(include), training_filter_reason="eligible" if include else
                                "zero_valid_dbzh" if not measured["radar_valid_pixels"] else "below_min_valid_fraction")
                audited.append(measured)
                if flag != "has_valid_dbzh":
                    issues.append({"sample_id": measured["sample_id"], "date_utc": measured["date_utc"], "severity": "quality_flag",
                                   "reason": flag, "detail": f"{measured['radar_valid_pixels']}/{coordinates['latitude'].size} valid DBZH cells"})
            if n % 500 == 0 or n == len(good):
                print(f"Audited {n}/{len(good)} pairs", flush=True)

    for row in rows:
        if row["status"] != "success":
            issues.append({"sample_id": row["sample_id"], "date_utc": row["date_utc"], "severity": "no_sample",
                           "reason": row["reason"], "detail": row["detail"]})
    totals_by_day, audited_by_day = defaultdict(Counter), defaultdict(list)
    for row in rows:
        totals_by_day[row["date_utc"]][row["status"]] += 1
    for row in audited:
        audited_by_day[row["date_utc"]].append(row)
    daily = [{"date_utc": day, "target_frames": sum(totals_by_day[day].values()), **{s: totals_by_day[day][s] for s in OUTCOMES},
              "qa_passed": len(items), "qa_failed": totals_by_day[day]["success"] - len(items),
              "zero_valid_dbzh": sum(r["data_status"] == "zero_valid_dbzh" for r in items),
              "low_valid_fraction": sum(r["data_status"] == "low_valid_fraction" for r in items),
              "median_radar_valid_fraction": float(np.median([r["radar_valid_fraction"] for r in items])) if items else "",
              "training_targets_eligible": sum(r["training_target_eligible"] for r in items),
              "eligible_label_pixels": sum(r["radar_valid_pixels"] for r in items if r["training_target_eligible"])}
             for day in days for items in [audited_by_day[day]]]
    thresholds = sorted({*FILTER_THRESHOLDS, args.min_valid_fraction})
    grid_cells = coordinates["latitude"].size
    scenarios = filter_statistics(audited, thresholds, grid_cells)
    qa_failed = len(good) - len(audited)
    outcome = "FAIL" if errors or qa_failed or not audited else "PASS"
    summary = {"qa_status": outcome, "input_dir": root.as_posix(), "period_utc": config["period_utc"],
               "config_sha256": provenance["config_sha256"], "stage5_index_sha256": sha256(root / "index.csv"),
               "days": len(days), "nominal_frames": len(rows), "stage5_status": dict(Counter(r["status"] for r in rows)),
               "stage5_no_sample_reasons": dict(Counter(r["reason"] for r in rows if r["status"] != "success")),
               "qa_attempted": len(good), "qa_passed": len(audited), "qa_failed": qa_failed, "index_errors": errors,
               "quality_flags": dict(Counter(row["data_status"] for row in audited)), "grid_cells_per_sample": grid_cells,
               "radar_valid_fraction": distribution([r["radar_valid_fraction"] for r in audited]),
               "midpoint_diff_sec": distribution([r["midpoint_diff_sec"] for r in audited]),
               "overlap_sec": distribution([r["overlap_sec"] for r in audited]),
               "himawari_missing_cells_by_channel": {c: sum(grid_cells - r[f"{c}_valid_pixels"] for r in audited)
                                                     for c in config["himawari"]["channels"]},
               "training_filter": {"min_valid_fraction": args.min_valid_fraction, "zero_label_targets_excluded": True,
                                   "label_mask": "radar_valid_mask", "applies_to": "target frame; temporal pairing happens in stage 7"},
               "filter_scenarios": scenarios}
    fields = list(audited[0]) if audited else ["sample_id", "date_utc", "training_target_eligible"]
    atomic_csv(out / "sample_qa.csv", audited, fields)
    atomic_csv(out / "training_targets.csv", (r for r in audited if outcome == "PASS" and r["training_target_eligible"]), fields)
    atomic_csv(out / "issues.csv", issues, ("sample_id", "date_utc", "severity", "reason", "detail"))
    atomic_csv(out / "daily_qa.csv", daily)
    atomic_csv(out / "filter_scenarios.csv", scenarios)
    atomic_json(out / "summary.json", summary)
    print(f"Stage 6 {outcome}: {len(audited)}/{len(good)} pairs passed; report at {out}", flush=True)
    if outcome != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
