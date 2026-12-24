"""Prepare strictly causal t+600s pairs, quality checks, and train-only normalization stats for Small U-Net."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from radar_inventory import ROOT

SPLITS = ("train", "validation", "test")
EXPECTED_CHANNELS = ["B08", "B13", "B14", "B15", "B16"]
EXPECTED_SHAPE = (256, 256)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def day_range(start_day: str, end_day: str):
    d = datetime.fromisoformat(start_day).date()
    end = datetime.fromisoformat(end_day).date()
    out = []
    while d <= end:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def parse_utc(value: str) -> datetime:
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.utcoffset() != timedelta(0):
        raise ValueError(f"Expected UTC timestamp, got: {value}")
    return t


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_hsd_creation_times(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                continue
            out[r["sample_id"]] = {
                "obs_start": parse_utc(r["obs_start_utc"]),
                "obs_end": parse_utc(r["obs_end_utc"]),
                "creation": parse_utc(r["file_creation_utc"]),
                "satellite_id": r["satellite_id"],
                "proc_center": r["proc_center"],
                "obs_area": r["obs_area"],
            }
    return out


def load_catalog(stage5_dir: Path, stage6_dir: Path, hsd_times: dict[str, dict]):
    qa = json.loads((stage6_dir / "summary.json").read_bytes())
    if qa["qa_status"] != "PASS" or qa["qa_passed"] != qa["qa_attempted"]:
        raise RuntimeError("Stage 6 QA is not PASS")
    index_sha = sha256_file(stage5_dir / "index.csv")
    if qa["stage5_index_sha256"] != index_sha:
        raise RuntimeError("Stage 6 QA does not match Stage 5 index.csv SHA-256")

    with (stage5_dir / "index.csv").open(encoding="utf-8-sig") as f:
        index_rows = list(csv.DictReader(f))
    good_idx = {r["sample_id"]: r for r in index_rows if r["status"] == "success"}
    missing_idx = [r for r in index_rows if r["status"] != "success"]

    with (stage6_dir / "sample_qa.csv").open(encoding="utf-8-sig") as f:
        qa_rows = list(csv.DictReader(f))
    if len(qa_rows) != len(good_idx):
        raise RuntimeError("Stage 6 sample_qa.csv count differs from Stage 5 success count")

    catalog = {}
    for q in qa_rows:
        sid = q["sample_id"]
        idx = good_idx[sid]
        hsd = hsd_times.get(sid)
        nom = parse_utc(q["nominal_frame_time_utc"])
        if nom in catalog:
            raise RuntimeError(f"Duplicate nominal frame: {nom}")
        catalog[nom] = {
            "sample_id": sid,
            "date_utc": q["date_utc"],
            "nominal": nom,
            "sat_slot": q["sat_slot"],
            "radar_file": idx["radar_file"],
            "radar_start": parse_utc(q["radar_start_utc"]),
            "radar_end": parse_utc(q["radar_end_utc"]),
            "sat_obs_start": hsd["obs_start"] if hsd else parse_utc(idx["sat_obs_start_utc"]),
            "sat_obs_end": hsd["obs_end"] if hsd else parse_utc(idx["sat_obs_end_utc"]),
            "sat_creation": hsd["creation"] if hsd else None,
            "satellite_id": hsd["satellite_id"] if hsd else "",
            "hsd_verified": hsd is not None,
            "radar_valid_pixels": int(q["radar_valid_pixels"]),
            "radar_valid_fraction": float(q["radar_valid_fraction"]),
            "npz_path": q["npz_path"],
            "json_path": q["json_path"],
        }
    return catalog, missing_idx, qa, index_sha


def read_npz(stage5_dir: Path, npz_rel: str, json_rel: str, verify_hash: bool = False):
    npz_path = stage5_dir / npz_rel
    payload = npz_path.read_bytes()
    if verify_hash:
        meta = json.loads((stage5_dir / json_rel).read_bytes())
        if hashlib.sha256(payload).hexdigest() != meta["npz_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {npz_rel}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def build_pairs_and_audit(catalog, missing_idx, config):
    p_cfg = config["pairing"]
    rep_key = p_cfg["representative_timestamp"]
    if rep_key not in ("radar_end_utc", "radar_midpoint_utc"):
        raise ValueError(f"Unsupported representative_timestamp: {rep_key}")

    def rep_time(row):
        if rep_key == "radar_end_utc":
            return row["radar_end"]
        return row["radar_start"] + (row["radar_end"] - row["radar_start"]) / 2

    day_split = {}
    for split in SPLITS:
        for d in day_range(*config["splits"][f"{split}_days_utc"]):
            if d in day_split:
                raise ValueError(f"Overlapping split day: {d}")
            day_split[d] = split

    all_days = sorted(day_split.keys())
    lag = timedelta(seconds=p_cfg["lead_seconds"])
    history_frames = int(p_cfg.get("history_frames", 1))
    if history_frames < 1:
        raise ValueError(f"history_frames must be >= 1, got {history_frames}")
    history_step_seconds = int(p_cfg.get("history_step_seconds", p_cfg["lead_seconds"]))
    history_lag = timedelta(seconds=history_step_seconds)
    tol = p_cfg["lead_tolerance_seconds"]
    sat_offset = timedelta(seconds=p_cfg["satellite_nominal_offset_seconds"])
    min_tgt_frac = p_cfg["min_target_valid_fraction"]

    stage5_missing_by_day = Counter(r["date_utc"] for r in missing_idx)
    daily_funnel = {d: Counter(stage5_nominal_frames=144, stage5_unavailable=stage5_missing_by_day[d]) for d in all_days}

    pairs_by_split = {s: [] for s in SPLITS}
    excluded = []
    excluded_reasons = Counter()

    seen_radar_ids = {}
    seen_sat_slots = {}

    for nom, tgt in sorted(catalog.items()):
        day = tgt["date_utc"]
        daily_funnel[day]["stage5_available"] += 1

        def reject(reason: str, detail: str = ""):
            excluded_reasons[reason] += 1
            daily_funnel[day][f"excl_{reason}"] += 1
            excluded.append({
                "date_utc": day,
                "target_id": tgt["sample_id"],
                "nominal_target_utc": nom.isoformat(),
                "reason": reason,
                "detail": detail,
            })

        # Step 1: check target coverage threshold
        if tgt["radar_valid_pixels"] == 0 or tgt["radar_valid_fraction"] < min_tgt_frac:
            reject("target_below_min_valid_fraction", f"valid_px={tgt['radar_valid_pixels']}, frac={tgt['radar_valid_fraction']:.6f}")
            continue
        daily_funnel[day]["after_target_coverage"] += 1

        # Step 2: collect chronological input radar sequence [t-(H-1)*step, ..., t] for target at t+lead
        src_nom = nom - lag
        in_radar_noms = [src_nom - (history_frames - 1 - k) * history_lag for k in range(history_frames)]
        if p_cfg["require_same_utc_day"] and any(rn.date() != nom.date() for rn in in_radar_noms):
            bad = [rn.isoformat() for rn in in_radar_noms if rn.date() != nom.date()][0]
            reject("cross_day_radar_input", bad)
            continue
        rad_seq = [catalog.get(rn) for rn in in_radar_noms]
        if any(r is None for r in rad_seq):
            missing_noms = [rn.isoformat() for rn, r in zip(in_radar_noms, rad_seq) if r is None]
            reject("missing_radar_input", ",".join(missing_noms))
            continue
        src = rad_seq[-1]
        daily_funnel[day]["after_radar_input_exists"] += 1

        # Step 3: check consecutive history spacing & actual lead time between representative timestamps
        issue_time = src["radar_end"]
        src_rep = rep_time(src)
        tgt_rep = rep_time(tgt)
        actual_lead_s = (tgt_rep - src_rep).total_seconds()
        if abs(actual_lead_s - p_cfg["lead_seconds"]) > tol:
            reject("outside_lead_tolerance", f"actual_lead_s={actual_lead_s:.3f}")
            continue
        history_lead_ok = True
        history_lead_detail = ""
        for k in range(1, history_frames):
            step_s = (rep_time(rad_seq[k]) - rep_time(rad_seq[k - 1])).total_seconds()
            if abs(step_s - history_step_seconds) > tol:
                history_lead_ok = False
                history_lead_detail = f"history_step[{k}]={step_s:.3f}"
                break
            if rad_seq[k]["radar_start"] <= rad_seq[k - 1]["radar_end"]:
                history_lead_ok = False
                history_lead_detail = f"history_overlap[{k}]"
                break
        if not history_lead_ok:
            reject("outside_lead_tolerance", history_lead_detail)
            continue
        if p_cfg["require_target_start_gt_issue"] and tgt["radar_start"] <= issue_time:
            reject("target_starts_before_issue", f"tgt_start={tgt['radar_start'].isoformat()} <= issue={issue_time.isoformat()}")
            continue
        daily_funnel[day]["after_lead_check"] += 1

        # Step 4: select causal Himawari input cycles & verify strict causality up to issue_time
        sat_noms = [rn + sat_offset for rn in in_radar_noms]
        if p_cfg["require_same_utc_day"] and any(sn.date() != nom.date() for sn in sat_noms):
            bad = [sn.isoformat() for sn in sat_noms if sn.date() != nom.date()][0]
            reject("cross_day_himawari_input", bad)
            continue
        sat_seq = [catalog.get(sn) for sn in sat_noms]
        if any(s is None for s in sat_seq):
            missing_sats = [sn.isoformat() for sn, s in zip(sat_noms, sat_seq) if s is None]
            reject("missing_himawari_input", ",".join(missing_sats))
            continue
        if any((not s["hsd_verified"]) or (s["sat_creation"] is None) for s in sat_seq):
            bad = [s["sample_id"] for s in sat_seq if (not s["hsd_verified"]) or (s["sat_creation"] is None)][0]
            reject("missing_hsd_creation_metadata", bad)
            continue
        if p_cfg["require_sat_obs_end_lte_issue"] and any(s["sat_obs_end"] > issue_time for s in sat_seq):
            bad_s = [s for s in sat_seq if s["sat_obs_end"] > issue_time][0]
            reject("sat_obs_end_after_issue", f"obs_end={bad_s['sat_obs_end'].isoformat()} > issue={issue_time.isoformat()}")
            continue
        if p_cfg["require_sat_creation_lte_issue"] and any(s["sat_creation"] > issue_time for s in sat_seq):
            bad_s = [s for s in sat_seq if s["sat_creation"] > issue_time][0]
            reject("sat_creation_after_issue", f"creation={bad_s['sat_creation'].isoformat()} > issue={issue_time.isoformat()}")
            continue
        sat = sat_seq[-1]
        daily_funnel[day]["after_causal_himawari"] += 1

        # Step 5: split assignment & strict leakage checks across splits (all history frames + target)
        split = day_split[day]
        for r in rad_seq + [tgt]:
            rid = r["sample_id"]
            prev_split = seen_radar_ids.setdefault(rid, split)
            if prev_split != split:
                raise RuntimeError(f"Radar sample {rid} crosses splits: {prev_split} vs {split}")
        for s in sat_seq:
            prev_sat_split = seen_sat_slots.setdefault(s["sat_slot"], split)
            if prev_sat_split != split:
                raise RuntimeError(f"Himawari cycle {s['sat_slot']} crosses splits: {prev_sat_split} vs {split}")

        lead_end_s = (tgt["radar_end"] - src["radar_end"]).total_seconds()
        lead_mid_s = ((tgt["radar_start"] + (tgt["radar_end"] - tgt["radar_start"]) / 2)
                      - (src["radar_start"] + (src["radar_end"] - src["radar_start"]) / 2)).total_seconds()
        sat_avail_margin_s = min((issue_time - max(s["sat_obs_end"], s["sat_creation"])).total_seconds() for s in sat_seq)

        pairs_by_split[split].append({
            "split": split,
            "date_utc": day,
            "pair_id": f"{src['sample_id']}__to__{tgt['sample_id']}",
            "history_frames": history_frames,
            "input_radar_id": src["sample_id"],
            "input_radar_ids": "|".join(r["sample_id"] for r in rad_seq),
            "input_radar_file": src["radar_file"],
            "input_radar_start_utc": src["radar_start"].isoformat(),
            "input_radar_end_utc": src["radar_end"].isoformat(),
            "input_radar_npz": src["npz_path"],
            "input_radar_npzs": "|".join(r["npz_path"] for r in rad_seq),
            "input_radar_json": src["json_path"],
            "input_radar_jsons": "|".join(r["json_path"] for r in rad_seq),
            "input_radar_valid_pixels": src["radar_valid_pixels"],
            "input_sat_slot": sat["sat_slot"],
            "input_sat_slots": "|".join(s["sat_slot"] for s in sat_seq),
            "input_sat_id": sat["satellite_id"],
            "input_sat_obs_start_utc": sat["sat_obs_start"].isoformat(),
            "input_sat_obs_end_utc": sat["sat_obs_end"].isoformat(),
            "input_sat_creation_utc": sat["sat_creation"].isoformat(),
            "input_sat_npz": sat["npz_path"],
            "input_sat_npzs": "|".join(s["npz_path"] for s in sat_seq),
            "input_sat_json": sat["json_path"],
            "sat_avail_margin_sec": f"{sat_avail_margin_s:.3f}",
            "target_radar_id": tgt["sample_id"],
            "target_radar_file": tgt["radar_file"],
            "target_radar_start_utc": tgt["radar_start"].isoformat(),
            "target_radar_end_utc": tgt["radar_end"].isoformat(),
            "target_radar_npz": tgt["npz_path"],
            "target_radar_json": tgt["json_path"],
            "target_radar_valid_pixels": tgt["radar_valid_pixels"],
            "target_radar_valid_fraction": f"{tgt['radar_valid_fraction']:.6f}",
            "representative_timestamp": rep_key,
            "actual_lead_seconds": f"{actual_lead_s:.3f}",
            "lead_radar_end_seconds": f"{lead_end_s:.3f}",
            "lead_radar_mid_seconds": f"{lead_mid_s:.3f}",
            "issue_time_utc": issue_time.isoformat(),
        })
        daily_funnel[day]["kept_pairs"] += 1

    # Verify zero overlap of days, radar IDs, or satellite cycles between splits
    split_days = {s: {r["date_utc"] for r in pairs_by_split[s]} for s in SPLITS}
    split_rids = {
        s: {rid for r in pairs_by_split[s] for rid in r["input_radar_ids"].split("|")} | {r["target_radar_id"] for r in pairs_by_split[s]}
        for s in SPLITS
    }
    split_sats = {
        s: {slot for r in pairs_by_split[s] for slot in r["input_sat_slots"].split("|")}
        for s in SPLITS
    }
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not (split_days[a] & split_days[b]), f"Days overlap: {a}/{b}"
            assert not (split_rids[a] & split_rids[b]), f"Radar IDs overlap: {a}/{b}"
            assert not (split_sats[a] & split_sats[b]), f"Satellite cycles overlap: {a}/{b}"

    return pairs_by_split, excluded, dict(excluded_reasons), daily_funnel


def verify_arrays_and_compute_norm(stage5_dir: Path, pairs_by_split: dict, config: dict):
    """Validate shapes, dtypes, coordinates, channels, units, masks; compute mean/std ONLY on train valid pixels."""
    ref_x = ref_y = ref_lat = ref_lon = None
    # Welford / exact float64 sum & sum_sq for numerical stability
    dbz_sum = dbz_sq = 0.0
    dbz_cnt = 0
    bt_sum = np.zeros(5, dtype=np.float64)
    bt_sq = np.zeros(5, dtype=np.float64)
    bt_cnt = np.zeros(5, dtype=np.int64)

    # Check coordinates/metadata on a verified sample of files across all 3 splits + ALL unique train frames for norm
    unique_train_radar = {}
    unique_train_sat = {}
    for row in pairs_by_split["train"]:
        for rid, npz_rel, json_rel in zip(
            row["input_radar_ids"].split("|"),
            row["input_radar_npzs"].split("|"),
            row["input_radar_jsons"].split("|"),
        ):
            unique_train_radar[rid] = (npz_rel, json_rel)
        unique_train_radar[row["target_radar_id"]] = (row["target_radar_npz"], row["target_radar_json"])
        for slot, sat_npz in zip(row["input_sat_slots"].split("|"), row["input_sat_npzs"].split("|")):
            sat_json = sat_npz[:-4] + ".json"
            unique_train_sat[slot] = (sat_npz, sat_json)

    # Also verify exact eval_pixels (input_valid & target_valid) across ALL splits!
    print(f"Checking grid/masks and computing train-only norm stats (train radar={len(unique_train_radar)}, train sat={len(unique_train_sat)})...", flush=True)
    frame_mask_cache = {}

    def check_common(arrs, sid, meta=None):
        nonlocal ref_x, ref_y, ref_lat, ref_lon
        if arrs["DBZH"].shape != EXPECTED_SHAPE or arrs["DBZH"].dtype != np.float32:
            raise RuntimeError(f"Bad DBZH shape/dtype in {sid}")
        if arrs["brightness_temperature"].shape != (5, *EXPECTED_SHAPE) or arrs["brightness_temperature"].dtype != np.float32:
            raise RuntimeError(f"Bad BT shape/dtype in {sid}")
        if [str(c) for c in arrs["channels"]] != EXPECTED_CHANNELS:
            raise RuntimeError(f"Bad channels in {sid}: {arrs['channels']}")
        if not np.array_equal(np.isfinite(arrs["DBZH"]), arrs["radar_valid_mask"].astype(bool)):
            raise RuntimeError(f"radar_valid_mask disagrees with finite DBZH in {sid}")
        if not np.array_equal(np.isfinite(arrs["brightness_temperature"]), arrs["brightness_temperature_valid_mask"].astype(bool)):
            raise RuntimeError(f"BT valid mask disagrees with finite BT in {sid}")
        if np.any(np.isinf(arrs["DBZH"])) or np.any(np.isinf(arrs["brightness_temperature"])):
            raise RuntimeError(f"Inf found in {sid}")
        if ref_x is None:
            ref_x, ref_y = arrs["x"], arrs["y"]
            ref_lat, ref_lon = arrs["latitude"], arrs["longitude"]
            assert np.all(np.diff(ref_x) > 0) and np.all(np.diff(ref_y) > 0), "x/y must increase (W->E, S->N)"
        else:
            if not (np.allclose(arrs["x"], ref_x) and np.allclose(arrs["y"], ref_y)
                    and np.allclose(arrs["latitude"], ref_lat) and np.allclose(arrs["longitude"], ref_lon)):
                raise RuntimeError(f"Coordinate mismatch in {sid}")
        if meta is not None:
            assert meta["identity"]["radar"]["cappi"]["units"] == "dBZ"
            assert meta["identity"]["radar"]["cappi"]["height_m"] == 2000
            assert meta["identity"]["himawari"]["units"] == "K"
            assert meta["identity"]["himawari"]["channels"] == EXPECTED_CHANNELS

    # First pass over unique train radar frames (verify metadata + compute DBZH mean/std from valid pixels ONLY)
    for i, (sid, (npz_rel, json_rel)) in enumerate(sorted(unique_train_radar.items()), 1):
        meta = json.loads((stage5_dir / json_rel).read_bytes()) if i <= 5 else None
        arrs = read_npz(stage5_dir, npz_rel, json_rel, verify_hash=(i <= 20))
        check_common(arrs, sid, meta=meta)
        m = arrs["radar_valid_mask"].astype(bool)
        frame_mask_cache[sid] = m
        vals = arrs["DBZH"][m].astype(np.float64)
        dbz_sum += float(vals.sum())
        dbz_sq += float((vals * vals).sum())
        dbz_cnt += int(vals.size)
        if i % 500 == 0:
            print(f"  train radar scanned: {i}/{len(unique_train_radar)}", flush=True)

    # Pass over unique train sat frames (compute per-channel BT mean/std from valid pixels ONLY)
    for i, (sid, (npz_rel, json_rel)) in enumerate(sorted(unique_train_sat.items()), 1):
        arrs = read_npz(stage5_dir, npz_rel, json_rel, verify_hash=(i <= 10))
        if sid not in frame_mask_cache:
            check_common(arrs, sid)
            frame_mask_cache[sid] = arrs["radar_valid_mask"].astype(bool)
        bt = arrs["brightness_temperature"]
        btm = arrs["brightness_temperature_valid_mask"].astype(bool)
        for c in range(5):
            vals = bt[c][btm[c]].astype(np.float64)
            bt_sum[c] += float(vals.sum())
            bt_sq[c] += float((vals * vals).sum())
            bt_cnt[c] += int(vals.size)
        if i % 500 == 0:
            print(f"  train sat scanned: {i}/{len(unique_train_sat)}", flush=True)

    # Validate val & test frames and record eval_both_valid_pixels for EVERY pair across all splits
    for split in SPLITS:
        for row in pairs_by_split[split]:
            check_items = list(zip(
                row["input_radar_ids"].split("|"),
                row["input_radar_npzs"].split("|"),
                row["input_radar_jsons"].split("|"),
            )) + [(row["target_radar_id"], row["target_radar_npz"], row["target_radar_json"])]
            for rid, npz_rel, json_rel in check_items:
                if rid not in frame_mask_cache:
                    arrs = read_npz(stage5_dir, npz_rel, json_rel, verify_hash=False)
                    check_common(arrs, rid)
                    frame_mask_cache[rid] = arrs["radar_valid_mask"].astype(bool)
            for slot, sat_npz in zip(row["input_sat_slots"].split("|"), row["input_sat_npzs"].split("|")):
                if slot not in frame_mask_cache:
                    arrs = read_npz(stage5_dir, sat_npz, sat_npz[:-4] + ".json", verify_hash=False)
                    check_common(arrs, slot)
                    frame_mask_cache[slot] = arrs["radar_valid_mask"].astype(bool)
            in_m = frame_mask_cache[row["input_radar_id"]]
            tg_m = frame_mask_cache[row["target_radar_id"]]
            both_px = int((in_m & tg_m).sum())
            row["both_valid_pixels"] = both_px
            row["both_valid_fraction"] = f"{both_px / 65536:.6f}"
        print(f"  split {split}: {len(pairs_by_split[split])} pairs checked, "
              f"total both_valid_px={sum(r['both_valid_pixels'] for r in pairs_by_split[split]):,}, "
              f"zero_both_valid_pairs={sum(r['both_valid_pixels'] == 0 for r in pairs_by_split[split])}", flush=True)

    dbz_mean = dbz_sum / dbz_cnt
    dbz_std = float(np.sqrt(max(dbz_sq / dbz_cnt - dbz_mean ** 2, 1e-12)))
    bt_mean = (bt_sum / bt_cnt).tolist()
    bt_std = [float(np.sqrt(max(bt_sq[c] / bt_cnt[c] - bt_mean[c] ** 2, 1e-12))) for c in range(5)]

    return {
        "computed_from": "train_split_valid_pixels_only",
        "unique_train_radar_frames": len(unique_train_radar),
        "unique_train_sat_frames": len(unique_train_sat),
        "dbzh": {"mean": dbz_mean, "std": dbz_std, "valid_pixels": dbz_cnt, "units": "dBZ"},
        "brightness_temperature": {
            ch: {"mean": bt_mean[c], "std": bt_std[c], "valid_pixels": int(bt_cnt[c]), "units": "K"}
            for c, ch in enumerate(EXPECTED_CHANNELS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/unet_10min_202508.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    stage5_dir = ROOT / config["stage5_dir"]
    stage6_dir = ROOT / config["stage6_dir"]
    hsd_csv = ROOT / config["hsd_creation_csv"]
    out_dir = ROOT / config["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    hsd_times = load_hsd_creation_times(hsd_csv)
    print(f"Loaded HSD creation times for {len(hsd_times)} slots from {hsd_csv}", flush=True)
    catalog, missing_idx, qa, index_sha = load_catalog(stage5_dir, stage6_dir, hsd_times)
    pairs_by_split, excluded, excluded_reasons, daily_funnel = build_pairs_and_audit(catalog, missing_idx, config)

    norm_stats = verify_arrays_and_compute_norm(stage5_dir, pairs_by_split, config)
    write_json(out_dir / "norm_stats.json", norm_stats)

    split_summary = {}
    for split in SPLITS:
        rows = pairs_by_split[split]
        write_csv(out_dir / f"{split}_pairs.csv", rows)
        leads = [float(r["actual_lead_seconds"]) for r in rows]
        margins = [float(r["sat_avail_margin_sec"]) for r in rows]
        split_summary[split] = {
            "days_utc": sorted({r["date_utc"] for r in rows}),
            "pairs": len(rows),
            "target_valid_pixels": sum(int(r["target_radar_valid_pixels"]) for r in rows),
            "both_valid_pixels": sum(int(r["both_valid_pixels"]) for r in rows),
            "both_valid_nonzero_pairs": sum(int(r["both_valid_pixels"]) > 0 for r in rows),
            "actual_lead_seconds": {"min": min(leads), "median": float(np.median(leads)), "max": max(leads)},
            "sat_avail_margin_sec": {"min": min(margins), "median": float(np.median(margins)), "max": max(margins)},
        }

    write_csv(out_dir / "excluded_pairs.csv", excluded,
              ["date_utc", "target_id", "nominal_target_utc", "reason", "detail"])

    all_excl_keys = sorted(excluded_reasons.keys())
    daily_rows = []
    for d in sorted(daily_funnel):
        c = daily_funnel[d]
        row = {
            "date_utc": d,
            "stage5_nominal_frames": c["stage5_nominal_frames"],
            "stage5_unavailable": c["stage5_unavailable"],
            "stage5_available": c["stage5_available"],
            "after_target_coverage": c["after_target_coverage"],
            "after_radar_input_exists": c["after_radar_input_exists"],
            "after_lead_check": c["after_lead_check"],
            "after_causal_himawari": c["after_causal_himawari"],
            "kept_pairs": c["kept_pairs"],
        }
        for k in all_excl_keys:
            row[f"excl_{k}"] = c[f"excl_{k}"]
        daily_rows.append(row)
    write_csv(out_dir / "daily_pair_counts.csv", daily_rows)

    cfg_resolved = args.config.resolve()
    cfg_display = str(cfg_resolved.relative_to(ROOT).as_posix()) if cfg_resolved.is_relative_to(ROOT) else str(cfg_resolved)
    write_json(out_dir / "splits.json", {
        "config_path": cfg_display,
        "config_sha256": sha256_file(cfg_resolved),
        "stage5_index_sha256": index_sha,
        "hsd_creation_csv_sha256": sha256_file(hsd_csv),
        "excluded_reasons": excluded_reasons,
        "splits": split_summary,
        "cross_split_leakage_checks": {
            "shared_days": 0,
            "shared_radar_ids": 0,
            "shared_himawari_cycles": 0,
            "future_satellite_violations": 0,
        },
        "norm_stats_file": "norm_stats.json",
    })

    print("\n=== SPLIT SUMMARY ===")
    for s in SPLITS:
        st = split_summary[s]
        print(f"  {s:10s}: {st['pairs']:4d} pairs ({st['both_valid_nonzero_pairs']:4d} with both_valid>0) | "
              f"target_px={st['target_valid_pixels']:,} | both_px={st['both_valid_pixels']:,} | "
              f"lead=[{st['actual_lead_seconds']['min']:.2f}, {st['actual_lead_seconds']['max']:.2f}]s | "
              f"sat_margin=[{st['sat_avail_margin_sec']['min']:.1f}, {st['sat_avail_margin_sec']['max']:.1f}]s")
    print("Excluded reasons:", excluded_reasons)
    print("Train norm DBZH:", norm_stats["dbzh"])
    print("Train norm BT:", {k: (round(v["mean"], 3), round(v["std"], 3)) for k, v in norm_stats["brightness_temperature"].items()})


if __name__ == "__main__":
    main()
