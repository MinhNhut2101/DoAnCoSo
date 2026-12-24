"""Build resumable August 2025 radar/Himawari samples using the stage 4 time rule."""

import argparse
import bz2
import gc
import hashlib
import json
import os
import platform
import shutil
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import IncompleteRead
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError

import dask
import numpy as np
import xarray as xr
from pyproj import CRS

from stage1_2_data_audit import DEFAULT_CONFIG, himawari_timing, read_csv, utc_ms
from radar_cappi import CRS_GRID, MOMENT, build_day, process_volume
from grid_alignment_check import verify_grid
from himawari_downloader import BUCKET, CHANNELS, MIN_BYTES, SEGMENTS, download, verify_bz2
from himawari_processor import CELL, resample_folder
from radar_inventory import OUT, ROOT
from pairing_optimizer import candidate_edges, one_to_one_match
from stage4_time_matching import TIME_BASIS, format_utc, utc
from pipeline_utils import atomic_csv, atomic_json, day_range, radar_path, raw_file_paths, read_cd2_rows

DEFAULT_OUT = OUT / "rework_stage5"
SCHEMA = 1
# The previous release used the same inputs, matching, resampling and array schema.
LEGACY_RUNNER_SHA256 = "aad0e0cc4509282f3012af269bc516ff067ca84609104e37960e9ee79cfee963"
SHAPE = (256, 256)
MASKS = ("radar_observation_mask", "beam_support", "radar_valid_mask")
OUTCOMES = ("success", "read_error", "processing_error", "unmatched", "rejected")
INDEX_FIELDS = (
    "sample_id", "date_utc", "sat_slot", "nominal_frame_time_utc", "sat_obs_start_utc", "sat_obs_end_utc",
    "time_basis", "candidate_count", "radar_file", "radar_start_utc", "radar_end_utc", "overlap_sec",
    "midpoint_diff_sec", "status", "action", "stage", "reason", "detail", "radar_valid_pixels",
    "radar_valid_fraction", "data_status", "npz_path", "json_path",
)
RADAR_FIELDS = ("date_utc", "radar_file", "radar_start_utc", "radar_end_utc", "status", "reason", "detail")


class SourceError(Exception):
    """A required input could not be retrieved or decoded."""


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(path):
    stat = path.stat()
    return {"path": path.resolve().as_posix(), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def version_info():
    code = ("stage5_dataset_build.py", "stage4_time_matching.py", "stage1_2_data_audit.py", "radar_cappi.py", "himawari_processor.py",
            "himawari_downloader.py", "pairing_optimizer.py", "pipeline_utils.py", "grid_alignment_check.py")
    libraries = ("numpy", "xarray", "scipy", "xradar", "netCDF4", "satpy", "pyresample", "pyproj", "dask")
    return {"code_sha256": {name: sha256(ROOT / "src" / name) for name in code},
            "libraries": {name: version(name) for name in libraries}, "python": platform.python_version()}


def compatible_run(previous, current):
    if previous == current:
        return True
    try:
        inf = previous["versions"]
        hashes = inf["code_sha256"]
        legacy_names = {
            "rework_stage5.py": "stage5_dataset_build.py",
            "rework_stage4.py": "stage4_time_matching.py",
            "audit_stage1_2.py": "stage1_2_data_audit.py",
            "cappi.py": "radar_cappi.py",
            "himawari.py": "himawari_processor.py",
            "fetch_himawari.py": "himawari_downloader.py",
            "pilot_stage3_4.py": "pairing_optimizer.py",
            "stage5_month.py": "pipeline_utils.py",
            "check_alignment.py": "grid_alignment_check.py",
        }
        normalized = {new: hashes[old] for old, new in legacy_names.items()}
        if normalized["stage5_dataset_build.py"] != LEGACY_RUNNER_SHA256:
            return False
        upgraded = {**normalized, "stage5_dataset_build.py": current["versions"]["code_sha256"]["stage5_dataset_build.py"]}
        return {**previous, "versions": {**inf, "code_sha256": upgraded}} == current
    except (KeyError, TypeError):
        return False


def validate_config(config):
    grid, radar, ahi, matching, quality = (config[k] for k in ("grid", "radar", "himawari", "matching", "quality"))
    crs = CRS.from_proj4(f"+proj={grid['projection']} +lat_0={grid['center_latitude']} "
                        f"+lon_0={grid['center_longitude']} +datum={grid['datum']} +units=m")
    if (config["period_utc"] != ["2025-08-01", "2025-08-31"] or tuple(grid["shape_yx"]) != SHAPE
            or grid["cell_m"] != CELL or crs != CRS_GRID or radar["scan_task"] != "CD2"
            or radar["source_moment"] != MOMENT or radar["output_variable"] != "DBZH"
            or radar["units"] != "dBZ" or radar["height_reference"] != "MSL" or radar["height_m"] != 2000
            or tuple(ahi["channels"]) != CHANNELS or tuple(ahi["segments"]) != SEGMENTS or ahi["units"] != "K"
            or ahi["resampling_final"]["method"] != "nearest" or ahi["resampling_final"]["radius_m"] != 5000
            or matching["strategy"] != "one_to_one" or matching["time_basis"] != TIME_BASIS
            or matching["requires_positive_overlap"] is not True
            or matching["current_objective"] != ["max_pair_count", "max_total_overlap", "min_total_midpoint_difference"]
            or matching["max_midpoint_difference_seconds"] != 300
            or quality["denominator"] != "all_grid_cells" or not 0 <= quality["low_valid_fraction_threshold"] <= 1):
        raise ValueError("Configuration differs from the supported August 2025 stage 2–4 settings")


def nominal_slots(day):
    prefix = day.replace("-", "")
    return [f"{prefix}_{hour:02d}{minute:02d}" for hour in range(24) for minute in range(0, 60, 10)]


def satellite_files(slot, local, cache):
    return [(raw, cache / slot / raw.name) for raw in raw_file_paths(slot, local)]


def usable_file(path):
    try:
        return path.stat().st_size >= MIN_BYTES and path.is_file()
    except FileNotFoundError:
        return False


def download_with_retry(url, path, *, force=False):
    for attempt in range(3):
        try:
            return download(url, path, force=force)
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (IncompleteRead, OSError, EOFError):
            if attempt == 2:
                raise
        sleep(2 ** attempt)


def prepare_satellite(slot, local, cache, allow_fetch, verify_payload):
    source_paths = {}
    folder = local / slot
    day, hhmm = slot.split("_")
    prefix = f"{day[:4]}/{day[4:6]}/{day[6:]}/{hhmm}"
    for raw, cached in satellite_files(slot, local, cache):
        chosen = cached if usable_file(cached) else raw
        if not usable_file(chosen):
            if not allow_fetch:
                raise FileNotFoundError(raw.name)
        if not usable_file(chosen) or (verify_payload and not verify_bz2(chosen)):
            cached.parent.mkdir(parents=True, exist_ok=True)
            url = f"{BUCKET}/AHI-L1b-FLDK/{prefix}/{cached.name}"
            download_with_retry(url, cached)
            chosen = cached
        source_paths[raw.name] = chosen
    try:
        timing = himawari_timing(folder, slot, CHANNELS, SEGMENTS, source_paths=source_paths)
    except (OSError, ValueError, OverflowError, EOFError, zlib.error) as exc:
        if not allow_fetch:
            raise
        # Try a verified copy in the download cache if a local header is malformed.
        for raw, cached in satellite_files(slot, local, cache):
            cached.parent.mkdir(parents=True, exist_ok=True)
            download_with_retry(f"{BUCKET}/AHI-L1b-FLDK/{prefix}/{cached.name}", cached,
                                force=cached.name in str(exc) and source_paths[raw.name] == cached)
            source_paths[raw.name] = cached
        timing = himawari_timing(folder, slot, CHANNELS, SEGMENTS, source_paths=source_paths)
    window = timing[TIME_BASIS]
    return dict(slot=slot, start=utc(window["start"]), end=utc(window["end"]), timing=timing,
                folder=folder, paths=source_paths, sources=[signature(p) for p in source_paths.values()])


def try_satellite(slot, local, cache, allow_fetch, verify_payload):
    try:
        return slot, prepare_satellite(slot, local, cache, allow_fetch, verify_payload), None
    except FileNotFoundError as exc:
        return slot, None, ("missing_source_segment", str(exc))
    except HTTPError as exc:
        reason = "source_segment_unavailable" if exc.code == 404 else "download_failed"
        return slot, None, (reason, f"HTTP {exc.code}: {exc.filename}")
    except IncompleteRead as exc:
        return slot, None, ("download_incomplete", str(exc))
    except (OSError, ValueError, OverflowError, EOFError, zlib.error) as exc:
        return slot, None, ("segment_read_failed", f"{type(exc).__name__}: {exc}")


def load_radar_day(dataset, day, expected, config):
    radar = config["radar"]
    axis = (np.arange(SHAPE[0]) - 127.5) * CELL
    if (dataset.DBZH.dims != ("time", "y", "x") or dataset.DBZH.shape[1:] != SHAPE
            or dataset.beam_support.dims != dataset.DBZH.dims or dataset.DBZH.attrs["units"] != radar["units"]
            or float(dataset.altitude.item()) != radar["height_m"]
            or dataset.attrs["scan_task"] != radar["scan_task"] or dataset.attrs["source_moment"] != radar["source_moment"]
            or CRS.from_cf(dataset.crs.attrs) != CRS_GRID or not np.array_equal(dataset.x.values, axis)
            or not np.array_equal(dataset.y.values, axis)):
        raise ValueError("CAPPI configuration or grid disagrees with the dataset configuration")
    sources = list(map(str, dataset.source_file.values))
    if len(sources) != len(set(sources)) or not set(sources) <= expected:
        raise ValueError("CAPPI has duplicate or unexpected radar sources")
    starts = dataset.time.values.astype("datetime64[ms]")
    ends = dataset.scan_end.values.astype("datetime64[ms]")
    # The August inventory was checked for this invariant. It makes independent daily solves exact.
    if not (np.all(starts < ends) and np.all(starts.astype("datetime64[D]") == np.datetime64(day))
            and np.all(ends.astype("datetime64[D]") == np.datetime64(day))):
        raise ValueError("Invalid radar interval or interval outside its UTC day")
    return [dict(source_file=source, start=start, end=end, frame_idx=index)
            for index, (source, start, end) in enumerate(zip(sources, starts, ends))]


@contextmanager
def radar_day(day, inventory_rows, legacy, out_dir, raw, config):
    expected = {row["path"] for row in inventory_rows}
    radar_paths = (radar_path(legacy, day), radar_path(out_dir / "cache", day))
    errors = []
    dataset, records, selected_path = None, [], None
    try:
        for path in radar_paths:
            if not path.exists():
                continue
            try:
                opened = xr.open_dataset(path, cache=False)
                try:
                    candidate = load_radar_day(opened, day, expected, config)
                except BaseException:
                    opened.close()
                    raise
            except (OSError, KeyError, ValueError) as exc:
                errors.append(f"{path}: {exc}")
                continue
            if dataset is None or len(candidate) > len(records):
                if dataset is not None:
                    dataset.close()
                dataset, records, selected_path = opened, candidate, path
            else:
                opened.close()
            if len(records) == len(expected):
                break
        if expected and len(records) != len(expected):
            rebuilt = radar_paths[1]
            try:
                if selected_path == rebuilt:
                    dataset.close()
                    dataset = None
                build_day(inventory_rows, config["radar"]["height_m"], CELL, raw, rebuilt.parent)
                opened = xr.open_dataset(rebuilt, cache=False)
                try:
                    candidate = load_radar_day(opened, day, expected, config)
                except BaseException:
                    opened.close()
                    raise
                if dataset is not None:
                    dataset.close()
                dataset, records, selected_path = opened, candidate, rebuilt
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                if dataset is None and selected_path == rebuilt and rebuilt.exists():
                    dataset = xr.open_dataset(rebuilt, cache=False)
                    records = load_radar_day(dataset, day, expected, config)
        yield dataset, records, selected_path, errors
    finally:
        if dataset is not None:
            dataset.close()


def radar_times(radar):
    return {"radar_file": radar["source_file"], "radar_start_utc": format_utc(radar["start"]),
            "radar_end_utc": format_utc(radar["end"])}


def radar_arrays(cap, radar, raw_path, config, geometry):
    frame = cap.isel(time=radar["frame_idx"], drop=True)
    try:
        dbzh = frame.DBZH.values
        support = frame.beam_support.values
        observed = frame.radar_observation_mask.values if "radar_observation_mask" in frame else None
        stored_valid = frame.radar_valid_mask.values if "radar_valid_mask" in frame else None
        coordinates = {name: cap[name].values for name in ("x", "y", "latitude", "longitude")}
    except (OSError, RuntimeError) as exc:
        raise SourceError(f"CAPPI read failed: {exc}") from exc
    if observed is None:
        try:
            decoded, bracketed, start, end, site, _, observed = process_volume(
                raw_path, config["radar"]["height_m"], CELL, geometry, include_observation_mask=True)
        except Exception as exc:
            raise SourceError(f"RAW radar read failed: {type(exc).__name__}: {exc}") from exc
        _, lon, lat, _, _ = geometry[site]
        if not (np.array_equal(decoded, dbzh, equal_nan=True) and np.array_equal(bracketed, support)
                and utc_ms(start) == radar["start"] and utc_ms(end) == radar["end"]
                and np.allclose(lon, coordinates["longitude"], atol=1e-6, rtol=0)
                and np.allclose(lat, coordinates["latitude"], atol=1e-6, rtol=0)):
            raise ValueError("RAW reprocessing disagrees with existing CAPPI")
    valid = np.isfinite(dbzh)
    if (dbzh.dtype != np.float32 or dbzh.shape != SHAPE or np.isinf(dbzh).any()
            or any(a.shape != SHAPE or not np.isin(a, (0, 1)).all() for a in (support, observed))
            or (valid & ~support.astype(bool)).any() or (support.astype(bool) & ~observed.astype(bool)).any()
            or (stored_valid is not None and not np.array_equal(stored_valid, valid))):
        raise ValueError("Radar arrays violate the shape, dtype or mask rules")
    return {"DBZH": dbzh, "beam_support": support.astype(np.uint8),
            "radar_observation_mask": observed.astype(np.uint8), "radar_valid_mask": valid.astype(np.uint8),
            **coordinates}


def sample_paths(out_dir, slot):
    base = out_dir / "samples" / slot[:8] / slot
    return base.with_suffix(".npz"), base.with_suffix(".json")


def cached_sample(npz, sidecar, identity):
    try:
        stored = json.loads(sidecar.read_text(encoding="utf-8"))
        quality = stored["quality"]
        valid_pixels = quality["radar_valid_pixels"]
        previous = stored["identity"]
        old_run = {key: previous[key] for key in ("config_sha256", "versions")}
        new_run = {key: identity[key] for key in old_run}
        if ({**previous, **new_run} == identity and compatible_run(old_run, new_run)
                and stored["npz_sha256"] == sha256(npz)
                and type(valid_pixels) is int and 0 <= valid_pixels <= SHAPE[0] * SHAPE[1]
                and quality["radar_valid_fraction"] == valid_pixels / (SHAPE[0] * SHAPE[1])
                and quality["data_status"] == data_status(valid_pixels, identity["quality_rule"])):
            return quality
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def day_is_complete(day, out_dir, run_info):
    path = out_dir / "index_by_day" / f"{day}.csv"
    radar_path_csv = out_dir / "radar_by_day" / path.name
    if not path.is_file() or not radar_path_csv.is_file() or (out_dir / "logs/day_errors" / f"{day}.json").exists():
        return False
    rows = read_csv(path)
    slots = set(nominal_slots(day))
    if len(rows) != len(slots) or {row["sat_slot"] for row in rows} != slots:
        return False
    if any(row["status"] == "read_error" for row in read_csv(radar_path_csv)):
        return False
    for row in rows:
        if row["status"] == "success":
            npz, sidecar = sample_paths(out_dir, row["sat_slot"])
            try:
                identity = json.loads(sidecar.read_text(encoding="utf-8"))["identity"]
                if identity["sample_id"] != row["sat_slot"] or cached_sample(npz, sidecar, {**identity, **run_info}) is None:
                    return False
            except (OSError, ValueError, KeyError, TypeError):
                return False
        elif row["status"] not in ("unmatched", "rejected") and row["reason"] != "source_segment_unavailable":
            return False
    return True


def data_status(valid_pixels, rule):
    if not valid_pixels:
        return "zero_valid_dbzh"
    if valid_pixels / (SHAPE[0] * SHAPE[1]) < rule["low_valid_fraction_threshold"]:
        return "low_valid_fraction"
    return "has_valid_dbzh"


def read_brightness_temperature(sat, cap, resampling, work_dir):
    def resample(files):
        with dask.config.set(scheduler="threads", num_workers=2), resample_folder(
            sat["folder"], source_files=files, method=resampling["method"], radius_m=resampling["radius_m"]
        ) as dataset:
            verify_grid(dataset, cap)
            return dataset.brightness_temperature.values

    if os.name != "nt":
        return resample(sat["paths"].values())
    # Give SatPy plain DAT files so its bzip2 cleanup cannot race Windows memmaps.
    work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ahi_", dir=work_dir, ignore_cleanup_errors=True) as name:
        files = []
        for compressed in sat["paths"].values():
            plain = Path(name) / compressed.stem
            with bz2.open(compressed, "rb") as src, plain.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            files.append(plain)
        try:
            return resample(files)
        finally:
            gc.collect()


def write_sample(row, sat, radar, cap, cap_source, raw, out_dir, config, run_info, geometry):
    slot = sat["slot"]
    raw_path = raw / radar["source_file"]
    has_masks = "radar_observation_mask" in cap
    try:
        radar_source = {"cappi": cap_source, "raw": signature(raw_path) if not has_masks else str(raw_path)}
    except OSError as exc:
        raise SourceError(f"RAW radar source unavailable: {exc}") from exc
    resampling = config["himawari"]["resampling_final"]
    identity = {
        "schema_version": SCHEMA, "sample_id": slot, "date_utc": row["date_utc"],
        "radar": {**radar_times(radar), "sources": radar_source, "cappi": config["radar"],
                  "mask_source": "CAPPI" if has_masks else "RAW_reconstructed_and_verified", "dtype": "float32"},
        "himawari": {**sat["timing"], "sources": sat["sources"], "units": "K", "channels": list(CHANNELS),
                     "segments": list(SEGMENTS), "resampling": resampling, "dtype": "float32",
                     "brightness_temperature_valid_mask": "1 where the corresponding channel value is finite"},
        "grid": {**config["grid"], "crs_wkt": CRS_GRID.to_wkt(), "y_orientation": "south_to_north",
                 "coordinate_units": {"x": "m", "y": "m", "latitude": "degrees_north", "longitude": "degrees_east"}},
        "matching": {**config["matching"], "overlap_sec": row["overlap_sec"],
                     "midpoint_diff_sec": row["midpoint_diff_sec"]},
        "quality_rule": config["quality"], **run_info,
    }
    npz, sidecar = sample_paths(out_dir, slot)
    quality = cached_sample(npz, sidecar, identity)
    if quality is not None:
        return quality, "reused"
    arrays = radar_arrays(cap, radar, raw_path, config, geometry)
    try:
        bt = read_brightness_temperature(sat, cap, resampling, out_dir / "cache" / "scratch")
    except Exception as exc:
        broken = [path for path in sat["paths"].values() if not verify_bz2(path)]
        if broken or isinstance(exc, (OSError, EOFError, zlib.error)):
            raise SourceError(f"Himawari read failed: {exc}. Bad bz2: {', '.join(p.name for p in broken)}") from exc
        raise
    if not np.issubdtype(bt.dtype, np.floating) or bt.shape != (len(CHANNELS), *SHAPE):
        raise ValueError(f"Unexpected Himawari shape or dtype: {bt.shape}, {bt.dtype}")
    bt = bt.astype(np.float32, copy=False)
    if np.isinf(bt).any():
        raise ValueError("Himawari brightness temperatures contain infinite values")
    arrays.update(brightness_temperature=bt, brightness_temperature_valid_mask=np.isfinite(bt).astype(np.uint8),
                  channels=np.asarray(CHANNELS), sample_id=np.asarray(slot))
    valid_pixels = int(arrays["radar_valid_mask"].sum())
    quality = {"radar_valid_pixels": valid_pixels, "radar_valid_fraction": valid_pixels / (SHAPE[0] * SHAPE[1]),
               "data_status": data_status(valid_pixels, config["quality"])}
    npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        digest = sha256(tmp)
        tmp.replace(npz)
        atomic_json(sidecar, {"identity": identity, "quality": quality, "npz_sha256": digest})
    finally:
        tmp.unlink(missing_ok=True)
    return quality, "written"


def interval_intersects(sat, radar):
    return min(sat["end"], radar["end"]) > max(sat["start"], radar["start"])


def process_day(day, slots, inventory, paths, config, run_info, args):
    local, out_dir, raw, legacy = paths
    cache = out_dir / "cache" / "himawari_raw"
    previous = out_dir / "index_by_day" / f"{day}.csv"
    retry_payload = {r["sat_slot"] for r in read_csv(previous)
                     if r["status"] == "read_error" and r["detail"].startswith("Himawari read failed:")
                     } if args.fetch_missing and previous.exists() else set()
    with radar_day(day, inventory, legacy, out_dir, raw, config) as (cap, radar, cap_path, radar_errors):
        expected = {row["path"]: row for row in inventory}
        missing = set(expected) - {r["source_file"] for r in radar}
        volume_log = radar_path(out_dir / "cache", day).with_name("volumes.csv")
        failed = {row["source"]: row["status"] for row in read_csv(volume_log)} if missing and volume_log.exists() else {}
        radar_log = [{"date_utc": day, "radar_file": name, "status": "read_error", "reason": "radar_unavailable",
                      "detail": failed.get(name) or "; ".join(radar_errors) or "Expected volume absent from CAPPI"}
                     for name in sorted(missing)]
        pool = ThreadPoolExecutor(max_workers=args.fetch_workers)
        try:
            prepared = list(pool.map(lambda slot: try_satellite(slot, local, cache, args.fetch_missing,
                                                               slot in retry_payload), slots))
        finally:
            pool.shutdown(cancel_futures=True)
        satellites = [sat for _, sat, _ in prepared if sat is not None]
        sat_indices = {sat["slot"]: s for s, sat in enumerate(satellites)}
        threshold = config["matching"]["max_midpoint_difference_seconds"] / 60
        edges = candidate_edges(satellites, radar, threshold)
        counts = Counter(s for s, _, _, _ in edges)
        match = one_to_one_match(satellites, radar, threshold)
        assigned = set()
        result, geometry = [], {}
        cap_source = signature(cap_path) if cap_path else None
        for i, (slot, sat, error) in enumerate(prepared, 1):
            nominal = f"{day}T{slot[9:11]}:{slot[11:]}:00.000Z"
            row = dict(sample_id=slot, date_utc=day, sat_slot=slot, nominal_frame_time_utc=nominal,
                       time_basis=TIME_BASIS, candidate_count=0)
            if error:
                row.update(status="read_error", stage="himawari_source", reason=error[0], detail=error[1])
            else:
                s = sat_indices[slot]
                row.update(sat_obs_start_utc=format_utc(sat["start"]), sat_obs_end_utc=format_utc(sat["end"]),
                           candidate_count=counts[s])
                if s in match:
                    r, overlap, delta = match[s]
                    assigned.add(r)
                    row.update(**radar_times(radar[r]), overlap_sec=overlap, midpoint_diff_sec=delta)
                    try:
                        quality, action = write_sample(row, sat, radar[r], cap, cap_source, raw, out_dir,
                                                       config, run_info, geometry)
                        npz, sidecar = sample_paths(out_dir, slot)
                        row.update(status="success", action=action, stage="package", **quality,
                                   npz_path=npz.relative_to(out_dir).as_posix(),
                                   json_path=sidecar.relative_to(out_dir).as_posix())
                    except SourceError as exc:
                        row.update(status="read_error", stage="package", reason="input_read_failed", detail=str(exc))
                    except Exception as exc:
                        row.update(status="processing_error", stage="package", reason="sample_processing_failed",
                                   detail=f"{type(exc).__name__}: {exc}")
                elif counts[s]:
                    row.update(status="rejected", stage="match", reason="one_to_one_conflict")
                elif any(interval_intersects(sat, r) for r in radar):
                    row.update(status="rejected", stage="match", reason="midpoint_over_limit")
                else:
                    row.update(status="unmatched", stage="match", reason="no_positive_overlap" if radar else "no_radar_available")
            result.append(row)
            if i == len(prepared) or i % 12 == 0:
                print(f"{day}: {i}/{len(prepared)} frames checked", flush=True)
        for i, r in enumerate(radar):
            if i not in assigned:
                radar_log.append(dict(date_utc=day, **radar_times(r), status="unmatched", reason="no_selected_satellite"))
        return result, radar_log


@contextmanager
def output_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit(f"Output is already in use: {folder}") from exc
        yield


def save_indexes(out_dir):
    dates = sorted((out_dir / "index_by_day").glob("2025-08-*.csv"))
    rows, summary = [], []
    for path in dates:
        day_rows = read_csv(path)
        rows.extend(day_rows)
        counts = Counter(row["status"] for row in day_rows)
        radar_rows = read_csv(out_dir / "radar_by_day" / path.name)
        radar_counts = Counter(row["status"] for row in radar_rows)
        summary.append({"date_utc": path.stem, "target_frames": len(day_rows), **{s: counts[s] for s in OUTCOMES},
                        "radar_read_error": radar_counts["read_error"], "radar_unmatched": radar_counts["unmatched"],
                        "low_valid_fraction": sum(r["data_status"] == "low_valid_fraction" for r in day_rows),
                        "zero_valid_dbzh": sum(r["data_status"] == "zero_valid_dbzh" for r in day_rows)})
    atomic_csv(out_dir / "index.csv", rows, INDEX_FIELDS)
    atomic_csv(out_dir / "daily_summary.csv", summary)
    for status in OUTCOMES:
        atomic_csv(out_dir / "logs" / f"{status}.csv", (r for r in rows if r["status"] == status), INDEX_FIELDS)
    atomic_csv(out_dir / "logs" / "radar.csv",
               (row for path in dates for row in read_csv(out_dir / "radar_by_day" / path.name)), RADAR_FIELDS)


def preflight(slots, local, legacy, out_dir, inventory, fetch_missing):
    cache = out_dir / "cache" / "himawari_raw"
    files_missing = available_bytes = available_count = existing_pairs = 0
    for slot in slots:
        npz, sidecar = sample_paths(out_dir, slot)
        if npz.is_file() and sidecar.is_file():
            existing_pairs += 1
        for raw, cached in satellite_files(slot, local, cache):
            for candidate in (cached, raw):
                try:
                    size = candidate.stat().st_size
                except FileNotFoundError:
                    continue
                if size >= MIN_BYTES:
                    available_bytes += size
                    available_count += 1
                    break
            else:
                files_missing += 1
    mib = 1024**2
    mean = max(3 * mib, available_bytes / max(1, available_count))
    raw_bytes = files_missing * mean if fetch_missing else 0
    sample_bytes = (len(slots) - existing_pairs) * 4 * mib
    rebuild_bytes = sum(len(inventory[day]) * mib for day in inventory if not radar_path(legacy, day).is_file()
                        and not radar_path(out_dir / "cache", day).is_file())
    required = int(1.15 * (raw_bytes + sample_bytes + rebuild_bytes)) + 64 * mib
    free = shutil.disk_usage(out_dir).free
    return {"target_frames": len(slots), "missing_ahi_files": files_missing, "fetch_missing": fetch_missing,
            "estimated_new_input_gib": round(raw_bytes / 1024**3, 2),
            "estimated_required_gib": round(required / 1024**3, 2), "free_gib": round(free / 1024**3, 2),
            "disk_check": "PASS" if free >= required else "FAIL"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "himawari")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--day", help="Run one complete UTC day")
    scope.add_argument("--slots", nargs="+", help="Run explicit test frames, each in the form YYYYMMDD_HHMM")
    scope.add_argument("--start-day", help="Run a UTC date range, with --end-day")
    scope.add_argument("--full-month", action="store_true", help="Run every day of August 2025")
    parser.add_argument("--end-day", help="Last day of a UTC date range, inclusive")
    parser.add_argument("--fetch-missing", action="store_true", help="Download missing AHI segments into the output cache")
    parser.add_argument("--fetch-workers", type=int, default=3, help="Maximum number of simultaneous frame downloads")
    parser.add_argument("--skip-complete-days", action="store_true", help="Skip days with valid output and no retryable failures")
    parser.add_argument("--dry-run", action="store_true", help="Only report the number of targets and estimate disk use")
    args = parser.parse_args()
    if bool(args.start_day) != bool(args.end_day) or args.fetch_workers < 1:
        parser.error("Use --start-day and --end-day together, and a positive --fetch-workers")
    if args.slots and args.skip_complete_days:
        parser.error("--skip-complete-days requires a complete-day scope")
    with args.config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_config(config)
    raw = (ROOT / config["paths"]["radar_raw"]).resolve()
    legacy = (ROOT / config["paths"]["existing_stage5"]).resolve()
    local, out_dir = args.data_dir.resolve(), args.out_dir.resolve()
    for protected in (raw, legacy, local, ROOT / "src", ROOT / "config"):
        if out_dir.is_relative_to(protected) or protected.is_relative_to(out_dir):
            parser.error(f"Use an output directory separate from {protected}")
    if args.slots:
        try:
            days = sorted({day_range(only_day=slot.split("_")[0])[0] for slot in args.slots})
        except ValueError as exc:
            parser.error(str(exc))
    else:
        days = day_range(args.start_day, args.end_day, args.day)
    slots = set(args.slots or (slot for day in days for slot in nominal_slots(day)))
    if args.slots and (len(slots) != len(args.slots) or not slots <= {s for day in days for s in nominal_slots(day)}):
        parser.error("Specify unique nominal frames in the form YYYYMMDD_HHMM, on a 10-minute UTC boundary")
    slots_per_day = {day: [slot for slot in nominal_slots(day) if slot in slots] for day in days}
    inventory = defaultdict(list, {day: [] for day in days})
    for row in read_cd2_rows(ROOT / config["paths"]["inventory"]):
        day = row["name_time"][:10]
        if day in slots_per_day:
            if row["zone"] != "UTC":
                raise ValueError(f"Radar inventory must use UTC: {row['path']}")
            inventory[day].append(row)
    if not any(inventory.values()):
        raise ValueError("No CD2 radar volumes found for the requested days")
    with output_lock(out_dir):
        mode_file = out_dir / "dataset_scope.json"
        if mode_file.exists():
            previous_scope = json.loads(mode_file.read_text(encoding="utf-8"))
            wanted = {"mode": "pilot_slots", "slots": sorted(slots)} if args.slots else {"mode": "complete_days"}
            if previous_scope != wanted:
                parser.error("Use a separate output directory for a different pilot or complete-day run")
        run_info = {"config_sha256": sha256(args.config), "versions": version_info()}
        dataset_file = out_dir / "provenance.json"
        if dataset_file.exists() and not compatible_run(json.loads(dataset_file.read_text(encoding="utf-8")), run_info):
            parser.error("Configuration or software changed. Choose a new --out-dir to keep dataset versions consistent.")
        skipped = [day for day in days if args.skip_complete_days and day_is_complete(day, out_dir, run_info)]
        days = [day for day in days if day not in skipped]
        pending_slots = [slot for day in days for slot in slots_per_day[day]]
        plan = preflight(pending_slots, local, legacy, out_dir, {day: inventory[day] for day in days}, args.fetch_missing)
        plan.update(days_to_process=len(days), skipped_complete_days=skipped)
        print(json.dumps(plan, indent=2), flush=True)
        if args.dry_run or not days:
            return
        if plan["disk_check"] != "PASS":
            raise SystemExit("Estimated space requirement exceeds free disk space")
        atomic_json(dataset_file, run_info)
        atomic_json(mode_file, {"mode": "pilot_slots", "slots": sorted(slots)} if args.slots else {"mode": "complete_days"})
        failed_days = []
        for day in days:
            print(f"Processing {day} ({len(slots_per_day[day])} frames)", flush=True)
            day_error = out_dir / "logs" / "day_errors" / f"{day}.json"
            try:
                rows, radar = process_day(day, slots_per_day[day], inventory[day], (local, out_dir, raw, legacy),
                                          config, run_info, args)
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                atomic_json(day_error, {"date_utc": day, "status": "processing_error", "detail": detail})
                failed_days.append(day)
                print(f"{day}: failed before writing daily index: {detail}", flush=True)
                continue
            atomic_csv(out_dir / "radar_by_day" / f"{day}.csv", radar, RADAR_FIELDS)
            atomic_csv(out_dir / "index_by_day" / f"{day}.csv", rows, INDEX_FIELDS)
            save_indexes(out_dir)
            day_error.unlink(missing_ok=True)
            status = Counter(row["status"] for row in rows)
            print(f"{day}: {dict(status)}, reused={sum(r.get('action') == 'reused' for r in rows)}", flush=True)
        print(f"Stage 5 output: {out_dir}", flush=True)
        if failed_days:
            raise SystemExit(f"Retry days listed in logs/day_errors: {', '.join(failed_days)}")


if __name__ == "__main__":
    main()
