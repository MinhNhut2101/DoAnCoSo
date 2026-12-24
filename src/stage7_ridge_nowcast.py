"""Create leak-checked nowcast pairs and benchmark two local ridge regressions."""

import argparse
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

# Small Gram matrices gain little from nested BLAS threads during parallel feature extraction.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.ndimage import uniform_filter

from stage1_2_data_audit import read_csv, require
from radar_inventory import OUT, ROOT
from stage5_dataset_build import sample_paths, sha256
from pipeline_utils import atomic_csv, atomic_json, day_range

CONFIG = ROOT / "config/stage7_202508.json"
SPLITS = ("train", "validation", "test")
MODELS = ("persistence", "radar_only", "radar_himawari")
BANDS = ("B08", "B13", "B14", "B15", "B16")
RADAR_FEATURES = ("intercept", "DBZH_40", "radar_valid", "local_dbzh_5", "local_valid_fraction_5",
                  "local_dbzh_15", "local_valid_fraction_15", "local_dbzh_31", "local_valid_fraction_31", "x", "y")
FEATURES = (*RADAR_FEATURES, *(f"{band}_{scale}" for band in BANDS for scale in ("center", "mean_9", "mean_25")))


def from_utc(value):
    t = datetime.fromisoformat(value)
    require(t.utcoffset() == timedelta(0), f"Expected UTC: {value}")
    return t


def load_catalog(stage5, stage6):
    qa = json.loads((stage6 / "summary.json").read_bytes())
    require(qa["qa_status"] == "PASS" and qa["qa_passed"] == qa["qa_attempted"] > 0
            and qa["stage5_index_sha256"] == sha256(stage5 / "index.csv"), "Stage 6 QA is missing, incomplete, or stale")
    good = {row["sample_id"]: row for row in read_csv(stage5 / "index.csv") if row["status"] == "success"}
    measured = read_csv(stage6 / "sample_qa.csv")
    require(len(measured) == len(good) == qa["qa_passed"] and set(good) == {row["sample_id"] for row in measured},
            "QA sample list disagrees with Stage 5")
    catalog = {}
    for row in measured:
        old = good[row["sample_id"]]
        for key in ("sat_slot", "npz_path", "json_path", "nominal_frame_time_utc", "radar_start_utc", "radar_end_utc"):
            require(old[key] == row[key], f"QA and Stage 5 disagree on {key} for {row['sample_id']}")
        nominal = from_utc(row["nominal_frame_time_utc"])
        require(nominal.date().isoformat() == row["date_utc"] and nominal not in catalog, "Invalid or duplicate nominal frame")
        catalog[nominal] = {**row, "radar_start": from_utc(row["radar_start_utc"]), "radar_end": from_utc(row["radar_end_utc"]),
                            "sat_end": from_utc(old["sat_obs_end_utc"])}
    return catalog, qa


def make_pairs(catalog, qa, config):
    day_split = {}
    for split in SPLITS:
        for day in day_range(*config[f"{split}_days_utc"]):
            require(day not in day_split, f"Split date reused: {day}")
            day_split[day] = split
    require(set(day_split) == set(day_range(*qa["period_utc"])), "Splits do not cover the audited period")
    lag = timedelta(seconds=config["lead_seconds"])
    tolerance = config["lead_tolerance_seconds"]
    result, excluded = defaultdict(list), Counter()
    seen_samples, seen_cycles = {}, {}
    for stamp, target in sorted(catalog.items()):
        if not int(target["radar_valid_pixels"]) or float(target["radar_valid_fraction"]) < config["min_target_valid_fraction"]:
            excluded["target_below_coverage"] += 1
            continue
        prev_stamp = stamp - lag
        if stamp.date() != prev_stamp.date():
            excluded["cross_day"] += 1
            continue
        source = catalog.get(prev_stamp)
        if source is None:
            excluded["missing_previous_frame"] += 1
            continue
        issue = source["radar_end"]
        lead = (target["radar_end"] - issue).total_seconds()
        if abs(lead - lag.total_seconds()) > tolerance:
            excluded["outside_actual_lead_tolerance"] += 1
            continue
        if source["sat_end"] > issue or target["radar_start"] <= issue:
            excluded["observations_not_causal"] += 1
            continue
        day = target["date_utc"]
        split = day_split[day]
        for row in (source, target):
            require(row["date_utc"] == day, "Pair crosses UTC day")
            require(seen_samples.setdefault(row["sample_id"], split) == split, "Sample crosses splits")
            require(seen_cycles.setdefault(row["sat_slot"], split) == split, "Himawari cycle crosses splits")
        result[split].append({"split": split, "date_utc": day, "input_id": source["sample_id"], "target_id": target["sample_id"],
                              "input_ahi_cycle": source["sat_slot"], "target_ahi_cycle": target["sat_slot"],
                              "input_time_utc": issue.isoformat(), "input_ahi_end_utc": source["sat_end"].isoformat(),
                              "target_start_utc": target["radar_start"].isoformat(), "target_time_utc": target["radar_end"].isoformat(),
                              "nominal_lead_seconds": config["lead_seconds"], "actual_lead_seconds": lead,
                              "input_npz_path": source["npz_path"], "target_npz_path": target["npz_path"],
                              "target_valid_pixels": int(target["radar_valid_pixels"]), "target_valid_fraction": float(target["radar_valid_fraction"])})
    require(all(result[split] for split in SPLITS), "At least one split has no valid forecast pairs")
    return result, dict(excluded), day_split


def read_frame(root, slot, fields):
    path, sidecar = sample_paths(root, slot)
    require(path.resolve().is_relative_to(root), "Invalid sample path")
    meta = json.loads(sidecar.read_bytes())
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == meta["npz_sha256"], f"NPZ changed after QA: {slot}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return tuple(data[name] for name in fields)


def frame_features(dbzh, radar_mask, bt):
    radar = np.where(radar_mask, dbzh, 0).astype(np.float32) / 40
    mask = radar_mask.astype(np.float32)
    ny, nx = dbzh.shape
    x, y = np.meshgrid(np.linspace(-1, 1, nx, dtype=np.float32), np.linspace(-1, 1, ny, dtype=np.float32))
    features = [np.ones_like(radar), radar, mask]
    for size in (5, 15, 31):
        coverage = uniform_filter(mask, size=size, mode="constant")
        total = uniform_filter(radar, size=size, mode="constant")
        mean = np.divide(total, coverage, out=np.zeros_like(radar), where=coverage > 1e-7)
        features.extend((mean, coverage))
    features.extend((x, y))
    for band in bt:
        norm = (band - 250) / 40
        features.extend((norm, uniform_filter(norm, size=9, mode="nearest"), uniform_filter(norm, size=25, mode="nearest")))
    return features


def pair_data(root, pair, cap, seed, fallback):
    dbzh, mask, bt = read_frame(root, pair["input_id"], ("DBZH", "radar_valid_mask", "brightness_temperature"))
    target, valid = read_frame(root, pair["target_id"], ("DBZH", "radar_valid_mask"))
    indices = np.flatnonzero(valid)
    require(len(indices) == pair["target_valid_pixels"] and np.isfinite(bt).all(), f"Features or labels disagree with QA: {pair['target_id']}")
    count = len(indices)
    if cap and count > cap:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(indices, size=cap, replace=False))
    raw = dbzh.ravel()[indices]
    source_valid = mask.ravel()[indices].astype(bool)
    persistence = np.where(source_valid, raw, fallback).astype(np.float64)
    x = np.column_stack([field.ravel()[indices] for field in frame_features(dbzh, mask, bt)]).astype(np.float64)
    return x, target.ravel()[indices].astype(np.float64), persistence, source_valid, count / len(indices)


def iter_pairs(executor, dataset, rows, cap, config):
    def load(item):
        i, row = item
        return pair_data(dataset, row, cap, config["seed"] + i, config["persistence_missing_input_dbzh"])

    # Bound pending feature arrays on machines with limited memory.
    for start in range(0, len(rows), 16):
        items = enumerate(rows[start:start + 16], start)
        yield from zip(rows[start:start + 16], executor.map(load, items))


class FitStats:
    def __init__(self):
        self.gram = np.zeros((len(FEATURES), len(FEATURES)))
        self.xy = np.zeros(len(FEATURES))
        self.yy = 0.0
        self.count = 0.0

    def add(self, x, y, weight):
        self.gram += weight * (x.T @ x)
        self.xy += weight * (x.T @ y)
        self.yy += weight * (y @ y)
        self.count += weight * len(y)

    def fit(self, size, penalty):
        gram = self.gram[:size, :size] / self.count
        rhs = self.xy[:size] / self.count
        scale = np.sqrt(np.maximum(np.diag(gram) - gram[0] ** 2, 1e-8))
        scale[0] = 1
        reg = np.eye(size) * penalty
        reg[0, 0] = 0
        result = np.linalg.solve(gram / np.outer(scale, scale) + reg, rhs / scale) / scale
        return result

    def rmse(self, weights):
        size = len(weights)
        error = self.yy - 2 * weights @ self.xy[:size] + weights @ self.gram[:size, :size] @ weights
        return float(np.sqrt(max(0, error / self.count)))


class Scores:
    def __init__(self):
        self.squared = 0.0
        self.absolute = 0.0
        self.pixels = 0
        self.pairs = 0

    def add(self, differences):
        if differences.size:
            self.squared += float(differences @ differences)
            self.absolute += float(np.abs(differences).sum())
            self.pixels += differences.size
            self.pairs += 1

    def report(self):
        return {"pairs": self.pairs, "pixels": self.pixels, "squared_error_sum": self.squared,
                "absolute_error_sum": self.absolute, "rmse_dbz": float(np.sqrt(self.squared / self.pixels)) if self.pixels else None,
                "mae_dbz": self.absolute / self.pixels if self.pixels else None}


def score_test(data, weights):
    overall = defaultdict(Scores)
    daily = defaultdict(Scores)
    per_pair = []
    for i, (pair, (x, actual, persistence, source_valid, _)) in enumerate(data, 1):
        predictions = {"persistence": persistence, **{name: x[:, :len(w)] @ w for name, w in weights.items()}}
        band = "0.1_to_1_pct" if pair["target_valid_fraction"] < .01 else "1_to_5_pct" if pair["target_valid_fraction"] < .05 else "at_least_5_pct"
        for name, predicted in predictions.items():
            difference = predicted - actual
            require(np.isfinite(difference).all(), f"Non-finite error: {pair['target_id']}")
            indiv = Scores()
            indiv.add(difference)
            per_pair.append({"model": name, "date_utc": pair["date_utc"], "input_id": pair["input_id"], "target_id": pair["target_id"],
                             "target_valid_fraction": pair["target_valid_fraction"], "input_missing_label_pixels": int((~source_valid).sum()),
                             **indiv.report()})
            overall[name, "all"].add(difference)
            overall[name, band].add(difference)
            overall[name, "input_radar_valid_here"].add(difference[source_valid])
            overall[name, "input_radar_missing_here"].add(difference[~source_valid])
            daily[pair["date_utc"], name].add(difference)
        if i % 200 == 0:
            print(f"Test pairs scored: {i}", flush=True)
    return ([{"model": name, "subset": subset, **score.report()} for (name, subset), score in overall.items()],
            [{"date_utc": day, "model": name, **score.report()} for (day, name), score in sorted(daily.items())], per_pair)


def validate_config(config):
    require(config["lead_seconds"] == 600 and 0 <= config["lead_tolerance_seconds"] < 60
            and config["min_target_valid_fraction"] == 0.001, "Expected nominal 10-minute lead and a 0.1% target threshold")
    require(type(config["train_pixels_per_pair"]) is int and config["train_pixels_per_pair"] > 0,
            "Train pixel cap must be a positive integer")
    require(bool(config["ridge_penalties"]) and all(np.isfinite(p) and p > 0 for p in config["ridge_penalties"])
            and np.isfinite(config["persistence_missing_input_dbzh"]), "Invalid penalties or missing-input fill")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--stage5-dir", type=Path, default=OUT / "rework_stage5")
    parser.add_argument("--stage6-dir", type=Path, default=OUT / "rework_stage6")
    parser.add_argument("--out-dir", type=Path, default=OUT / "rework_stage7")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    config = json.loads(args.config.read_bytes())
    validate_config(config)
    dataset, stage6, out = (p.resolve() for p in (args.stage5_dir, args.stage6_dir, args.out_dir))
    if any(out.is_relative_to(d) or d.is_relative_to(out) for d in (dataset, stage6)):
        parser.error("Use an output directory separate from the audited dataset")
    catalog, qa = load_catalog(dataset, stage6)
    pairs, excluded, day_split = make_pairs(catalog, qa, config)
    split_summary = {}
    for name in SPLITS:
        atomic_csv(out / f"{name}_pairs.csv", pairs[name])
        lead = [r["actual_lead_seconds"] for r in pairs[name]]
        split_summary[name] = {"days_utc": [d for d in sorted(day_split) if day_split[d] == name],
                               "pairs": len(lead), "target_valid_pixels": sum(r["target_valid_pixels"] for r in pairs[name]),
                               "actual_lead_seconds": {"min": min(lead), "median": float(np.median(lead)), "max": max(lead)}}
    atomic_json(out / "splits.json", {"config": config, "config_sha256": sha256(args.config),
                                     "stage5_index_sha256": qa["stage5_index_sha256"], "stage6_catalog_sha256": sha256(stage6 / "sample_qa.csv"),
                                     "stage5_dir": dataset.as_posix(), "excluded": excluded, "splits": split_summary,
                                     "cross_split_sample_or_ahi_cycle_count": 0})
    print(f"Pairs: { {name: len(pairs[name]) for name in SPLITS} }; exclusions: {excluded}", flush=True)
    if args.prepare_only:
        return

    training, validation = FitStats(), FitStats()
    seen_train_pixels = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for name, stats, cap in (("train", training, config["train_pixels_per_pair"]), ("validation", validation, 0)):
            for count, (_, (x, y, _, _, weight)) in enumerate(iter_pairs(executor, dataset, pairs[name], cap, config), 1):
                stats.add(x, y, weight)
                if name == "train":
                    seen_train_pixels += len(y)
                if count % 500 == 0 or count == len(pairs[name]):
                    print(f"{name} statistics: {count}/{len(pairs[name])}", flush=True)
        weights, validation_scores, fitted = {}, [], {}
        for name, size in (("radar_only", len(RADAR_FEATURES)), ("radar_himawari", len(FEATURES))):
            candidates = []
            for penalty in config["ridge_penalties"]:
                w = training.fit(size, penalty)
                score = validation.rmse(w)
                candidates.append((score, penalty, w))
                validation_scores.append({"model": name, "ridge_penalty": penalty, "validation_rmse_dbz": score})
            score, penalty, w = min(candidates, key=lambda run: (run[0], run[1]))
            weights[name] = w
            fitted[name] = {"ridge_penalty": penalty, "validation_rmse_dbz": score, "weights": dict(zip(FEATURES[:size], w.tolist()))}
        atomic_csv(out / "validation_metrics.csv", validation_scores)
        atomic_json(out / "model_weights.json", {"method": "local ridge regression", "train_pixel_draws": seen_train_pixels,
                                                 "effective_train_pixels": training.count, "models": fitted})
        metrics, daily, by_pair = score_test(iter_pairs(executor, dataset, pairs["test"], 0, config), weights)
    overall = {row["model"]: row for row in metrics if row["subset"] == "all"}
    require(set(overall) == set(MODELS) and all(row["pairs"] == split_summary["test"]["pairs"] and
            row["pixels"] == split_summary["test"]["target_valid_pixels"] for row in overall.values()), "Models used different test coverage")
    atomic_csv(out / "test_metrics.csv", metrics)
    atomic_csv(out / "test_by_day.csv", daily)
    atomic_csv(out / "test_by_pair.csv", by_pair)
    atomic_json(out / "summary.json", {"status": "complete", "method": "local ridge regression", "splits": split_summary,
                                      "test_metrics": overall, "validation_selected": {k: v["ridge_penalty"] for k, v in fitted.items()},
                                      "test_input_missing_label_pixels": sum(r["input_missing_label_pixels"] for r in by_pair if r["model"] == "persistence"),
                                      "evaluation_mask": "target radar_valid_mask", "persistence_missing_input_dbzh": config["persistence_missing_input_dbzh"],
                                      "script_sha256": sha256(Path(__file__))})
    print(json.dumps({k: {"rmse_dbz": v["rmse_dbz"], "mae_dbz": v["mae_dbz"]} for k, v in overall.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
