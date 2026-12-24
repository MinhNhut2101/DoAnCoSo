"""Evaluate Persistence, Small U-Net (radar_only), and Small U-Net (radar_himawari) on the test split.

Supports single-seed and multi-seed checkpoints, ensemble averaging, categorical
reflectivity scores (CSI, POD, FAR, Bias at 20/35/45 dBZ), and initiation-pixel diagnostics.
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from radar_inventory import ROOT
from unet_10min_model import SmallUNet
from unet_10min_prepare import write_csv, write_json
from unet_10min_train import NowcastPairDataset, print_progress, read_pairs_csv

MODELS = ("persistence", "radar_only", "radar_himawari")
DEFAULT_THRESHOLDS_DBZ = (20.0, 35.0, 45.0)


def load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = SmallUNet(
        in_channels=ckpt["in_channels"],
        out_channels=1,
        base_channels=ckpt["base_channels"],
        dropout=ckpt.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def resolve_checkpoints(out_dir: Path, config: dict, seeds_arg: list[int] | None):
    ckpt_dir = out_dir / "checkpoints"
    t_cfg = config["training"]
    if seeds_arg is not None:
        seeds = list(seeds_arg)
        tags_a = [f"radar_only_seed{s}" for s in seeds]
        tags_b = [f"radar_himawari_seed{s}" for s in seeds]
    elif "seeds" in t_cfg and t_cfg["seeds"]:
        seeds = [int(s) for s in t_cfg["seeds"]]
        tags_a = [f"radar_only_seed{s}" for s in seeds]
        tags_b = [f"radar_himawari_seed{s}" for s in seeds]
    else:
        seeds = [int(t_cfg["seed"])]
        tags_a = ["radar_only"]
        tags_b = ["radar_himawari"]

    paths_a = [ckpt_dir / f"{t}_best.pt" for t in tags_a]
    paths_b = [ckpt_dir / f"{t}_best.pt" for t in tags_b]
    for p in paths_a + paths_b:
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
    return seeds, tags_a, tags_b, paths_a, paths_b


def compute_skill_from_counts(hits: int, misses: int, false_alarms: int, correct_neg: int) -> dict:
    total = hits + misses + false_alarms + correct_neg
    obs_yes = hits + misses
    fcst_yes = hits + false_alarms
    denom_csi = hits + misses + false_alarms
    pod = hits / obs_yes if obs_yes > 0 else None
    far = false_alarms / fcst_yes if fcst_yes > 0 else None
    csi = hits / denom_csi if denom_csi > 0 else None
    bias = fcst_yes / obs_yes if obs_yes > 0 else None
    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_negatives": correct_neg,
        "total_pixels": total,
        "observed_events": obs_yes,
        "forecast_events": fcst_yes,
        "pod": pod,
        "far": far,
        "csi": csi,
        "frequency_bias": bias,
    }


def bootstrap_diffs(pair_stats: dict, n_boot: int, seed: int):
    """Bootstrap paired differences (by pair AND by UTC day) for RMSE and MAE (dBZ)."""
    rng = np.random.default_rng(seed)
    pairs = sorted({k[1] for k in pair_stats})
    days = sorted({pair_stats[(MODELS[0], p)]["date_utc"] for p in pairs})
    day_to_pairs = defaultdict(list)
    for p in pairs:
        day_to_pairs[pair_stats[(MODELS[0], p)]["date_utc"]].append(p)

    def summarize(arr):
        return {
            "mean": float(np.mean(arr)),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    def calc_metric(model, pids, metric):
        sq = sum(pair_stats[(model, p)]["sq_both"] for p in pids)
        ab = sum(pair_stats[(model, p)]["abs_both"] for p in pids)
        px = sum(pair_stats[(model, p)]["px_both"] for p in pids)
        if px == 0:
            return np.nan
        return float(np.sqrt(sq / px)) if metric == "rmse" else float(ab / px)

    vec = {}
    day_vec = {}
    for m in MODELS:
        vec[m] = {
            "sq": np.array([pair_stats[(m, p)]["sq_both"] for p in pairs], dtype=np.float64),
            "ab": np.array([pair_stats[(m, p)]["abs_both"] for p in pairs], dtype=np.float64),
            "px": np.array([pair_stats[(m, p)]["px_both"] for p in pairs], dtype=np.float64),
        }
        day_vec[m] = {
            "sq": np.array([sum(pair_stats[(m, p)]["sq_both"] for p in day_to_pairs[d]) for d in days], dtype=np.float64),
            "ab": np.array([sum(pair_stats[(m, p)]["abs_both"] for p in day_to_pairs[d]) for d in days], dtype=np.float64),
            "px": np.array([sum(pair_stats[(m, p)]["px_both"] for p in day_to_pairs[d]) for d in days], dtype=np.float64),
        }

    comparisons = [
        ("radar_only", "persistence"),
        ("radar_himawari", "persistence"),
        ("radar_himawari", "radar_only"),
    ]
    out = {"n_bootstrap": n_boot, "seed": seed, "n_pairs": len(pairs), "n_days": len(days), "by_pair": {}, "by_day": {}}

    n_p = len(pairs)
    idx_p = rng.integers(0, n_p, size=(n_boot, n_p))
    n_d = len(days)
    idx_d = rng.integers(0, n_d, size=(n_boot, n_d))

    for a, b in comparisons:
        key = f"{a}_minus_{b}"
        out["by_pair"][key] = {}
        out["by_day"][key] = {}
        for metric in ("rmse", "mae"):
            if metric == "rmse":
                pa = np.sqrt(vec[a]["sq"][idx_p].sum(1) / vec[a]["px"][idx_p].sum(1))
                pb = np.sqrt(vec[b]["sq"][idx_p].sum(1) / vec[b]["px"][idx_p].sum(1))
                da = np.sqrt(day_vec[a]["sq"][idx_d].sum(1) / day_vec[a]["px"][idx_d].sum(1))
                db = np.sqrt(day_vec[b]["sq"][idx_d].sum(1) / day_vec[b]["px"][idx_d].sum(1))
            else:
                pa = vec[a]["ab"][idx_p].sum(1) / vec[a]["px"][idx_p].sum(1)
                pb = vec[b]["ab"][idx_p].sum(1) / vec[b]["px"][idx_p].sum(1)
                da = day_vec[a]["ab"][idx_d].sum(1) / day_vec[a]["px"][idx_d].sum(1)
                db = day_vec[b]["ab"][idx_d].sum(1) / day_vec[b]["px"][idx_d].sum(1)
            obs = calc_metric(a, pairs, metric) - calc_metric(b, pairs, metric)
            out["by_pair"][key][f"{metric}_dbz"] = {"observed": obs, **summarize(pa - pb)}
            out["by_day"][key][f"{metric}_dbz"] = {"observed": obs, **summarize(da - db)}
    return out


def plot_training_curves(out_dir: Path, tags_a: list[str], tags_b: list[str]):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for tags, label, color in [
        (tags_a, "Small U-Net (Radar only)", "#1f77b4"),
        (tags_b, "Small U-Net (Radar + Himawari)", "#d62728"),
    ]:
        multi = len(tags) > 1
        for i, tag in enumerate(tags):
            hpath = out_dir / f"history/{tag}.csv"
            if not hpath.exists():
                continue
            rows = list(csv.DictReader(hpath.open(encoding="utf-8-sig")))
            ep = [int(r["epoch"]) for r in rows]
            tr = [float(r["train_mse_norm_target_valid"]) for r in rows]
            va = [float(r["val_mse_norm_target_valid"]) for r in rows]
            vr = [float(r["val_rmse_dbz_both_valid"]) for r in rows]
            alpha_line = 0.65 if multi else 0.9
            lbl_tr = f"{label} (train)" if i == 0 else None
            lbl_va = f"{label} (val)" if i == 0 else None
            lbl_vr = f"{label}" + (f" ({len(tags)} seeds)" if multi and i == 0 else "") if i == 0 else None
            axes[0].plot(ep, tr, "--", color=color, alpha=0.55 if multi else 0.7, label=lbl_tr)
            axes[0].plot(ep, va, "-o", color=color, markersize=3.5, alpha=alpha_line, label=lbl_va)
            axes[1].plot(ep, vr, "-o", color=color, markersize=3.5, alpha=alpha_line, label=lbl_vr)

    axes[0].set(title="Loss (tập huấn luyện & validation)", xlabel="Epoch", ylabel="Training / Val MSE chuẩn hóa")
    axes[1].set(title="Validation RMSE (dBZ, ô hợp lệ cả đầu vào & mục tiêu)", xlabel="Epoch", ylabel="RMSE (dBZ)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(fig_dir / "training_curves.png", dpi=140)
    plt.close(fig)


def plot_daily_comparison(daily_rows: list[dict], out_dir: Path):
    days = sorted({r["date_utc"] for r in daily_rows})
    x = np.arange(len(days))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "rmse_dbz_both_valid", "RMSE theo ngày (dBZ)"),
        (axes[1], "mae_dbz_both_valid", "MAE theo ngày (dBZ)"),
    ]:
        for offset, m, label, color in [
            (-w, "persistence", "Persistence", "#7f7f7f"),
            (0.0, "radar_only", "Small U-Net (Radar)", "#1f77b4"),
            (w, "radar_himawari", "Small U-Net (Radar+H09)", "#d62728"),
        ]:
            vals = [float(next(r[metric] for r in daily_rows if r["date_utc"] == d and r["model"] == m)) for d in days]
            ax.bar(x + offset, vals, width=w, label=label, color=color)
        ax.set(title=title, xlabel="Ngày UTC (tập test)", ylabel="dBZ")
        ax.set_xticks(x)
        ax.set_xticklabels([d[5:] for d in days])
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("So sánh trên tập test (mặt nạ: ô DBZH hợp lệ ở cả đầu vào và mục tiêu)")
    fig.savefig(out_dir / "figures/daily_rmse_comparison.png", dpi=140)
    plt.close(fig)


def plot_threshold_scores(thr_rows: list[dict], thresholds: list[float], out_dir: Path):
    both_rows = [r for r in thr_rows if r["mask_scope"] == "both_valid"]
    x = np.arange(len(thresholds))
    w = 0.26
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "csi", "CSI (Critical Success Index, cao hơn là tốt)"),
        (axes[1], "pod", "POD (Xác suất phát hiện, cao hơn là tốt)"),
        (axes[2], "far", "FAR (Tỷ lệ báo động giả, thấp hơn là tốt)"),
    ]:
        for offset, m, label, color in [
            (-w, "persistence", "Persistence", "#7f7f7f"),
            (0.0, "radar_only", "Small U-Net (Radar)", "#1f77b4"),
            (w, "radar_himawari", "Small U-Net (Radar+H09)", "#d62728"),
        ]:
            vals = []
            for th in thresholds:
                row = next(r for r in both_rows if r["model"] == m and float(r["threshold_dbz"]) == th)
                vals.append(float(row[metric]) if row[metric] != "" else 0.0)
            ax.bar(x + offset, vals, width=w, label=label, color=color)
        ax.set(title=title, xlabel="Ngưỡng phản hồi (dBZ)", ylim=(0, 1.0))
        ax.set_xticks(x)
        ax.set_xticklabels([f">= {int(th)}" for th in thresholds])
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Điểm kỹ năng theo ngưỡng phản hồi trên mặt nạ chính (both_valid)")
    fig.savefig(out_dir / "figures/threshold_skill_scores.png", dpi=140)
    plt.close(fig)


def plot_forecast_examples(example_records: list[dict], out_dir: Path):
    """Plot input radar, target radar, predictions (A & B), and error maps (pred - target)."""
    n = len(example_records)
    fig, axes = plt.subplots(n, 6, figsize=(18.5, 3.2 * n), constrained_layout=True)
    if n == 1:
        axes = axes[None, :]
    cmap_dbz = plt.colormaps["turbo"].with_extremes(bad="lightgray")
    cmap_err = plt.colormaps["RdBu_r"].with_extremes(bad="lightgray")

    titles = [
        "Radar đầu vào (t)",
        "Radar mục tiêu (t+10m)",
        "Dự báo: U-Net Radar",
        "Dự báo: U-Net R+H09",
        "Sai số (Radar − Đích)",
        "Sai số (R+H09 − Đích)",
    ]
    for row_i, rec in enumerate(example_records):
        in_d = rec["input_dbz"]
        tg_d = rec["target_dbz"]
        pa = rec["pred_a"]
        pb = rec["pred_b"]
        ev_m = rec["both_mask"]
        ea = np.where(ev_m, pa - tg_d, np.nan)
        eb = np.where(ev_m, pb - tg_d, np.nan)
        pa_show = np.where(ev_m, pa, np.nan)
        pb_show = np.where(ev_m, pb, np.nan)

        panels = [
            (in_d, cmap_dbz, -10, 60),
            (tg_d, cmap_dbz, -10, 60),
            (pa_show, cmap_dbz, -10, 60),
            (pb_show, cmap_dbz, -10, 60),
            (ea, cmap_err, -20, 20),
            (eb, cmap_err, -20, 20),
        ]
        for col_i, (arr, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[row_i, col_i]
            im = ax.imshow(arr, origin="lower", extent=[-128, 128, -128, 128], cmap=cmap, vmin=vmin, vmax=vmax)
            ax.plot(0, 0, "k+", markersize=5)
            if row_i == 0:
                ax.set_title(titles[col_i], fontsize=10)
            if col_i == 0:
                ax.set_ylabel(f"{rec['pair_id'].replace('__to__', ' → ')}\n(both={rec['px_both']:,} ô)\nBắc (km)", fontsize=8)
            else:
                ax.set_yticklabels([])
            if row_i == n - 1:
                ax.set_xlabel("Đông (km)", fontsize=8)
            else:
                ax.set_xticklabels([])
            if col_i == 3 and row_i == 0:
                im_dbz = im
            if col_i == 5 and row_i == 0:
                im_err = im

    fig.colorbar(im_dbz, ax=axes[:, :4], label="Độ phản hồi (dBZ)", shrink=0.75, pad=0.01)
    fig.colorbar(im_err, ax=axes[:, 4:], label="Sai số dự báo − mục tiêu (dBZ)", shrink=0.75, pad=0.01)
    fig.suptitle("Minh họa dự báo CAPPI 2.000 m sau 10 phút trên tập test (xám: ngoài mặt nạ hợp lệ)")
    fig.savefig(out_dir / "figures/forecast_examples.png", dpi=140)
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/unet_10min_202508.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Evaluate specific seed checkpoints (ensemble average + per-seed breakdown)")
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    stage5_dir = ROOT / config["stage5_dir"]
    out_dir = ROOT / config["out_dir"]
    norm_stats = json.loads((out_dir / "norm_stats.json").read_bytes())
    dbz_mean = float(norm_stats["dbzh"]["mean"])
    dbz_std = float(norm_stats["dbzh"]["std"])
    thresholds = [float(t) for t in config.get("evaluation", {}).get("reflectivity_thresholds_dbz", DEFAULT_THRESHOLDS_DBZ)]

    torch.set_num_threads(config["training"]["num_threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_rows = read_pairs_csv(out_dir / "test_pairs.csv")
    seeds, tags_a, tags_b, paths_a, paths_b = resolve_checkpoints(out_dir, config, args.seeds)
    models_a = [load_model(p, device) for p in paths_a]
    models_b = [load_model(p, device) for p in paths_b]
    is_multi = len(seeds) > 1
    eval_mode = f"ensemble_{len(seeds)}seeds" if is_multi else "single_seed"
    print(f"Loaded {eval_mode} checkpoints: seeds={seeds}, params_a={models_a[0][1]['param_count']:,}, "
          f"params_b={models_b[0][1]['param_count']:,}", flush=True)

    ds_a = NowcastPairDataset(stage5_dir, test_rows, norm_stats, "radar_only")
    ds_b = NowcastPairDataset(stage5_dir, test_rows, norm_stats, "radar_himawari")
    bs = config["training"]["batch_size"]
    dl_a = DataLoader(ds_a, batch_size=bs, shuffle=False, num_workers=0)
    dl_b = DataLoader(ds_b, batch_size=bs, shuffle=False, num_workers=0)

    sorted_by_px = sorted(enumerate(test_rows), key=lambda x: int(x[1]["both_valid_pixels"]))
    pick_indices = {
        sorted_by_px[len(sorted_by_px) // 2][0],
        sorted_by_px[int(len(sorted_by_px) * 0.85)][0],
        sorted_by_px[-1][0],
    }
    example_records = []

    pair_stats = {}
    overall = {
        m: {
            "sq_both": 0.0, "abs_both": 0.0, "px_both": 0, "pairs_both": 0,
            "sq_tgt": 0.0, "abs_tgt": 0.0, "px_tgt": 0, "pairs_tgt": 0,
            "sq_init": 0.0, "abs_init": 0.0, "px_init": 0, "pairs_init": 0,
        }
        for m in MODELS
    }
    # Categorical counts: key = (mask_scope, model, threshold_dbz)
    cat_counts = defaultdict(lambda: {"hits": 0, "misses": 0, "fa": 0, "cn": 0})
    # Individual seed accumulators when running multi-seed
    seed_acc = defaultdict(lambda: {"sq_both": 0.0, "abs_both": 0.0, "px_both": 0, "sq_tgt": 0.0, "abs_tgt": 0.0, "px_tgt": 0})

    daily = defaultdict(lambda: {"sq_both": 0.0, "abs_both": 0.0, "px_both": 0, "pairs_both": 0})
    per_pair_rows = []

    t_eval = time.time()
    n_test = len(test_rows)
    offset = 0
    for (xa, y_norm, y_mask, in_mask), (xb, _, _, _) in zip(dl_a, dl_b):
        xa_dev = xa.to(device)
        xb_dev = xb.to(device)
        preds_a_seeds = [(mdl(xa_dev).cpu().numpy()[:, 0] * dbz_std + dbz_mean).astype(np.float64) for mdl, _ in models_a]
        preds_b_seeds = [(mdl(xb_dev).cpu().numpy()[:, 0] * dbz_std + dbz_mean).astype(np.float64) for mdl, _ in models_b]

        pa_dbz = np.mean(preds_a_seeds, axis=0)
        pb_dbz = np.mean(preds_b_seeds, axis=0)

        # Latest radar frame is always channel index -2 (channel -1 is its valid mask)
        in_dbz_batch = (xa.numpy()[:, -2] * dbz_std + dbz_mean).astype(np.float64)
        tg_dbz_batch = (y_norm.numpy()[:, 0] * dbz_std + dbz_mean).astype(np.float64)
        in_m_batch = in_mask.numpy()[:, 0] > 0.5
        tg_m_batch = y_mask.numpy()[:, 0] > 0.5

        for j in range(xa.shape[0]):
            idx = offset + j
            r = test_rows[idx]
            pid = r["pair_id"]
            day = r["date_utc"]
            in_d = in_dbz_batch[j]
            tg_d = tg_dbz_batch[j]
            in_m = in_m_batch[j]
            tg_m = tg_m_batch[j]
            both_m = in_m & tg_m
            init_m = (~in_m) & tg_m
            px_b = int(both_m.sum())
            px_t = int(tg_m.sum())
            px_i = int(init_m.sum())

            pers_d = np.where(in_m, in_d, 0.0)
            preds = {"persistence": pers_d, "radar_only": pa_dbz[j], "radar_himawari": pb_dbz[j]}

            if is_multi:
                for tag_list, seed_list, pred_list in (
                    (tags_a, seeds, preds_a_seeds),
                    (tags_b, seeds, preds_b_seeds),
                ):
                    for tag, p_seed in zip(tag_list, pred_list):
                        err_s = p_seed[j] - tg_d
                        if px_b:
                            eb_s = err_s[both_m]
                            seed_acc[tag]["sq_both"] += float((eb_s * eb_s).sum())
                            seed_acc[tag]["abs_both"] += float(np.abs(eb_s).sum())
                            seed_acc[tag]["px_both"] += px_b
                        if px_t:
                            et_s = err_s[tg_m]
                            seed_acc[tag]["sq_tgt"] += float((et_s * et_s).sum())
                            seed_acc[tag]["abs_tgt"] += float(np.abs(et_s).sum())
                            seed_acc[tag]["px_tgt"] += px_t

            for m in MODELS:
                err = preds[m] - tg_d
                eb = err[both_m]
                sq_b = float((eb * eb).sum()) if px_b else 0.0
                ab_b = float(np.abs(eb).sum()) if px_b else 0.0
                et = err[tg_m]
                sq_t = float((et * et).sum()) if px_t else 0.0
                ab_t = float(np.abs(et).sum()) if px_t else 0.0
                ei = err[init_m]
                sq_i = float((ei * ei).sum()) if px_i else 0.0
                ab_i = float(np.abs(ei).sum()) if px_i else 0.0

                pair_stats[(m, pid)] = {
                    "date_utc": day, "sq_both": sq_b, "abs_both": ab_b, "px_both": px_b,
                    "sq_tgt": sq_t, "abs_tgt": ab_t, "px_tgt": px_t,
                }
                ov = overall[m]
                ov["sq_both"] += sq_b; ov["abs_both"] += ab_b; ov["px_both"] += px_b
                if px_b > 0:
                    ov["pairs_both"] += 1
                ov["sq_tgt"] += sq_t; ov["abs_tgt"] += ab_t; ov["px_tgt"] += px_t
                if px_t > 0:
                    ov["pairs_tgt"] += 1
                ov["sq_init"] += sq_i; ov["abs_init"] += ab_i; ov["px_init"] += px_i
                if px_i > 0:
                    ov["pairs_init"] += 1

                dv = daily[(day, m)]
                dv["sq_both"] += sq_b; dv["abs_both"] += ab_b; dv["px_both"] += px_b
                if px_b > 0:
                    dv["pairs_both"] += 1

                per_pair_rows.append({
                    "model": m, "date_utc": day, "pair_id": pid,
                    "both_valid_pixels": px_b,
                    "both_valid_fraction": f"{px_b / 65536:.6f}",
                    "rmse_dbz_both_valid": f"{np.sqrt(sq_b / px_b):.6f}" if px_b else "",
                    "mae_dbz_both_valid": f"{ab_b / px_b:.6f}" if px_b else "",
                    "target_valid_pixels": px_t,
                    "rmse_dbz_target_valid": f"{np.sqrt(sq_t / px_t):.6f}" if px_t else "",
                })

                # Categorical counts over all three scopes
                for scope, mask_arr, px_cnt in (
                    ("both_valid", both_m, px_b),
                    ("target_valid", tg_m, px_t),
                    ("input_missing_target_valid", init_m, px_i),
                ):
                    if px_cnt == 0:
                        continue
                    o_vals = tg_d[mask_arr]
                    f_vals = preds[m][mask_arr]
                    for th in thresholds:
                        o_hit = o_vals >= th
                        f_hit = f_vals >= th
                        c = cat_counts[(scope, m, th)]
                        c["hits"] += int(np.logical_and(o_hit, f_hit).sum())
                        c["misses"] += int(np.logical_and(o_hit, ~f_hit).sum())
                        c["fa"] += int(np.logical_and(~o_hit, f_hit).sum())
                        c["cn"] += int(np.logical_and(~o_hit, ~f_hit).sum())

            if idx in pick_indices:
                example_records.append({
                    "pair_id": pid, "px_both": px_b,
                    "input_dbz": np.where(in_m, in_d, np.nan),
                    "target_dbz": np.where(tg_m, tg_d, np.nan),
                    "pred_a": pa_dbz[j], "pred_b": pb_dbz[j], "both_mask": both_m,
                })
        offset += xa.shape[0]
        print_progress("  Eval test", offset, n_test, t_eval)

    # Summary CSV (primary mask: both_valid; secondary mask: target_valid)
    total_grid_cells = len(test_rows) * 65536
    summary_rows = []
    for m in MODELS:
        ov = overall[m]
        summary_rows.append({
            "model": m,
            "evaluation_mode": "baseline" if m == "persistence" else eval_mode,
            "test_pairs_total": len(test_rows),
            "test_pairs_both_valid_nonzero": ov["pairs_both"],
            "both_valid_pixels": ov["px_both"],
            "both_valid_fraction_of_grid": f"{ov['px_both'] / total_grid_cells:.6f}",
            "rmse_dbz_both_valid": f"{np.sqrt(ov['sq_both'] / ov['px_both']):.6f}",
            "mae_dbz_both_valid": f"{ov['abs_both'] / ov['px_both']:.6f}",
            "target_valid_pixels": ov["px_tgt"],
            "target_valid_fraction_of_grid": f"{ov['px_tgt'] / total_grid_cells:.6f}",
            "rmse_dbz_target_valid": f"{np.sqrt(ov['sq_tgt'] / ov['px_tgt']):.6f}",
            "mae_dbz_target_valid": f"{ov['abs_tgt'] / ov['px_tgt']:.6f}",
        })
    write_csv(out_dir / "metrics_summary.csv", summary_rows)

    # Threshold skill scores (both_valid and target_valid)
    thr_rows = []
    for scope in ("both_valid", "target_valid"):
        for th in thresholds:
            for m in MODELS:
                c = cat_counts[(scope, m, th)]
                sk = compute_skill_from_counts(c["hits"], c["misses"], c["fa"], c["cn"])
                thr_rows.append({
                    "mask_scope": scope,
                    "threshold_dbz": f"{th:.1f}",
                    "model": m,
                    "evaluation_mode": "baseline" if m == "persistence" else eval_mode,
                    "hits": sk["hits"],
                    "misses": sk["misses"],
                    "false_alarms": sk["false_alarms"],
                    "correct_negatives": sk["correct_negatives"],
                    "observed_events": sk["observed_events"],
                    "forecast_events": sk["forecast_events"],
                    "csi": f"{sk['csi']:.6f}" if sk["csi"] is not None else "",
                    "pod": f"{sk['pod']:.6f}" if sk["pod"] is not None else "",
                    "far": f"{sk['far']:.6f}" if sk["far"] is not None else "",
                    "frequency_bias": f"{sk['frequency_bias']:.6f}" if sk["frequency_bias"] is not None else "",
                })
    write_csv(out_dir / "metrics_thresholds.csv", thr_rows)

    # Initiation / missing-input diagnostic (input_missing_here & target_valid_here)
    init_rows = []
    for m in MODELS:
        ov = overall[m]
        c20 = cat_counts[("input_missing_target_valid", m, thresholds[0])]
        sk20 = compute_skill_from_counts(c20["hits"], c20["misses"], c20["fa"], c20["cn"])
        c35 = cat_counts[("input_missing_target_valid", m, thresholds[1])] if len(thresholds) > 1 else None
        sk35 = compute_skill_from_counts(c35["hits"], c35["misses"], c35["fa"], c35["cn"]) if c35 else None
        init_rows.append({
            "model": m,
            "persistence_note": "0 dBZ fallback where input_valid=0" if m == "persistence" else eval_mode,
            "pairs_init_nonzero": ov["pairs_init"],
            "init_pixels": ov["px_init"],
            "init_fraction_of_target_valid": f"{ov['px_init'] / max(ov['px_tgt'], 1):.6f}",
            "rmse_dbz_init": f"{np.sqrt(ov['sq_init'] / ov['px_init']):.6f}" if ov["px_init"] else "",
            "mae_dbz_init": f"{ov['abs_init'] / ov['px_init']:.6f}" if ov["px_init"] else "",
            "csi_20dbz_init": f"{sk20['csi']:.6f}" if sk20["csi"] is not None else "",
            "pod_20dbz_init": f"{sk20['pod']:.6f}" if sk20["pod"] is not None else "",
            "far_20dbz_init": f"{sk20['far']:.6f}" if sk20["far"] is not None else "",
            "csi_35dbz_init": f"{sk35['csi']:.6f}" if sk35 and sk35["csi"] is not None else "",
        })
    write_csv(out_dir / "metrics_initiation.csv", init_rows)

    if is_multi:
        ms_runs = []
        ms_summary = []
        for variant, tag_list, ckpt_pairs in (
            ("radar_only", tags_a, models_a),
            ("radar_himawari", tags_b, models_b),
        ):
            rmses_b, maes_b, rmses_t = [], [], []
            for s, tag, (_, ckpt) in zip(seeds, tag_list, ckpt_pairs):
                acc = seed_acc[tag]
                rb = float(np.sqrt(acc["sq_both"] / acc["px_both"]))
                ab = float(acc["abs_both"] / acc["px_both"])
                rt = float(np.sqrt(acc["sq_tgt"] / acc["px_tgt"]))
                rmses_b.append(rb); maes_b.append(ab); rmses_t.append(rt)
                ms_runs.append({
                    "variant": variant, "seed": s, "run_tag": tag,
                    "best_epoch": ckpt["epoch"],
                    "best_val_rmse_dbz_both_valid": f"{ckpt['best_val_rmse_dbz_both_valid']:.6f}",
                    "test_rmse_dbz_both_valid": f"{rb:.6f}",
                    "test_mae_dbz_both_valid": f"{ab:.6f}",
                    "test_rmse_dbz_target_valid": f"{rt:.6f}",
                })
            ov = overall[variant]
            ms_summary.append({
                "variant": variant, "n_seeds": len(seeds), "seeds": ",".join(str(s) for s in seeds),
                "mean_test_rmse_both": f"{np.mean(rmses_b):.6f}",
                "std_test_rmse_both": f"{np.std(rmses_b, ddof=1):.6f}",
                "mean_test_mae_both": f"{np.mean(maes_b):.6f}",
                "std_test_mae_both": f"{np.std(maes_b, ddof=1):.6f}",
                "ensemble_test_rmse_both": f"{np.sqrt(ov['sq_both'] / ov['px_both']):.6f}",
                "ensemble_test_mae_both": f"{ov['abs_both'] / ov['px_both']:.6f}",
                "mean_test_rmse_target_valid": f"{np.mean(rmses_t):.6f}",
                "ensemble_test_rmse_target_valid": f"{np.sqrt(ov['sq_tgt'] / ov['px_tgt']):.6f}",
            })
        write_csv(out_dir / "metrics_multiseed_runs.csv", ms_runs)
        write_csv(out_dir / "metrics_multiseed_summary.csv", ms_summary)

    daily_rows = []
    for (day, m), dv in sorted(daily.items()):
        daily_rows.append({
            "date_utc": day, "model": m,
            "pairs_both_valid_nonzero": dv["pairs_both"],
            "both_valid_pixels": dv["px_both"],
            "rmse_dbz_both_valid": f"{np.sqrt(dv['sq_both'] / dv['px_both']):.6f}",
            "mae_dbz_both_valid": f"{dv['abs_both'] / dv['px_both']:.6f}",
        })
    write_csv(out_dir / "metrics_by_day.csv", daily_rows)
    write_csv(out_dir / "metrics_by_pair.csv", per_pair_rows)

    boot = bootstrap_diffs(pair_stats, config["evaluation"]["bootstrap_samples"], config["evaluation"]["bootstrap_seed"])
    write_json(out_dir / "metrics_bootstrap.json", boot)

    example_records.sort(key=lambda r: r["px_both"])
    plot_training_curves(out_dir, tags_a, tags_b)
    plot_daily_comparison(daily_rows, out_dir)
    plot_threshold_scores(thr_rows, thresholds, out_dir)
    plot_forecast_examples(example_records, out_dir)

    print(f"\n=== TEST METRICS (PRIMARY MASK: both_valid, mode={eval_mode}) ===")
    for r in summary_rows:
        print(f"  {r['model']:15s}: RMSE={float(r['rmse_dbz_both_valid']):.4f} dBZ | MAE={float(r['mae_dbz_both_valid']):.4f} dBZ | "
              f"[secondary target_valid RMSE={float(r['rmse_dbz_target_valid']):.4f} MAE={float(r['mae_dbz_target_valid']):.4f}]")

    print("\n=== THRESHOLD SCORES (both_valid) ===")
    for r in [x for x in thr_rows if x["mask_scope"] == "both_valid"]:
        csi_s = f"{float(r['csi']):.3f}" if r["csi"] else "N/A"
        pod_s = f"{float(r['pod']):.3f}" if r["pod"] else "N/A"
        far_s = f"{float(r['far']):.3f}" if r["far"] else "N/A"
        bias_s = f"{float(r['frequency_bias']):.3f}" if r["frequency_bias"] else "N/A"
        print(f"  thr>={float(r['threshold_dbz']):4.0f} dBZ | {r['model']:15s}: CSI={csi_s} POD={pod_s} FAR={far_s} Bias={bias_s} (obs={int(r['observed_events']):,})")

    print("\n=== INITIATION / INPUT-MISSING SUBSET (input_valid=0 & target_valid=1) ===")
    for r in init_rows:
        print(f"  {r['model']:15s}: px={int(r['init_pixels']):,} | RMSE={float(r['rmse_dbz_init']):.4f} | "
              f"MAE={float(r['mae_dbz_init']):.4f} | CSI>=20={r['csi_20dbz_init'] or 'N/A'} | CSI>=35={r['csi_35dbz_init'] or 'N/A'}")

    print("\nBootstrap 95% CI (radar_himawari - radar_only):")
    print("  by_pair:", boot["by_pair"]["radar_himawari_minus_radar_only"])
    print("  by_day: ", boot["by_day"]["radar_himawari_minus_radar_only"])


if __name__ == "__main__":
    main()
