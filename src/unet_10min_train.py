"""Train Small U-Net variants (A: radar_only, B: radar_himawari) for 10-min CAPPI nowcasting."""

import argparse
import csv
import io
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from radar_inventory import ROOT
from unet_10min_model import SmallUNet, count_parameters, masked_weighted_loss
from unet_10min_prepare import EXPECTED_CHANNELS, sha256_file, write_csv, write_json


def fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def print_progress(prefix: str, current: int, total: int, start_time: float, extra: str = "", width: int = 24):
    total = max(total, 1)
    frac = min(max(current / total, 0.0), 1.0)
    filled = int(round(width * frac))
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.time() - start_time
    eta = (elapsed / current) * (total - current) if current > 0 else 0.0
    end = "\n" if current >= total else ""
    msg = f"\r{prefix} [{bar}] {frac * 100:5.1f}% ({current}/{total}) elapsed={fmt_duration(elapsed)} ETA={fmt_duration(eta)}"
    if extra:
        msg += f" {extra}"
    sys.stdout.write(msg + "  " + end)
    sys.stdout.flush()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz_fields(path: Path, fields: tuple[str, ...]):
    with np.load(path, allow_pickle=False) as d:
        return tuple(d[k] for k in fields)


class NowcastPairDataset(Dataset):
    """Loads (input_radar, input_himawari, target_radar) strictly using masks before zero-filling.

    Normalization uses train-only mean/std over valid pixels; invalid pixels are set to 0.0
    only AFTER normalization, and their validity masks are passed as separate input channels.
    """

    def __init__(self, stage5_dir: Path, pair_rows: list[dict], norm_stats: dict, variant: str):
        if variant not in ("radar_only", "radar_himawari"):
            raise ValueError(f"Unknown variant: {variant}")
        self.stage5_dir = stage5_dir
        self.rows = pair_rows
        self.variant = variant
        self.dbz_mean = float(norm_stats["dbzh"]["mean"])
        self.dbz_std = float(norm_stats["dbzh"]["std"])
        self.bt_mean = np.array([norm_stats["brightness_temperature"][ch]["mean"] for ch in EXPECTED_CHANNELS], dtype=np.float32)[:, None, None]
        self.bt_std = np.array([norm_stats["brightness_temperature"][ch]["std"] for ch in EXPECTED_CHANNELS], dtype=np.float32)[:, None, None]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        rad_npzs = [p for p in r.get("input_radar_npzs", r["input_radar_npz"]).split("|") if p]
        rad_chans = []
        latest_in_mask_f = None
        for rel in rad_npzs:
            in_dbzh, in_mask = load_npz_fields(self.stage5_dir / rel, ("DBZH", "radar_valid_mask"))
            in_valid = in_mask.astype(bool)
            in_norm = np.zeros_like(in_dbzh, dtype=np.float32)
            in_norm[in_valid] = (in_dbzh[in_valid] - self.dbz_mean) / self.dbz_std
            in_mask_f = in_valid.astype(np.float32)
            rad_chans.append(in_norm[None])
            rad_chans.append(in_mask_f[None])
            latest_in_mask_f = in_mask_f

        tg_dbzh, tg_mask = load_npz_fields(self.stage5_dir / r["target_radar_npz"], ("DBZH", "radar_valid_mask"))
        tg_valid = tg_mask.astype(bool)
        tg_norm = np.zeros_like(tg_dbzh, dtype=np.float32)
        tg_norm[tg_valid] = (tg_dbzh[tg_valid] - self.dbz_mean) / self.dbz_std
        tg_mask_f = tg_valid.astype(np.float32)

        if self.variant == "radar_only":
            x = np.concatenate(rad_chans, axis=0)
        else:
            sat_npzs = [p for p in r.get("input_sat_npzs", r["input_sat_npz"]).split("|") if p]
            sat_chans = []
            for rel in sat_npzs:
                bt, bt_mask = load_npz_fields(
                    self.stage5_dir / rel,
                    ("brightness_temperature", "brightness_temperature_valid_mask"),
                )
                bt_valid = bt_mask.astype(bool)
                bt_norm = np.where(bt_valid, (bt - self.bt_mean) / self.bt_std, 0.0).astype(np.float32)
                bt_mask_f = bt_valid.astype(np.float32)
                sat_chans.append(bt_norm)
                sat_chans.append(bt_mask_f)
            x = np.concatenate(rad_chans + sat_chans, axis=0)

        return (
            torch.from_numpy(x),
            torch.from_numpy(tg_norm[None]),
            torch.from_numpy(tg_mask_f[None]),
            torch.from_numpy(latest_in_mask_f[None]),
        )


def read_pairs_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def evaluate_loader(model, loader, dbz_mean: float, dbz_std: float, device: torch.device, label: str = ""):
    model.eval()
    loss_sum = 0.0
    loss_px = 0
    both_sq = both_abs = 0.0
    both_px = 0
    tgt_sq = tgt_abs = 0.0
    tgt_px = 0
    n_batches = len(loader)
    t0 = time.time()
    for b_idx, (x, y_norm, y_mask, in_mask) in enumerate(loader, 1):
        x = x.to(device)
        y_norm = y_norm.to(device)
        y_mask = y_mask.to(device)
        in_mask = in_mask.to(device)
        pred_norm = model(x)

        valid_tgt = y_mask > 0.5
        diff_norm = (pred_norm - y_norm) * valid_tgt.to(pred_norm.dtype)
        loss_sum += float((diff_norm ** 2).sum().item())
        loss_px += int(valid_tgt.sum().item())

        pred_dbz = pred_norm * dbz_std + dbz_mean
        y_dbz = y_norm * dbz_std + dbz_mean
        err_dbz = pred_dbz - y_dbz

        valid_both = valid_tgt & (in_mask > 0.5)
        e_b = err_dbz[valid_both]
        if e_b.numel():
            both_sq += float((e_b ** 2).sum().item())
            both_abs += float(e_b.abs().sum().item())
            both_px += int(e_b.numel())

        e_t = err_dbz[valid_tgt]
        if e_t.numel():
            tgt_sq += float((e_t ** 2).sum().item())
            tgt_abs += float(e_t.abs().sum().item())
            tgt_px += int(e_t.numel())

        if label and (b_idx == 1 or b_idx % 5 == 0 or b_idx == n_batches):
            cur_rmse = float(np.sqrt(both_sq / both_px)) if both_px else 0.0
            print_progress(label, b_idx, n_batches, t0, extra=f"rmse={cur_rmse:.3f}")

    return {
        "mse_norm_target_valid": loss_sum / max(loss_px, 1),
        "rmse_dbz_both_valid": float(np.sqrt(both_sq / both_px)) if both_px else None,
        "mae_dbz_both_valid": both_abs / both_px if both_px else None,
        "both_valid_pixels": both_px,
        "rmse_dbz_target_valid": float(np.sqrt(tgt_sq / tgt_px)) if tgt_px else None,
        "mae_dbz_target_valid": tgt_abs / tgt_px if tgt_px else None,
        "target_valid_pixels": tgt_px,
    }


def smoke_test(config: dict, stage5_dir: Path, out_dir: Path, norm_stats: dict, device: torch.device):
    """Run forward pass, masked loss (including injected NaN outside mask), backward, and metric check."""
    print("=== SMOKE TEST ===", flush=True)
    train_rows = read_pairs_csv(out_dir / "train_pairs.csv")[:4]
    val_rows = read_pairs_csv(out_dir / "validation_pairs.csv")[:2]
    m_cfg = config["model"]
    t_cfg = config["training"]
    loss_name = t_cfg.get("loss", "masked_mse_normalized_target_valid")
    loss_params = t_cfg.get("loss_params", {})
    dbz_mean = float(norm_stats["dbzh"]["mean"])
    dbz_std = float(norm_stats["dbzh"]["std"])
    base_seed = int(t_cfg.get("seeds", [t_cfg["seed"]])[0])

    for variant, expected_ch in ((m_cfg["variant_a_name"], m_cfg["variant_a_in_channels"]),
                                 (m_cfg["variant_b_name"], m_cfg["variant_b_in_channels"])):
        set_seed(base_seed)
        ds = NowcastPairDataset(stage5_dir, train_rows, norm_stats, variant)
        dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
        x, y_norm, y_mask, in_mask = next(iter(dl))
        assert x.shape == (2, expected_ch, 256, 256), f"Bad input shape: {x.shape}, expected (2, {expected_ch}, 256, 256)"
        assert torch.isfinite(x).all(), f"Non-finite input in {variant}"
        assert torch.isfinite(y_norm).all(), "Non-finite normalized target"
        assert set(torch.unique(in_mask).tolist()).issubset({0.0, 1.0})
        assert set(torch.unique(y_mask).tolist()).issubset({0.0, 1.0})

        model = SmallUNet(expected_ch, 1, base_channels=m_cfg["base_channels"], dropout=m_cfg["dropout"]).to(device)
        n_params = count_parameters(model)
        pred = model(x.to(device))
        assert pred.shape == (2, 1, 256, 256)

        # Verify masked loss ignores NaNs placed outside y_mask!
        y_nan = y_norm.clone().to(device)
        y_nan[y_mask.to(device) < 0.5] = float("nan")
        y_dbz_nan = y_nan * dbz_std + dbz_mean
        loss = masked_weighted_loss(pred, y_nan, y_mask.to(device), target_dbz=y_dbz_nan,
                                    loss_name=loss_name, loss_params=loss_params)
        assert torch.isfinite(loss), f"Loss became non-finite with NaNs outside mask: {loss}"
        loss.backward()
        grad_ok = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert grad_ok, f"Non-finite gradient in {variant}"

        val_ds = NowcastPairDataset(stage5_dir, val_rows, norm_stats, variant)
        val_dl = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)
        metrics = evaluate_loader(model, val_dl, dbz_mean, dbz_std, device)
        print(f"  {variant:15s}: in_ch={expected_ch:2d} params={n_params:,} loss({loss_name})={loss.item():.4f} "
              f"val_rmse_both={metrics['rmse_dbz_both_valid']:.3f} dBZ (px={metrics['both_valid_pixels']:,})", flush=True)
    print("Smoke test PASSED.", flush=True)


def build_scheduler(optimizer, t_cfg: dict, epochs: int):
    sched_name = str(t_cfg.get("scheduler", "none") or "none").lower()
    if sched_name == "none":
        return sched_name, None
    if sched_name == "reduce_on_plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(t_cfg.get("scheduler_factor", 0.5)),
            patience=int(t_cfg.get("scheduler_patience", 2)),
            min_lr=float(t_cfg.get("min_lr", 1e-5)),
        )
        return sched_name, sched
    if sched_name == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
            eta_min=float(t_cfg.get("min_lr", 1e-5)),
        )
        return sched_name, sched
    raise ValueError(f"Unsupported scheduler: {sched_name}")


def train_variant(
    variant: str,
    in_channels: int,
    config: dict,
    stage5_dir: Path,
    out_dir: Path,
    norm_stats: dict,
    device: torch.device,
    seed: int,
    run_tag: str,
    epochs_override: int | None = None,
    skip_existing: bool = False,
):
    t_cfg = config["training"]
    m_cfg = config["model"]
    loss_name = t_cfg.get("loss", "masked_mse_normalized_target_valid")
    loss_params = t_cfg.get("loss_params", {})
    set_seed(seed)

    ckpt_dir = out_dir / "checkpoints"
    hist_dir = out_dir / "history"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hist_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_tag}_best.pt"
    hist_path = hist_dir / f"{run_tag}.csv"

    if skip_existing and ckpt_path.exists() and hist_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hist_rows = list(csv.DictReader(hist_path.open(encoding="utf-8-sig")))
        print(f"\n=== SKIP EXISTING {run_tag} (seed={seed}, best_ep={ckpt['epoch']}, best_val_rmse={ckpt['best_val_rmse_dbz_both_valid']:.3f}) ===", flush=True)
        return {
            "variant": variant,
            "run_tag": run_tag,
            "seed": seed,
            "in_channels": in_channels,
            "param_count": ckpt["param_count"],
            "epochs_run": len(hist_rows),
            "best_epoch": ckpt["epoch"],
            "best_val_rmse_dbz_both_valid": ckpt["best_val_rmse_dbz_both_valid"],
            "checkpoint": str(ckpt_path.resolve().relative_to(ROOT).as_posix()) if ckpt_path.resolve().is_relative_to(ROOT) else str(ckpt_path.resolve()),
            "history_csv": str(hist_path.resolve().relative_to(ROOT).as_posix()) if hist_path.resolve().is_relative_to(ROOT) else str(hist_path.resolve()),
            "train_seconds": sum(float(r["epoch_seconds"]) for r in hist_rows) if hist_rows else 0.0,
        }

    train_rows = read_pairs_csv(out_dir / "train_pairs.csv")
    val_rows = read_pairs_csv(out_dir / "validation_pairs.csv")

    train_ds = NowcastPairDataset(stage5_dir, train_rows, norm_stats, variant)
    val_ds = NowcastPairDataset(stage5_dir, val_rows, norm_stats, variant)

    nw = t_cfg["num_workers"]
    train_loader = DataLoader(
        train_ds, batch_size=t_cfg["batch_size"], shuffle=True,
        num_workers=nw, persistent_workers=(nw > 0), pin_memory=False,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_ds, batch_size=t_cfg["batch_size"], shuffle=False,
        num_workers=nw, persistent_workers=(nw > 0), pin_memory=False,
    )

    model = SmallUNet(in_channels, 1, base_channels=m_cfg["base_channels"], dropout=m_cfg["dropout"]).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t_cfg["learning_rate"], weight_decay=t_cfg["weight_decay"])

    dbz_mean = float(norm_stats["dbzh"]["mean"])
    dbz_std = float(norm_stats["dbzh"]["std"])
    epochs = epochs_override if epochs_override is not None else t_cfg["epochs"]
    patience = t_cfg["early_stopping_patience"]
    max_batches = t_cfg.get("max_train_batches_per_epoch")
    sched_name, scheduler = build_scheduler(optimizer, t_cfg, epochs)

    print(f"\n=== TRAINING {run_tag} (variant={variant}, seed={seed}, in_ch={in_channels}, params={n_params:,}, "
          f"epochs={epochs}, bs={t_cfg['batch_size']}, lr={t_cfg['learning_rate']}, sched={sched_name}, loss={loss_name}) ===", flush=True)
    history = []
    best_rmse = float("inf")
    best_epoch = -1
    no_improve = 0
    t_start_all = time.time()

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_px = 0
        batches = 0
        cur_lr = optimizer.param_groups[0]["lr"]
        total_tr_batches = min(len(train_loader), max_batches) if max_batches is not None else len(train_loader)
        for b_idx, (x, y_norm, y_mask, _) in enumerate(train_loader, 1):
            x = x.to(device)
            y_norm = y_norm.to(device)
            y_mask = y_mask.to(device)
            y_dbz = y_norm * dbz_std + dbz_mean
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = masked_weighted_loss(
                pred, y_norm, y_mask, target_dbz=y_dbz,
                loss_name=loss_name, loss_params=loss_params,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            px = int((y_mask > 0.5).sum().item())
            tr_loss_sum += float(loss.item()) * px
            tr_px += px
            batches += 1
            if b_idx == 1 or b_idx % 5 == 0 or b_idx == total_tr_batches:
                running_loss = tr_loss_sum / max(tr_px, 1)
                overall_pct = ((epoch - 1) + b_idx / max(total_tr_batches, 1)) / epochs * 100.0
                print_progress(
                    f"  [{run_tag}] ep {epoch:02d}/{epochs:02d} (total {overall_pct:4.1f}%) train",
                    b_idx, total_tr_batches, t_ep, extra=f"loss={running_loss:.4f} lr={cur_lr:.1e}"
                )
            if max_batches is not None and b_idx >= max_batches:
                break

        tr_mse = tr_loss_sum / max(tr_px, 1)
        val_m = evaluate_loader(
            model, val_loader, dbz_mean, dbz_std, device,
            label=f"  [{run_tag}] ep {epoch:02d}/{epochs:02d} val  "
        )
        val_rmse = val_m["rmse_dbz_both_valid"]
        ep_sec = time.time() - t_ep

        if scheduler is not None:
            if sched_name == "reduce_on_plateau":
                scheduler.step(val_rmse)
            else:
                scheduler.step()

        improved = val_rmse < best_rmse
        if improved:
            best_rmse = val_rmse
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "variant": variant,
                "run_tag": run_tag,
                "seed": seed,
                "in_channels": in_channels,
                "base_channels": m_cfg["base_channels"],
                "dropout": m_cfg["dropout"],
                "param_count": n_params,
                "epoch": epoch,
                "best_val_rmse_dbz_both_valid": best_rmse,
                "val_metrics": val_m,
                "norm_stats": norm_stats,
                "model_state_dict": model.state_dict(),
                "config": config,
            }, ckpt_path)
        else:
            no_improve += 1

        rec = {
            "epoch": epoch,
            "lr": f"{cur_lr:.6g}",
            "train_mse_norm_target_valid": f"{tr_mse:.6f}",
            "val_mse_norm_target_valid": f"{val_m['mse_norm_target_valid']:.6f}",
            "val_rmse_dbz_both_valid": f"{val_m['rmse_dbz_both_valid']:.6f}",
            "val_mae_dbz_both_valid": f"{val_m['mae_dbz_both_valid']:.6f}",
            "val_rmse_dbz_target_valid": f"{val_m['rmse_dbz_target_valid']:.6f}",
            "val_mae_dbz_target_valid": f"{val_m['mae_dbz_target_valid']:.6f}",
            "train_batches": batches,
            "epoch_seconds": f"{ep_sec:.2f}",
            "is_best": int(improved),
        }
        history.append(rec)
        write_csv(hist_path, history)
        mark = " *BEST*" if improved else ""
        print(f"  ep {epoch:02d}/{epochs:02d} ({ep_sec:.1f}s) lr={cur_lr:.1e} | tr_loss={tr_mse:.4f} | "
              f"val_mse={val_m['mse_norm_target_valid']:.4f} | "
              f"val_rmse_both={val_rmse:.3f} dBZ | val_mae_both={val_m['mae_dbz_both_valid']:.3f} | "
              f"val_rmse_tgt={val_m['rmse_dbz_target_valid']:.3f}{mark}", flush=True)

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience}, best epoch={best_epoch}).", flush=True)
            break

    total_sec = time.time() - t_start_all
    return {
        "variant": variant,
        "run_tag": run_tag,
        "seed": seed,
        "in_channels": in_channels,
        "param_count": n_params,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_rmse_dbz_both_valid": best_rmse,
        "checkpoint": str(ckpt_path.resolve().relative_to(ROOT).as_posix()) if ckpt_path.resolve().is_relative_to(ROOT) else str(ckpt_path.resolve()),
        "history_csv": str(hist_path.resolve().relative_to(ROOT).as_posix()) if hist_path.resolve().is_relative_to(ROOT) else str(hist_path.resolve()),
        "train_seconds": round(total_sec, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/unet_10min_202508.json")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=["radar_only", "radar_himawari"],
                        default=["radar_only", "radar_himawari"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Optional seed list; overrides config training.seeds / training.seed")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip (variant, seed) if checkpoint and history CSV already exist")
    args = parser.parse_args()

    config = json.loads(args.config.read_bytes())
    stage5_dir = ROOT / config["stage5_dir"]
    out_dir = ROOT / config["out_dir"]
    norm_stats = json.loads((out_dir / "norm_stats.json").read_bytes())

    t_cfg = config["training"]
    if args.seeds is not None:
        seeds = list(args.seeds)
        use_seed_suffix = True
    elif "seeds" in t_cfg and t_cfg["seeds"]:
        seeds = [int(s) for s in t_cfg["seeds"]]
        use_seed_suffix = True
    else:
        seeds = [int(t_cfg["seed"])]
        use_seed_suffix = False

    torch.set_num_threads(t_cfg["num_threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | torch={torch.__version__} | threads={torch.get_num_threads()} | seeds={seeds}", flush=True)

    smoke_test(config, stage5_dir, out_dir, norm_stats, device)
    if args.smoke_only:
        return

    m_cfg = config["model"]
    ch_map = {
        m_cfg["variant_a_name"]: m_cfg["variant_a_in_channels"],
        m_cfg["variant_b_name"]: m_cfg["variant_b_in_channels"],
    }
    meta_path = out_dir / "run_metadata.json"
    existing_runs = {}
    if meta_path.exists():
        existing_runs = json.loads(meta_path.read_bytes()).get("runs", {})

    def save_metadata():
        cfg_resolved = args.config.resolve()
        cfg_display = str(cfg_resolved.relative_to(ROOT).as_posix()) if cfg_resolved.is_relative_to(ROOT) else str(cfg_resolved)
        write_json(meta_path, {
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config_path": cfg_display,
            "config_sha256": sha256_file(cfg_resolved),
            "config": config,
            "python": platform.python_version(),
            "libraries": {
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "device": str(device),
            "torch_num_threads": torch.get_num_threads(),
            "runs": existing_runs,
        })

    for seed in seeds:
        for variant in args.variants:
            run_tag = f"{variant}_seed{seed}" if use_seed_suffix else variant
            existing_runs[run_tag] = train_variant(
                variant, ch_map[variant], config, stage5_dir, out_dir, norm_stats, device,
                seed=seed, run_tag=run_tag, epochs_override=args.epochs, skip_existing=args.skip_existing,
            )
            save_metadata()
    print(f"\nSaved run metadata to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
