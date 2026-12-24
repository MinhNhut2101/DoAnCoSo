"""Small U-Net architecture for 10-minute 256x256 CAPPI reflectivity nowcasting."""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 conv layers with BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallUNet(nn.Module):
    """Compact 3-level U-Net outputting a single 256x256 normalized DBZH map.

    With base_channels=8:
      - Variant A (radar_only, in_channels=2):      121,105 parameters
      - Variant B (radar_himawari, in_channels=12): 121,825 parameters
    """

    def __init__(self, in_channels: int, out_channels: int = 1, base_channels: int = 8, dropout: float = 0.0):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = DoubleConv(in_channels, c1, dropout=0.0)
        self.enc2 = DoubleConv(c1, c2, dropout=0.0)
        self.enc3 = DoubleConv(c2, c3, dropout=dropout)
        self.bottleneck = DoubleConv(c3, c4, dropout=dropout)
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3, dropout=dropout)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2, dropout=0.0)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1, dropout=0.0)
        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        b = self.bottleneck(self.pool(s3))
        x = self.dec3(torch.cat([self.up3(b), s3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), s2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), s1], dim=1))
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error computed strictly over valid target pixels (mask == 1).

    Replaces non-finite targets outside mask safely via torch.where before squaring
    so NaNs never propagate into gradients.
    """
    valid = mask > 0.5
    safe_target = torch.where(valid, target, pred.detach())
    diff_sq = (pred - safe_target) ** 2
    denom = valid.sum().clamp_min(1).to(pred.dtype)
    return (diff_sq * valid.to(pred.dtype)).sum() / denom


def compute_reflectivity_weights(
    target_dbz: torch.Tensor,
    valid: torch.Tensor,
    loss_params: dict | None = None,
) -> torch.Tensor:
    """Compute per-pixel loss weights emphasizing moderate/convective reflectivity cores."""
    params = loss_params or {}
    bump_20 = float(params.get("bump_20_dbz", 0.5))
    bump_35 = float(params.get("bump_35_dbz", 2.0))
    bump_45 = float(params.get("bump_45_dbz", 3.0))
    safe_dbz = torch.where(valid & torch.isfinite(target_dbz), target_dbz, torch.zeros_like(target_dbz))
    w = torch.ones_like(safe_dbz)
    if bump_20 != 0.0:
        w = w + bump_20 * (safe_dbz >= 20.0).to(w.dtype)
    if bump_35 != 0.0:
        w = w + bump_35 * (safe_dbz >= 35.0).to(w.dtype)
    if bump_45 != 0.0:
        w = w + bump_45 * (safe_dbz >= 45.0).to(w.dtype)
    return w * valid.to(w.dtype)


def masked_weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    target_dbz: torch.Tensor | None = None,
    loss_name: str = "masked_mse_normalized_target_valid",
    loss_params: dict | None = None,
) -> torch.Tensor:
    """Configurable masked loss supporting standard MSE, reflectivity-weighted MSE, and MSE+L1."""
    if loss_name in ("masked_mse_normalized_target_valid", "masked_mse"):
        return masked_mse_loss(pred, target, mask)

    valid = mask > 0.5
    safe_target = torch.where(valid, target, pred.detach())
    params = loss_params or {}

    if loss_name in ("weighted_mse", "weighted_mse_l1") and target_dbz is not None:
        w = compute_reflectivity_weights(target_dbz, valid, params)
    else:
        w = valid.to(pred.dtype)

    w_sum = w.sum().clamp_min(1.0)
    err = pred - safe_target
    mse_part = ((err ** 2) * w).sum() / w_sum

    if loss_name in ("weighted_mse_l1", "masked_mse_l1"):
        l1_weight = float(params.get("l1_weight", 0.25))
        l1_part = (torch.abs(err) * w).sum() / w_sum
        return mse_part + l1_weight * l1_part
    if loss_name == "weighted_mse":
        return mse_part
    raise ValueError(f"Unsupported training loss: {loss_name}")
