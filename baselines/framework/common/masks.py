from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.to(dtype=pred.dtype, device=pred.device)
    denom = valid.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * valid).sum() / denom


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.to(dtype=pred.dtype, device=pred.device)
    denom = valid.sum().clamp_min(1.0)
    return (torch.abs(pred - target) * valid).sum() / denom

