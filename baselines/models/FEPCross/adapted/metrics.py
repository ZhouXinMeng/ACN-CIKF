from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=pred.dtype)
    return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)


def mae_r2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    mask = mask.to(dtype=pred.dtype)
    valid = mask > 0
    if not torch.any(valid):
        return {"MAE": float("nan"), "R2": float("nan")}
    p = pred[valid]
    y = target[valid]
    mae = torch.mean(torch.abs(p - y))
    ss_res = torch.sum((p - y) ** 2)
    ss_tot = torch.sum((y - torch.mean(y)) ** 2).clamp_min(1e-12)
    r2 = 1.0 - ss_res / ss_tot
    rmse = torch.sqrt(torch.mean((p - y) ** 2))
    return {"MAE": float(mae.detach().cpu()), "RMSE": float(rmse.detach().cpu()), "R2": float(r2.detach().cpu())}


def parameter_digest(model) -> str:
    import hashlib
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def parameter_l2_delta(before: dict[str, torch.Tensor], model) -> float:
    total = 0.0
    for name, param in model.named_parameters():
        if name in before:
            total += float(torch.sum((param.detach().cpu() - before[name]) ** 2))
    return total ** 0.5


def snapshot_params(model) -> dict[str, torch.Tensor]:
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}
