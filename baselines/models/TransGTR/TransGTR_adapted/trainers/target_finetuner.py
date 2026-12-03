from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .multisource_pretrainer import batch_to_device, parameter_change_l2, state_snapshot


def load_source_smoke_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return {
        "loaded_key_count": len(checkpoint["model_state_dict"]),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "checkpoint_type": checkpoint.get("checkpoint_type"),
    }


def run_minimal_target_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    target_train_loader: object,
    *,
    device: torch.device,
    gradient_clip: float,
) -> dict[str, Any]:
    model.train()
    batch = batch_to_device(next(iter(target_train_loader)), device)
    before = state_snapshot(model)
    optimizer.zero_grad(set_to_none=True)
    out = model.target_finetune_step(batch)
    loss = out["total_loss"]
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite TransGTR target smoke loss: {loss}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    optimizer.step()
    return {
        "batch_size": int(batch["x"].shape[0]),
        "node_count": int(batch["x"].shape[1]),
        "loss": float(loss.detach().cpu()),
        "prediction_loss": float(out["prediction_loss"].detach().cpu()),
        "degree_loss": float(out["degree_loss"].detach().cpu()),
        "parameter_change_l2": parameter_change_l2(before, model),
    }


def module_parameter_change_report(before: dict[str, torch.Tensor], model: torch.nn.Module) -> list[dict[str, Any]]:
    params = dict(model.named_parameters())
    rows = []
    for name, old in before.items():
        if name not in params:
            continue
        diff = params[name].detach().cpu() - old
        rows.append({"parameter": name, "change_l2": float(torch.linalg.vector_norm(diff))})
    return rows

