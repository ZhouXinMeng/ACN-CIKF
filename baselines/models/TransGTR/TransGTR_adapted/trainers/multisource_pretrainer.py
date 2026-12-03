from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..data.multisource_round_robin import CityBalancedRoundRobin


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def state_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def parameter_change_l2(before: dict[str, torch.Tensor], model: torch.nn.Module) -> float:
    total = 0.0
    params = dict(model.named_parameters())
    for name, old in before.items():
        if name in params:
            diff = params[name].detach().cpu() - old
            total += float((diff * diff).sum())
    return total ** 0.5


def run_minimal_multisource_round(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    source_loaders: dict[str, object],
    target_train_loader: object,
    *,
    device: torch.device,
    gradient_clip: float,
) -> list[dict[str, Any]]:
    model.train()
    target_iter = iter(target_train_loader)
    rows = []
    for item in CityBalancedRoundRobin(source_loaders, rounds=1):
        try:
            target_batch = next(target_iter)
        except StopIteration:
            target_iter = iter(target_train_loader)
            target_batch = next(target_iter)
        source_batch = batch_to_device(item.batch, device)
        target_batch = batch_to_device(target_batch, device)
        before = state_snapshot(model)
        optimizer.zero_grad(set_to_none=True)
        out = model.source_training_step(source_batch, target_batch)
        loss = out["total_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite TransGTR source smoke loss for city={item.city}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        change = parameter_change_l2(before, model)
        rows.append(
            {
                "round": item.round_index,
                "city": item.city,
                "batch_index": item.batch_index,
                "batch_size": int(source_batch["x"].shape[0]),
                "node_count": int(source_batch["x"].shape[1]),
                "loss": float(loss.detach().cpu()),
                "prediction_loss": float(out["prediction_loss"].detach().cpu()),
                "degree_loss": float(out["degree_loss"].detach().cpu()),
                "coral_loss": float(out["coral_loss"].detach().cpu()),
                "distillation_loss": float(out["distillation_loss"].detach().cpu()),
                "masked_reconstruction_loss": float(out["masked_reconstruction_loss"].detach().cpu()),
                "feature_reconstruction_loss": float(out["feature_reconstruction_loss"].detach().cpu()),
                "prediction_loss_has_gradient": bool(out["prediction_loss"].requires_grad),
                "degree_loss_has_gradient": bool(out["degree_loss"].requires_grad),
                "coral_loss_has_gradient": bool(out["coral_loss"].requires_grad),
                "distillation_loss_has_gradient": bool(out["distillation_loss"].requires_grad),
                "masked_reconstruction_loss_has_gradient": bool(out["masked_reconstruction_loss"].requires_grad),
                "feature_reconstruction_loss_has_gradient": bool(out["feature_reconstruction_loss"].requires_grad),
                "optimizer_step": True,
                "parameter_change_l2": change,
            }
        )
    return rows


def save_source_smoke_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict,
    canonical_hashes: dict,
    official_hashes: dict,
    adapted_hash: str,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "canonical_hashes": canonical_hashes,
            "official_hashes": official_hashes,
            "adapted_hash": adapted_hash,
            "checkpoint_type": "SOURCE_SMOKE",
        },
        path,
    )
