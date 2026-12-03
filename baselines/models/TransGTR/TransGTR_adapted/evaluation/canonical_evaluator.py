from __future__ import annotations

from typing import Any

import numpy as np
import torch

from phase5_canonical_artifacts import compute_pollutant_metrics

from ..trainers.multisource_pretrainer import batch_to_device


@torch.no_grad()
def evaluate_one_validation_batch(
    model: torch.nn.Module,
    loader: object,
    scaler,
    *,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    batch = batch_to_device(next(iter(loader)), device)
    torch.manual_seed(seed)
    out = model.predict(batch)
    pred = out["prediction"]
    target = batch["y"]
    mask = batch["y_target_mask"]
    pred_real = scaler.inverse_pollutants_tensor(pred, variable_dim=-1).detach().cpu().numpy()
    target_real = scaler.inverse_pollutants_tensor(target, variable_dim=-1).detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy()
    metrics = compute_pollutant_metrics(pred_real, target_real, mask_np)
    return {
        "prediction": pred.detach().cpu(),
        "prediction_real": pred_real,
        "target_real": target_real,
        "target_mask": mask_np,
        "metrics": metrics,
        "shape": {
            "prediction": list(pred.shape),
            "target": list(target.shape),
            "mask": list(mask.shape),
        },
        "finite": bool(np.isfinite(pred_real).all() and np.isfinite(target_real).all()),
    }

