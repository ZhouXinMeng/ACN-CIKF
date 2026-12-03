from __future__ import annotations

from typing import Iterable

import torch

from .metrics import mae_r2


@torch.no_grad()
def collect_validation_predictions(model, loader: Iterable, adjacency: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    predictions = []
    targets = []
    masks = []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model.forward_target(batch, adjacency, update_momentum=False)
        predictions.append(out["prediction"].detach().cpu())
        targets.append(batch["y"].detach().cpu())
        masks.append(batch["y_target_mask"].detach().cpu())
    pred = torch.cat(predictions, dim=0)
    target = torch.cat(targets, dim=0)
    mask = torch.cat(masks, dim=0)
    metrics = mae_r2(pred, target, mask)
    return {"prediction_norm": pred, "target_norm": target, "mask": mask, "metrics": metrics}
