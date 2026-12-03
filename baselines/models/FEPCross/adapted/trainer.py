from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .metrics import masked_mse, parameter_l2_delta, snapshot_params
from .model_runtime import FEPCrossUnivariate, pretrain_losses


@dataclass(frozen=True)
class StepResult:
    loss: float
    parameter_change_l2: float
    details: dict[str, Any]


def source_pretrain_step(model: FEPCrossUnivariate, optimizer: torch.optim.Optimizer, batch: dict, adjacency: torch.Tensor) -> StepResult:
    before = snapshot_params(model)
    optimizer.zero_grad(set_to_none=True)
    losses = pretrain_losses(model, batch["x"], adjacency)
    losses["total"].backward()
    optimizer.step()
    return StepResult(
        loss=float(losses["total"].detach().cpu()),
        parameter_change_l2=parameter_l2_delta(before, model),
        details={name: float(value.detach().cpu()) for name, value in losses.items()},
    )


def target_adaptation_step(model: FEPCrossUnivariate, optimizer: torch.optim.Optimizer, batch: dict, adjacency: torch.Tensor) -> StepResult:
    before = snapshot_params(model)
    optimizer.zero_grad(set_to_none=True)
    out = model.forward_target(batch, adjacency, update_momentum=True, return_diagnostics=True)
    loss = masked_mse(out["prediction"], batch["y"], batch["y_target_mask"])
    loss.backward()
    optimizer.step()
    return StepResult(
        loss=float(loss.detach().cpu()),
        parameter_change_l2=parameter_l2_delta(before, model),
        details={
            "prediction_shape": list(out["prediction"].shape),
            "backend_embedding_shape": list(out["backend_embedding"].shape),
        },
    )
