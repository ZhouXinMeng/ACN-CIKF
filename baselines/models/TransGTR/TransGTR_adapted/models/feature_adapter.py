from __future__ import annotations

import torch
import torch.nn as nn


class FeatureAdapter(nn.Module):
    """Trainable 13-feature to official single-channel interface projection."""

    def __init__(self, input_dim: int = 13, output_dim: int = 1):
        super().__init__()
        self.adapter_input_projection = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise RuntimeError(f"Expected [B,N,T,C], got {tuple(x.shape)}")
        return self.adapter_input_projection(x)

    def gradient_by_input_feature(self) -> list[float]:
        grad = self.adapter_input_projection.weight.grad
        if grad is None:
            return []
        return grad.detach().abs().sum(dim=0).cpu().tolist()

