from __future__ import annotations

import torch
import torch.nn as nn


class OutputAdapter(nn.Module):
    """Restore official flat GraphWaveNet output to [B,N,H,V]."""

    def __init__(self, horizon: int = 24, pollutant_count: int = 4, layout: str = "horizon_major"):
        super().__init__()
        if layout != "horizon_major":
            raise ValueError("Only horizon_major layout is implemented for Phase 2.")
        self.horizon = horizon
        self.pollutant_count = pollutant_count
        self.layout = layout

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.ndim != 3:
            raise RuntimeError(f"Expected official output [B,N,H*V], got {tuple(raw.shape)}")
        expected = self.horizon * self.pollutant_count
        if raw.shape[-1] != expected:
            raise RuntimeError(f"Expected last dim {expected}, got {raw.shape[-1]}")
        return raw.reshape(raw.shape[0], raw.shape[1], self.horizon, self.pollutant_count)

    def inverse(self, restored: torch.Tensor) -> torch.Tensor:
        if restored.ndim != 4:
            raise RuntimeError(f"Expected restored output [B,N,H,V], got {tuple(restored.shape)}")
        return restored.reshape(restored.shape[0], restored.shape[1], self.horizon * self.pollutant_count)

    def mapping_table(self) -> list[dict]:
        return [
            {"flat_index": h * self.pollutant_count + p, "horizon": h, "pollutant_index": p}
            for h in range(self.horizon)
            for p in range(self.pollutant_count)
        ]

