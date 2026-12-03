from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1dTupleKernelCompat(nn.Module):
    """Run an official Conv1d with tuple kernel as the Conv2d it effectively defines."""

    def __init__(self, official_conv: nn.Conv1d):
        super().__init__()
        self.official_conv = official_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            y = F.conv2d(
                x.unsqueeze(2),
                self.official_conv.weight,
                self.official_conv.bias,
                stride=self.official_conv.stride,
                padding=self.official_conv.padding,
                dilation=self.official_conv.dilation,
                groups=self.official_conv.groups,
            )
            return y.squeeze(2)
        if x.ndim != 4:
            raise RuntimeError(f"Expected 3D or 4D tensor, got shape={tuple(x.shape)}")
        return F.conv2d(
            x,
            self.official_conv.weight,
            self.official_conv.bias,
            stride=self.official_conv.stride,
            padding=self.official_conv.padding,
            dilation=self.official_conv.dilation,
            groups=self.official_conv.groups,
        )


def patch_official_gwn_conv1d(module: nn.Module) -> int:
    wrapped = 0
    for name in ("gate_convs", "residual_convs", "skip_convs"):
        layers = getattr(module, name, None)
        if layers is None:
            continue
        for idx, layer in enumerate(layers):
            if isinstance(layer, nn.Conv1d):
                layers[idx] = Conv1dTupleKernelCompat(layer)
                wrapped += 1
    return wrapped

