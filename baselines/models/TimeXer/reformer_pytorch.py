from torch import nn


class LSHSelfAttention(nn.Module):
    """Import shim for official TimeXer modules that reference Reformer layers."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        return x
