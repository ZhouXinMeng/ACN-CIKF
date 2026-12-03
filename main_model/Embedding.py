import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, : x.size(2)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.tokenConv = nn.Conv2d(c_in, d_model, kernel_size=(1, 1))

    def forward(self, x):
        return self.tokenConv(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)


class DataEmbedding(nn.Module):
    """Value + positional embedding.

    The original model also instantiated hour/weekday embeddings, but the main
    model always called this layer with x_mark=None. They therefore never
    participated in prediction or training. The temporary embeddings below are
    immediately discarded only to preserve the legacy random-number consumption,
    so retained layers receive the same seeded initialization as before.
    """

    def __init__(self, c_in, d_model):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)

        # Preserve legacy initialization order without retaining dead parameters.
        _ = nn.Embedding(24, d_model)
        _ = nn.Embedding(7, d_model)

    def forward(self, x):
        x = self.value_embedding(x) + self.position_embedding(x)
        return F.relu(x)
