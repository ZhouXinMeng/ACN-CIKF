"""Temporal branch: positional encoding + multi-head self-attention over the history window."""

import torch
import torch.nn as nn


class ScaledDotProductAttention(nn.Module):
    def forward(self, q, k, v):
        scores = torch.matmul(q, k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
        return torch.matmul(torch.softmax(scores, dim=-1), v)


class TMultiHeadAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        self.embed_size = int(embed_size)
        self.heads = int(heads)
        self.head_dim = self.embed_size // self.heads
        if self.head_dim * self.heads != self.embed_size:
            raise ValueError("embed_size must be divisible by heads")

        self.W_V = nn.Linear(self.embed_size, self.embed_size, bias=False)
        self.W_K = nn.Linear(self.embed_size, self.embed_size, bias=False)
        self.W_Q = nn.Linear(self.embed_size, self.embed_size, bias=False)
        self.fc_out = nn.Linear(self.embed_size, self.embed_size)
        self.attention = ScaledDotProductAttention()

    def forward(self, input_q, input_k, input_v):
        batch_size, num_nodes, timesteps, _ = input_q.shape

        q = self.W_Q(input_q).view(
            batch_size, num_nodes, timesteps, self.heads, self.head_dim
        ).permute(0, 3, 1, 2, 4)
        k = self.W_K(input_k).view(
            batch_size, num_nodes, timesteps, self.heads, self.head_dim
        ).permute(0, 3, 1, 2, 4)
        v = self.W_V(input_v).view(
            batch_size, num_nodes, timesteps, self.heads, self.head_dim
        ).permute(0, 3, 1, 2, 4)

        context = self.attention(q, k, v)
        context = context.permute(0, 2, 3, 1, 4).contiguous()
        context = context.view(batch_size, num_nodes, timesteps, self.embed_size)
        return self.fc_out(context)


class TTransformer(nn.Module):
    """One encoder block applied at every station independently."""

    def __init__(self, embed_size, heads, time_num, dropout, forward_expansion):
        super().__init__()
        self.temporal_embedding = nn.Embedding(time_num, embed_size)
        self.attention = TMultiHeadAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, num_nodes, timesteps, channels = x.shape
        temporal = self.temporal_embedding(
            torch.arange(timesteps, device=x.device)
        ).expand(batch_size, num_nodes, timesteps, channels)

        query = x + temporal
        attention = self.attention(query, query, query)
        hidden = self.dropout(self.norm1(attention + query))
        feed_forward = self.feed_forward(hidden)
        return self.dropout(self.norm2(feed_forward + hidden))


class DomainInvariant_Temporal_Module(nn.Module):
    """Thin wrapper kept so parameter names stay ``temporal_processor.transformer.*``."""

    def __init__(self, embed_size, heads, time_num, dropout, forward_expansion=4):
        super().__init__()
        self.transformer = TTransformer(
            embed_size, heads, time_num, dropout, forward_expansion
        )

    def forward(self, x):
        return self.transformer(x)


class Temporal_Feature_Extraction_Module(nn.Module):
    def __init__(self, embed_size, heads, time_num, dropout, forward_expansion=4):
        super().__init__()
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_size)
        self.dropout1 = nn.Dropout(dropout)
        self.temporal_processor = DomainInvariant_Temporal_Module(
            embed_size, heads, time_num, dropout, forward_expansion
        )

    def forward(self, x):
        processed = self.temporal_processor(x)
        return self.dropout2(self.norm1(self.dropout1(processed)))
