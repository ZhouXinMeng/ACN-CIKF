import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    """Multi-head cross-attention used by the autoregressive decoder."""

    def __init__(self, n_head, embed_size, d_k, dropout):
        super().__init__()
        self.n_head = int(n_head)
        self.d_k = int(d_k)

        self.w_qs = nn.Linear(embed_size, self.n_head * self.d_k)
        self.w_ks = nn.Linear(embed_size, self.n_head * self.d_k)
        self.w_vs = nn.Linear(embed_size, self.n_head * self.d_k)
        self.fc = nn.Linear(self.n_head * self.d_k, embed_size)
        self.layer_norm = nn.LayerNorm(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v):
        batch_size, num_nodes, query_len, _ = q.shape
        key_len = k.shape[2]
        residual = q

        q = self.w_qs(q).view(batch_size, num_nodes, query_len, self.n_head, self.d_k)
        k = self.w_ks(k).view(batch_size, num_nodes, key_len, self.n_head, self.d_k)
        v = self.w_vs(v).view(batch_size, num_nodes, key_len, self.n_head, self.d_k)

        q = q.permute(0, 3, 1, 2, 4)
        k = k.permute(0, 3, 1, 2, 4)
        v = v.permute(0, 3, 1, 2, 4)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(scores, v)

        output = output.permute(0, 2, 3, 1, 4).contiguous()
        output = output.view(batch_size, num_nodes, query_len, self.n_head * self.d_k)
        output = self.fc(output)
        output = self.dropout(F.relu(output))
        return self.layer_norm(output + residual)
