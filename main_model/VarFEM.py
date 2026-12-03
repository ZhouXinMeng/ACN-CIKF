"""Variable branch: multi-head attention across pollutants at each station."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Variable_Feature_Extraction_Module(nn.Module):
    """Treats each pollutant series (length ``lag``) as one token."""

    def __init__(self, n_head, lag, d_k, dropout=0.1):
        super().__init__()
        self.n_head = int(n_head)
        self.d_k = int(d_k)

        self.w_qs = nn.Linear(lag, self.n_head * self.d_k)
        self.w_ks = nn.Linear(lag, self.n_head * self.d_k)
        self.w_vs = nn.Linear(lag, self.n_head * self.d_k)
        self.fc = nn.Linear(self.n_head * self.d_k, lag)
        self.layer_norm = nn.LayerNorm(lag)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, num_nodes, timesteps, var_dim = x.shape
        x_reshaped = x.view(batch_size * num_nodes, timesteps, var_dim).transpose(1, 2)
        residual = x_reshaped

        q = self.w_qs(x_reshaped).view(
            batch_size * num_nodes, var_dim, self.n_head, self.d_k
        ).permute(0, 2, 1, 3)
        k = self.w_ks(x_reshaped).view(
            batch_size * num_nodes, var_dim, self.n_head, self.d_k
        ).permute(0, 2, 1, 3)
        v = self.w_vs(x_reshaped).view(
            batch_size * num_nodes, var_dim, self.n_head, self.d_k
        ).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = F.softmax(attn / 5.0, dim=-1)
        output = torch.matmul(self.dropout1(scores), v)
        output = output.transpose(1, 2).contiguous().view(
            batch_size * num_nodes, var_dim, self.n_head * self.d_k
        )
        output = self.fc(output)
        output = self.dropout2(F.relu(output))
        output = self.layer_norm(output + residual)
        return output.transpose(1, 2).view(batch_size, num_nodes, timesteps, var_dim)
