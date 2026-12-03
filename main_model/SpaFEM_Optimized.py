"""Spatial branch: normalized city-specific graph propagation + local convolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Spatial_Feature_Extraction_Module(nn.Module):
    """Adjacency-based spatial feature extractor.

    The adjacency matrix is row-normalized after adding self-loops, then used to
    aggregate neighbouring stations; a residual projection preserves each
    station's own signal.
    """

    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.gcn_linear = nn.Linear(in_channels, out_channels, bias=False)
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        self.local_conv = nn.Conv2d(
            out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0)
        )
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _normalize_adj(adj_mx, batch_size):
        adj = adj_mx.unsqueeze(0).expand(batch_size, -1, -1) if adj_mx.dim() == 2 else adj_mx
        eye = torch.eye(adj.shape[-1], device=adj.device, dtype=adj.dtype).unsqueeze(0)
        adj = adj + eye
        return adj / adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(self, x, adj_mx, mask=None):
        batch_size, num_nodes, timesteps, in_channels = x.shape
        support = self._normalize_adj(adj_mx, batch_size)

        x_bt = x.permute(0, 2, 1, 3).reshape(
            batch_size * timesteps, num_nodes, in_channels
        )
        support_bt = support.unsqueeze(1).expand(
            batch_size, timesteps, num_nodes, num_nodes
        ).reshape(batch_size * timesteps, num_nodes, num_nodes)

        spatial = torch.bmm(support_bt, self.gcn_linear(x_bt))
        spatial = spatial.reshape(batch_size, timesteps, num_nodes, -1)
        spatial = spatial.permute(0, 3, 2, 1)

        residual = self.residual_conv(x.permute(0, 3, 1, 2))
        output = F.relu(spatial + residual)
        output = output.permute(0, 2, 3, 1)
        output = self.dropout(self.norm(output))
        output = output.permute(0, 3, 1, 2)
        output = self.dropout(F.relu(self.local_conv(output)))

        if mask is not None:
            output = output * mask.view(batch_size, 1, num_nodes, 1)
        return output.permute(0, 2, 3, 1)
