import sys
import types
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


OFFICIAL = Path(__file__).resolve().parent / "official_src"
if str(OFFICIAL) not in sys.path:
    sys.path.insert(0, str(OFFICIAL))


if "torch_scatter" not in sys.modules:
    mod = types.ModuleType("torch_scatter")

    def scatter_add(src, index, dim=0, dim_size=None):
        if dim < 0:
            dim += src.dim()
        if dim != 1:
            out_shape = list(src.shape)
            out_shape[dim] = int(dim_size or (index.max().item() + 1))
            out = src.new_zeros(out_shape)
            return out.index_add(dim, index.to(src.device), src)
        out = src.new_zeros((src.shape[0], int(dim_size or (index.max().item() + 1)), *src.shape[2:]))
        for b in range(src.shape[0]):
            out[b].index_add_(0, index.to(src.device), src[b])
        return out

    mod.scatter_add = scatter_add
    sys.modules["torch_scatter"] = mod

from model.cells import GRUCell  # noqa: E402
from model.PM25_GNN import GraphGNN  # noqa: E402


class PM25GNNFairAdapter(nn.Module):
    """Pollutant-wise PM2.5-GNN adapter for the canonical 13-feature protocol."""

    def __init__(self, num_nodes, lag, pre_len, pollutant_index, device):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.hist_len = int(lag)
        self.pred_len = int(pre_len)
        self.pollutant_index = int(pollutant_index)
        self.device_ref = device
        self.feature_dim = 12
        self.in_dim = 1 + self.feature_dim
        self.hid_dim = 64
        self.gnn_out = 13
        # GraphGNN owns the official edge/node MLPs. Edge tensors are refreshed per city batch.
        dummy_edge_index = torch.zeros((2, 1), dtype=torch.long).numpy()
        dummy_edge_attr = torch.ones((1, 2), dtype=torch.float32).numpy()
        self.graph_gnn = GraphGNN(device, dummy_edge_index, dummy_edge_attr, self.in_dim, self.gnn_out, [0.0, 0.0], [1.0, 1.0])
        self.gru_cell = GRUCell(self.in_dim + self.gnn_out, self.hid_dim)
        self.fc_out = nn.Linear(self.hid_dim, 1)

    @staticmethod
    def _scatter_add(src, index, dim_size):
        out = src.new_zeros((src.shape[0], dim_size, src.shape[-1]))
        for b in range(src.shape[0]):
            out[b].index_add_(0, index, src[b])
        return out

    def _graph_message(self, x, edge_index, edge_attr):
        device = x.device
        valid = edge_attr[:, 0].abs() > 0
        if valid.sum() == 0:
            return x.new_zeros((x.shape[0], x.shape[1], self.gnn_out))
        edge_index = edge_index[:, valid].long().to(device)
        edge_attr = edge_attr[valid, :2].float().to(device)
        edge_src, edge_target = edge_index
        node_src = x[:, edge_src]
        node_target = x[:, edge_target]
        src_wind = node_src[:, :, -2:]
        src_wind_speed = src_wind[:, :, 0]
        src_wind_direc = src_wind[:, :, 1]
        city_dist = edge_attr[:, 0].clamp_min(1e-4).view(1, -1)
        city_direc = edge_attr[:, 1].view(1, -1)
        theta = torch.abs(city_direc - src_wind_direc)
        edge_weight = F.relu(3.0 * src_wind_speed * torch.cos(theta) / city_dist)
        edge_std = edge_attr.std(dim=0).clamp_min(1e-5)
        edge_attr_norm = ((edge_attr - edge_attr.mean(dim=0)) / edge_std).view(1, edge_attr.shape[0], 2).repeat(x.shape[0], 1, 1)
        out = torch.cat([node_src, node_target, edge_attr_norm, edge_weight.unsqueeze(-1)], dim=-1)
        out = self.graph_gnn.edge_mlp(out)
        out_add = self._scatter_add(out, edge_target, x.shape[1])
        out_sub = self._scatter_add(-out, edge_src, x.shape[1])
        return self.graph_gnn.node_mlp(out_add + out_sub)

    def _features(self, x, future_x, hist_time):
        hist = x.permute(0, 3, 1, 2)
        fut = future_x.permute(0, 3, 1, 2)
        merged = torch.cat([hist, fut], dim=1)
        base = merged[..., [5, 4, 6, 9, 10, 11, 12, 8]]
        time = torch.cat([hist_time, hist_time[:, -self.pred_len:]], dim=1)
        hour = time[..., 4:5].unsqueeze(2).expand(-1, -1, x.shape[1], -1)
        dow = (time[..., 5:6] / 6.0).unsqueeze(2).expand(-1, -1, x.shape[1], -1)
        wind_speed = merged[..., 8:9]
        wind_dir = merged[..., 7:8]
        return torch.cat([base, hour, dow, wind_speed, wind_dir], dim=-1)

    def forward(self, x, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_time, pollutant_index=None):
        p_idx = self.pollutant_index if pollutant_index is None else int(pollutant_index)
        pm_hist = x[:, :, p_idx:p_idx + 1, :].permute(0, 3, 1, 2)
        feature = self._features(x, future_x, hist_time)
        batch_size, node_num = x.shape[0], x.shape[1]
        hn = x.new_zeros(batch_size * node_num, self.hid_dim)
        xn = pm_hist[:, -1]
        preds = []
        e_index = edge_index[0] if edge_index.dim() == 3 else edge_index
        e_attr = edge_attr[0] if edge_attr.dim() == 3 else edge_attr
        for i in range(self.pred_len):
            step_x = torch.cat((xn, feature[:, self.hist_len + i]), dim=-1)
            gnn = self._graph_message(step_x, e_index, e_attr)
            gru_in = torch.cat([gnn, step_x], dim=-1)
            hn = self.gru_cell(gru_in, hn)
            xn = self.fc_out(hn.view(batch_size, node_num, self.hid_dim))
            preds.append(xn)
        pred = torch.stack(preds, dim=-1).squeeze(2)
        return pred.unsqueeze(2) * mask[:, :, None, None]
