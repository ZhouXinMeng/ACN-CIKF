"""Fair CrossTReS adapter backed by the official CrossTReS modules.

The official repository keeps ``STNet_nobn`` in ``src/model.py`` but defines the
transfer modules inside ``src/run_crosstres.py``.  Importing that script directly
would run argparse and data loading, so this adapter extracts only the official
class definitions needed for transfer scoring.
"""

import ast
import hashlib
import importlib.util
import sys
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


OFFICIAL = Path(__file__).resolve().parent / "official_src" / "CrossTReS-main"
OFFICIAL_SRC = OFFICIAL / "src"
OFFICIAL_MODEL = OFFICIAL_SRC / "model.py"
OFFICIAL_RUN = OFFICIAL_SRC / "run_crosstres.py"
DGL_AVAILABLE = False
GAT_BACKEND = "dgl"


class _DenseGraph:
    def __init__(self, adj):
        self.adj = adj.float()
        self._num_nodes = int(adj.shape[0])

    def to(self, device):
        self.adj = self.adj.to(device)
        return self

    def edges(self):
        return torch.nonzero(self.adj > 0, as_tuple=True)


class _DenseGATConv(nn.Module):
    """DGL-free GATConv compatibility path for environments without dgl."""

    def __init__(self, in_dim, out_dim, num_heads, residual=True, allow_zero_in_degree=True):
        super().__init__()
        self.out_dim = int(out_dim)
        self.num_heads = int(num_heads)
        self.fc = nn.Linear(in_dim, self.out_dim * self.num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.empty(self.num_heads, self.out_dim))
        self.attn_r = nn.Parameter(torch.empty(self.num_heads, self.out_dim))
        self.res_fc = nn.Linear(in_dim, self.out_dim * self.num_heads, bias=False) if residual else None
        nn.init.xavier_normal_(self.fc.weight)
        nn.init.xavier_normal_(self.attn_l)
        nn.init.xavier_normal_(self.attn_r)
        if self.res_fc is not None:
            nn.init.xavier_normal_(self.res_fc.weight)

    def forward(self, graph, feat):
        h = self.fc(feat).view(feat.shape[0], self.num_heads, self.out_dim)
        adj = graph.adj.to(feat.device).bool()
        e_l = (h * self.attn_l.view(1, self.num_heads, self.out_dim)).sum(-1)
        e_r = (h * self.attn_r.view(1, self.num_heads, self.out_dim)).sum(-1)
        score = F.leaky_relu(e_l[:, None, :] + e_r[None, :, :], negative_slope=0.2)
        score = score.masked_fill(~adj[:, :, None], -1e9)
        attn = torch.softmax(score, dim=0)
        out = torch.einsum("ijh,ihd->jhd", attn, h)
        if self.res_fc is not None:
            out = out + self.res_fc(feat).view(feat.shape[0], self.num_heads, self.out_dim)
        return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_official_stnet_nobn():
    wanted_funcs = {"functional_lstm"}
    wanted_classes = {"ResUnit_nobn", "STNet_nobn"}
    tree = ast.parse(OFFICIAL_MODEL.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted_funcs)
        or (isinstance(node, ast.ClassDef) and node.name in wanted_classes)
    ]
    module_ast = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module_ast)
    ns = {
        "OrderedDict": OrderedDict,
        "torch": torch,
        "nn": nn,
        "F": F,
    }
    exec(compile(module_ast, str(OFFICIAL_MODEL), "exec"), ns)
    missing = sorted((wanted_funcs | wanted_classes) - set(ns))
    if missing:
        raise RuntimeError(f"Failed to extract official STNet_nobn dependencies: {missing}")
    return ns["STNet_nobn"]


def _load_official_transfer_classes():
    global DGL_AVAILABLE, GAT_BACKEND
    try:
        import dgl  # noqa: F401
        from dgl.nn import GATConv
        DGL_AVAILABLE = True
        GAT_BACKEND = "dgl"
    except Exception as exc:  # pragma: no cover - exercised by runtime env.
        GATConv = _DenseGATConv
        DGL_AVAILABLE = False
        GAT_BACKEND = f"dense_torch_compat_no_dgl:{exc.__class__.__name__}"

    wanted = {"MVGAT", "FusionModule", "Scoring", "MMD_loss", "EdgeTypeDiscriminator"}
    tree = ast.parse(OFFICIAL_RUN.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in wanted]
    module_ast = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module_ast)
    ns = {
        "np": np,
        "torch": torch,
        "nn": nn,
        "F": F,
        "GATConv": GATConv,
    }
    exec(compile(module_ast, str(OFFICIAL_RUN), "exec"), ns)
    missing = sorted(wanted - set(ns))
    if missing:
        raise RuntimeError(f"Failed to extract official CrossTReS classes: {missing}")
    return {name: ns[name] for name in wanted}


STNetNoBNOfficial = _load_official_stnet_nobn()
OFFICIAL_TRANSFER = _load_official_transfer_classes()


def _topk_adjacency(score: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    n = score.shape[0]
    valid = mask.bool()
    adj = torch.eye(n, dtype=torch.float32, device=score.device)
    score = score.clone()
    score[~valid, :] = -float("inf")
    score[:, ~valid] = -float("inf")
    score.fill_diagonal_(-float("inf"))
    k_eff = max(1, min(int(k), int(valid.sum().item()) - 1))
    if k_eff <= 0:
        return adj
    idx = torch.topk(score, k=k_eff, dim=1).indices
    row = torch.arange(n, device=score.device).unsqueeze(1).expand_as(idx)
    good = valid[row] & valid[idx]
    adj[row[good], idx[good]] = 1.0
    return adj


def _corr_adjacency(features: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    centered = features - features.mean(dim=1, keepdim=True)
    denom = centered.norm(dim=1, keepdim=True).clamp_min(1e-6)
    corr = centered @ centered.t() / (denom @ denom.t()).clamp_min(1e-6)
    return _topk_adjacency(corr, mask, k)


def _profile_adjacency(features: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    norm = F.normalize(features, p=2, dim=1, eps=1e-6)
    return _topk_adjacency(norm @ norm.t(), mask, k)


def _dense_to_dgl(adj: torch.Tensor):
    adj = (adj > 0).detach().cpu()
    if not DGL_AVAILABLE:
        return _DenseGraph(adj.float())
    import dgl

    src, dst = torch.nonzero(adj, as_tuple=True)
    graph = dgl.graph((src, dst), num_nodes=adj.shape[0])
    return graph


class CrossTReSFairAdapter(nn.Module):
    """Official CrossTReS transfer scoring inside the canonical AQ protocol.

    The prediction backbone is the official ``STNet_nobn``.  During source-city
    pretraining, ``station_weights`` computes CrossTReS source-region weights
    using the official MVGAT, FusionModule, Scoring, MMD and edge discriminator
    classes extracted from the official training script.  Target finetuning and
    test evaluation remain unchanged for fair comparison.
    """

    supports_crosstres_transfer = True

    def __init__(self, num_nodes, lag, pre_len, pollutant_index, device):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.lag = int(lag)
        self.pre_len = int(pre_len)
        self.pollutant_index = int(pollutant_index)
        self.feature_dim = 13
        self.topk = 8
        self.transfer_loss_weight = 0.02
        self.mmd_weight = 2.0
        self.edge_weight = 2.0
        self.register_buffer("spatial_mask", torch.ones(1, self.num_nodes, dtype=torch.bool))

        self.core = STNetNoBNOfficial(
            num_channels=self.feature_dim,
            num_convs=4,
            spatial_mask=self.spatial_mask,
            sigmoid_out=False,
        )
        emb_dim = 64
        self.mvgat = OFFICIAL_TRANSFER["MVGAT"](
            num_graphs=5,
            num_gat_layer=2,
            in_dim=self.feature_dim + 1,
            hidden_dim=64,
            emb_dim=emb_dim,
            num_heads=2,
            residual=True,
        )
        self.fusion = OFFICIAL_TRANSFER["FusionModule"](5, emb_dim, 0.8)
        self.mmd = OFFICIAL_TRANSFER["MMD_loss"]()
        self.edge_disc = OFFICIAL_TRANSFER["EdgeTypeDiscriminator"](5, emb_dim)
        self.scoring = None
        self._target_graphs = None
        self._target_node_feat = None
        self._target_mask = None
        self._target_edge_cache = None
        self._source_weight_ma = None

    @property
    def official_source_hashes(self):
        return {
            "model.py": _sha256(OFFICIAL_MODEL),
            "run_crosstres.py": _sha256(OFFICIAL_RUN),
            "dgl_available": DGL_AVAILABLE,
            "gat_backend": GAT_BACKEND,
        }

    @property
    def protocol_flags(self):
        return {
            "target_transfer_node_features": "target_train_split_only",
            "future_meteorology_used": True,
            "future_pollutant_truth_used": False,
            "non_target_future_pollutants": "last_observed_persistence",
        }

    def configure_transfer_graphs(self, source_bundles, target_bundle, device, args=None):
        if args is not None:
            self.topk = int(getattr(args, "crosstres_topk", self.topk))
            self.transfer_loss_weight = float(getattr(args, "crosstres_transfer_loss_weight", self.transfer_loss_weight))
            self.mmd_weight = float(getattr(args, "crosstres_mmd_weight", self.mmd_weight))
            self.edge_weight = float(getattr(args, "crosstres_edge_weight", self.edge_weight))
        target_feat, target_mask = self._bundle_node_features(target_bundle, device)
        self._target_node_feat = target_feat
        self._target_mask = target_mask
        self._target_graphs = self._make_graph_views(target_bundle["train"].graph_data["adj_mx"].to(device), target_feat, target_mask)
        self._target_edge_cache = self._edge_labels(self._target_graphs, device)
        self.scoring = OFFICIAL_TRANSFER["Scoring"](
            64,
            torch.ones(1, self.num_nodes, dtype=torch.bool, device=device),
            target_mask.view(1, -1),
        ).to(device)

    def _bundle_node_features(self, bundle, device):
        data_source = bundle["train"].data if "train" in bundle else bundle["data"]
        data = torch.as_tensor(data_source, dtype=torch.float32, device=device)
        mask = torch.as_tensor(bundle["mask"], dtype=torch.float32, device=device)
        feat = data.mean(dim=0)
        if feat.shape[0] < self.num_nodes:
            pad = feat.new_zeros((self.num_nodes - feat.shape[0], feat.shape[1]))
            feat = torch.cat([feat, pad], dim=0)
            mask = torch.cat([mask, mask.new_zeros(self.num_nodes - mask.shape[0])], dim=0)
        elif feat.shape[0] > self.num_nodes:
            feat = feat[:self.num_nodes]
            mask = mask[:self.num_nodes]
        return torch.cat([feat, mask[:, None]], dim=1), mask.bool()

    def _batch_node_features(self, x, mask):
        feat = x.mean(dim=(0, 3))
        if feat.shape[0] != self.num_nodes:
            raise RuntimeError(f"Unexpected node count {feat.shape[0]} for CrossTReS adapter")
        return torch.cat([feat, mask[0].float().unsqueeze(1)], dim=1)

    def _make_graph_views(self, adj_mx, node_feat, mask):
        adj = (adj_mx.float() > 0).float()
        adj = adj[: self.num_nodes, : self.num_nodes]
        adj = torch.maximum(adj, torch.eye(self.num_nodes, device=adj.device))
        pollution = node_feat[:, :4]
        weather = node_feat[:, 4:13]
        p_hist = node_feat[:, self.pollutant_index : self.pollutant_index + 1]
        views = [
            adj,
            torch.matrix_power(adj, 2).clamp(max=1.0),
            _profile_adjacency(pollution, mask, self.topk),
            _profile_adjacency(weather, mask, self.topk),
            _corr_adjacency(torch.cat([p_hist, pollution, weather], dim=1), mask, self.topk),
        ]
        return [self._dgl_cached(view).to(adj.device) for view in views]

    @staticmethod
    @lru_cache(maxsize=128)
    def _dgl_cached_from_bytes(blob, n):
        arr = torch.tensor(np.frombuffer(blob, dtype=np.uint8).copy()).reshape(n, n)
        return _dense_to_dgl(arr)

    def _dgl_cached(self, adj):
        compact = (adj.detach().cpu() > 0).to(torch.uint8).contiguous()
        return self._dgl_cached_from_bytes(compact.numpy().tobytes(), compact.shape[0])

    def _edge_labels(self, graphs, device):
        edge_label = {}
        for i, graph in enumerate(graphs):
            src, dst = graph.edges()
            for s, d in zip(src.tolist(), dst.tolist()):
                edge_label.setdefault((int(s), int(d)), torch.zeros(len(graphs)))[i] = 1.0
        if not edge_label:
            return None
        edges = torch.tensor(list(edge_label.keys()), dtype=torch.long, device=device)
        labels = torch.stack(list(edge_label.values())).to(device)
        return edges, labels

    def _forward_embedding(self, graphs, node_feat):
        views = self.mvgat(graphs, node_feat)
        fused, view_outputs = self.fusion(views)
        return fused, view_outputs

    def station_weights(self, x, mask, adj_mx, stage="source_pretrain"):
        if stage != "source_pretrain" or self.scoring is None or self._target_graphs is None:
            return None
        source_mask = mask[0].bool()
        node_feat = self._batch_node_features(x, mask)
        source_graphs = self._make_graph_views(adj_mx[0], node_feat, source_mask)
        source_emb, _ = self._forward_embedding(source_graphs, node_feat)
        target_emb, _ = self._forward_embedding(self._target_graphs, self._target_node_feat)
        weights_valid = self.scoring(source_emb, target_emb)
        weights = weights_valid.clamp_min(0.0).view(1, -1).expand(mask.shape[0], -1)
        if self._source_weight_ma is None or self._source_weight_ma.shape != weights.shape:
            self._source_weight_ma = torch.ones_like(weights, requires_grad=False)
        with torch.no_grad():
            self._source_weight_ma.mul_(0.6).add_(weights.detach(), alpha=0.4)
        return self._source_weight_ma + (weights - weights.detach())

    def transfer_regularization(self, x, mask, adj_mx, stage="source_pretrain"):
        if stage != "source_pretrain" or self._target_graphs is None:
            return x.new_tensor(0.0)
        source_mask = mask[0].bool()
        node_feat = self._batch_node_features(x, mask)
        source_graphs = self._make_graph_views(adj_mx[0], node_feat, source_mask)
        source_emb, _ = self._forward_embedding(source_graphs, node_feat)
        target_emb, _ = self._forward_embedding(self._target_graphs, self._target_node_feat)
        src_valid = source_emb[source_mask]
        tgt_valid = target_emb[self._target_mask]
        n = min(src_valid.shape[0], tgt_valid.shape[0], 64)
        if n <= 1:
            mmd_loss = x.new_tensor(0.0)
        else:
            mmd_loss = self.mmd(src_valid[:n], tgt_valid[:n])
        edge_loss = self._edge_regularization(source_emb, source_graphs, source_mask)
        return self.transfer_loss_weight * (self.mmd_weight * mmd_loss + self.edge_weight * edge_loss)

    def _edge_regularization(self, emb, graphs, mask):
        cache = self._edge_labels(graphs, emb.device)
        if cache is None:
            return emb.new_tensor(0.0)
        edges, labels = cache
        if edges.shape[0] > 256:
            edges = edges[:256]
            labels = labels[:256]
        pred = self.edge_disc(emb[edges[:, 0]], emb[edges[:, 1]])
        prob = torch.sigmoid(pred).clamp(1e-6, 1 - 1e-6)
        return -((labels * torch.log(prob)) + ((1 - labels) * torch.log(1 - prob))).sum(1).mean()

    def _to_grid(self, hist):
        return hist.permute(0, 1, 3, 2).reshape(hist.shape[0], self.lag * self.feature_dim, 1, self.num_nodes)

    def forward(self, x, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_time, pollutant_index=None):
        p_idx = self.pollutant_index if pollutant_index is None else int(pollutant_index)
        hist = x.permute(0, 3, 1, 2).contiguous()
        future = future_x.permute(0, 3, 1, 2).contiguous()
        preds = []
        rolling = hist
        for step in range(self.pre_len):
            one = self.core(self._to_grid(rolling), spatial_mask=self.spatial_mask).squeeze(1).unsqueeze(1)
            preds.append(one)
            next_frame = rolling[:, -1].clone()
            next_frame[..., 4:] = future[:, step, :, 4:]
            next_frame[..., p_idx : p_idx + 1] = one.permute(0, 2, 1)
            rolling = torch.cat([rolling[:, 1:], next_frame.unsqueeze(1)], dim=1)
        pred = torch.cat(preds, dim=1).permute(0, 2, 1).unsqueeze(2)
        return pred * mask[:, :, None, None]
