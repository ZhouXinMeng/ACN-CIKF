from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .transfer_runtime import freeze_momentum_update


def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


PROJECT_ROOT = _repo_root()
OFFICIAL_ROOT = Path(__file__).resolve().parents[1] / "_official" / "FEPCross"
if not hasattr(os, "POSIX_FADV_DONTNEED"):
    os.POSIX_FADV_DONTNEED = 0
if "torchmetrics.functional" not in sys.modules:
    torchmetrics_mod = types.ModuleType("torchmetrics")
    functional_mod = types.ModuleType("torchmetrics.functional")

    def _pairwise_cosine_similarity(x, y=None, zero_diagonal=False):
        y = x if y is None else y
        out = F.normalize(x, dim=-1) @ F.normalize(y, dim=-1).transpose(-1, -2)
        if zero_diagonal and out.shape[-1] == out.shape[-2]:
            eye = torch.eye(out.shape[-1], device=out.device, dtype=out.dtype)
            out = out * (1 - eye)
        return out

    functional_mod.pairwise_cosine_similarity = _pairwise_cosine_similarity
    torchmetrics_mod.functional = functional_mod
    sys.modules["torchmetrics"] = torchmetrics_mod
    sys.modules["torchmetrics.functional"] = functional_mod
for rel in ["model", "model/FEPCross_models", "model/STmodels", "model/combined_models", "."]:
    path = OFFICIAL_ROOT / rel
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _load_official_module(module_name: str, path: Path, temporary_fepcross_module=None):
    package_module = sys.modules.get("FEPCross")
    if temporary_fepcross_module is not None:
        sys.modules["FEPCross"] = temporary_fepcross_module
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if temporary_fepcross_module is not None:
        if package_module is not None:
            sys.modules["FEPCross"] = package_module
        else:
            sys.modules.pop("FEPCross", None)
    return module


_official_fepcross_module = _load_official_module(
    "fepcross_official_core_module",
    OFFICIAL_ROOT / "model" / "FEPCross_models" / "FEPCross.py",
)
OfficialFEPCross = _official_fepcross_module.FEPCross
_official_combined_module = _load_official_module(
    "fepcross_official_combined_module",
    OFFICIAL_ROOT / "model" / "combined_models" / "combined_model.py",
    temporary_fepcross_module=_official_fepcross_module,
)
OfficialCombined = _official_combined_module.FEPCross_combined


def source_sha256(obj) -> str:
    src = inspect.getsourcefile(obj)
    return hashlib.sha256(Path(src).read_bytes()).hexdigest() if src else ""


class NodeWiseConv1dCompat(nn.Module):
    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.official_conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.official_conv.weight.ndim == 4:
            if x.ndim == 3:
                x = x.unsqueeze(2)
                out = F.conv2d(
                    x,
                    self.official_conv.weight,
                    self.official_conv.bias,
                    stride=self.official_conv.stride,
                    padding=self.official_conv.padding,
                    dilation=self.official_conv.dilation,
                    groups=self.official_conv.groups,
                )
                return out.squeeze(2)
            if x.ndim != 4:
                raise RuntimeError(f"Expected 3D or 4D Conv input, got {tuple(x.shape)}")
            return F.conv2d(
                x,
                self.official_conv.weight,
                self.official_conv.bias,
                stride=self.official_conv.stride,
                padding=self.official_conv.padding,
                dilation=self.official_conv.dilation,
                groups=self.official_conv.groups,
            )
        if x.ndim == 3:
            return self.official_conv(x)
        if x.ndim != 4:
            raise RuntimeError(f"Expected 3D or 4D Conv1d input, got {tuple(x.shape)}")
        b, c, n, t = x.shape
        flat = x.permute(0, 2, 1, 3).reshape(b * n, c, t)
        out = self.official_conv(flat)
        return out.reshape(b, n, out.shape[1], out.shape[2]).permute(0, 2, 1, 3).contiguous()


def wrap_gwn_conv1d(module: nn.Module) -> int:
    count = 0
    for attr in ("gate_convs", "residual_convs", "skip_convs"):
        layers = getattr(module, attr, None)
        if layers is None:
            continue
        for i, layer in enumerate(layers):
            if isinstance(layer, nn.Conv1d):
                layers[i] = NodeWiseConv1dCompat(layer)
                count += 1
    return count


@contextmanager
def suppress_official_np_save():
    mod = sys.modules.get("FEPCross_layers") or sys.modules.get("FEPCross_models.FEPCross_layers")
    if mod is None or not hasattr(mod, "np"):
        yield
        return
    old = mod.np.save
    mod.np.save = lambda *args, **kwargs: None
    try:
        yield
    finally:
        mod.np.save = old


def contrastive_loss_safe(x1: torch.Tensor, x2: torch.Tensor, adjacency: torch.Tensor | None = None, tau: float = 0.1) -> torch.Tensor:
    n = x1.shape[1]
    device = x1.device
    dtype = x1.dtype
    negative = torch.ones(n, n, device=device, dtype=dtype) - torch.eye(n, device=device, dtype=dtype)
    positive = torch.eye(n, device=device, dtype=dtype)

    def cosine(a, b):
        return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(-1, -2)

    if x1.dim() == 3:
        vals = []
        for i in range(x1.shape[0]):
            dist = torch.exp(cosine(x1[i], x2[i]) / tau)
            pos = (positive * dist).sum(dim=1).clamp_min(1e-8)
            neg = (negative * dist).sum(dim=1).clamp_min(1e-8)
            vals.append(-torch.log(pos / neg).sum())
        return torch.stack(vals).mean()
    dist = torch.exp(cosine(x1, x2) / tau)
    return -torch.log(((positive * dist).sum(dim=1).clamp_min(1e-8)) / ((negative * dist).sum(dim=1).clamp_min(1e-8))).sum()


class FEPCrossUnivariate(nn.Module):
    def __init__(self, horizon: int = 24, patch_size: int = 1, mask_ratio: float = 0.75, contrastive: bool = True, device: str | torch.device = "cpu"):
        super().__init__()
        self.horizon = int(horizon)
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.contrastive = bool(contrastive)
        self.device_obj = torch.device(device)
        cfg = {
            "patch_size": self.patch_size,
            "in_channel": 1,
            "out_channel": 128,
            "dropout": 0.1,
            "mask_size": self.horizon // self.patch_size,
            "mask_ratio": self.mask_ratio,
            "L": 2,
            "Gconv": False,
            "Contrastive": self.contrastive,
        }
        self.official_model = OfficialFEPCross(cfg, device=self.device_obj, mode="Pretrain")
        self.official_combined: nn.Module | None = None
        self.register_buffer("momentum_graph", torch.empty(0), persistent=True)
        self.momentum_ratio = 0.9
        self.gwn_conv1d_wrapped_count = 0
        self.monitor: dict[str, Any] = {"pretrain_calls": 0, "combined_calls": 0, "backend_calls": 0}
        self.official_source_hashes = {
            "FEPCross": source_sha256(OfficialFEPCross),
            "FEPCross_combined": source_sha256(OfficialCombined),
        }

    def ensure_combined(self, num_nodes: int, device: torch.device) -> None:
        if self.official_combined is not None and self.official_combined.N == num_nodes:
            return
        self.official_model.mode = "Finetune"
        combined = OfficialCombined([self.official_model], device, model_args=None, args=SimpleNamespace(momentum_ratio=self.momentum_ratio), encoders_trainable=True, generate_A=True, baseline=False, N=num_nodes)
        combined.STmodel.fc = nn.Linear(384, self.horizon).to(device)
        self.gwn_conv1d_wrapped_count += wrap_gwn_conv1d(combined.STmodel.STmodel)
        self.official_combined = combined.to(device)

    def _position_channel(self, b: int, n: int, length: int, device, dtype) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=dtype) * 12.0
        return pos.view(1, 1, length).expand(b, n, length)

    def _series_views(self, x: torch.Tensor, augment_frequency: bool = False):
        scalar = x.squeeze(-1)
        fft = torch.fft.fft(scalar, dim=2)
        amp = torch.abs(fft)
        phase = torch.angle(fft)
        if augment_frequency:
            amp = amp[:, torch.randperm(x.shape[1], device=x.device), :]
        pos = self._position_channel(x.shape[0], x.shape[1], x.shape[2], x.device, x.dtype)
        return (torch.stack([scalar, pos], dim=2).contiguous(), torch.stack([amp, pos], dim=2).contiguous(), torch.stack([phase, pos], dim=2).contiguous())

    def pretrain_forward(self, x: torch.Tensor, adjacency: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        self.monitor["pretrain_calls"] += 1
        self.official_model.mode = "Pretrain"
        time_x, amp_x, phase_x = self._series_views(x, augment_frequency=False)
        amp_aug = self._series_views(x, augment_frequency=True)[1]
        with suppress_official_np_save():
            raw = self.official_model([time_x, amp_x, phase_x], adjacency)
            raw_aug = self.official_model([time_x, amp_aug, phase_x], adjacency)
        o_t, l_t, o_a, l_a, o_p, l_p = raw[:6]
        embedding = raw[-1] if len(raw) == 8 else o_t.mean(dim=1).transpose(1, 2)
        embedding_aug = raw_aug[-1] if len(raw_aug) == 8 else raw_aug[0].mean(dim=1).transpose(1, 2)
        return {"time_reconstruction": o_t, "time_target": l_t, "amplitude_reconstruction": o_a, "amplitude_target": l_a, "phase_reconstruction": o_p, "phase_target": l_p, "embedding": embedding, "aug_embedding": embedding_aug}

    def backend_embedding(self, x: torch.Tensor, adjacency: torch.Tensor | None = None) -> torch.Tensor:
        self.monitor["backend_calls"] += 1
        old = self.official_model.mode
        self.official_model.mode = "Forecast"
        try:
            with suppress_official_np_save():
                return self.official_model(list(self._series_views(x, augment_frequency=False)), adjacency)
        finally:
            self.official_model.mode = old

    def forward_target(self, batch: dict, adjacency: torch.Tensor, update_momentum: bool = True, return_diagnostics: bool = False) -> dict[str, Any]:
        x = batch["x"]
        if x.shape[-1] != 1:
            raise RuntimeError(f"FEPCross-Univariate expected [B,N,24,1], got {tuple(x.shape)}")
        self.ensure_combined(x.shape[1], x.device)
        self.monitor["combined_calls"] += 1
        adj = adjacency.to(device=x.device, dtype=x.dtype)
        official_adj = adj.unsqueeze(0).contiguous()
        time_x, amp_x, phase_x = self._series_views(x, augment_frequency=False)
        scalar = x.squeeze(-1)
        raw_x = scalar[:, :, -12:].unsqueeze(-1)
        means = scalar.new_zeros(1)
        stds = scalar.new_ones(1)
        if not update_momentum and self.momentum_graph.numel():
            graph = self.momentum_graph.to(device=x.device, dtype=x.dtype)
            self.official_combined.momentum_A = graph.unsqueeze(0).expand(x.shape[0], -1, -1).contiguous()
        with suppress_official_np_save(), freeze_momentum_update(self.official_combined, enabled=not update_momentum):
            pred = self.official_combined(amp_x, time_x, phase_x, scalar.unsqueeze(1), raw_x, [official_adj, official_adj.transpose(1, 2)], means=means, stds=stds, train=update_momentum)
        if update_momentum and getattr(self.official_combined, "momentum_A", None) is not None:
            self.momentum_graph = self.official_combined.momentum_A.detach().mean(dim=0).clone()
        out = {"prediction": pred.reshape(x.shape[0], x.shape[1], self.horizon, 1), "momentum_graph": self.momentum_graph}
        if return_diagnostics:
            out["backend_embedding"] = self.backend_embedding(x, adjacency)
        return out

    def forward(self, batch: dict, adjacency: torch.Tensor, train_mode: bool = True, **kwargs):
        return self.forward_target(batch, adjacency, update_momentum=bool(train_mode), **kwargs)


def pretrain_losses(model: FEPCrossUnivariate, x: torch.Tensor, adj: torch.Tensor) -> dict[str, torch.Tensor]:
    out = model.pretrain_forward(x, adj)
    lt = torch.mean((out["time_reconstruction"] - out["time_target"]) ** 2)
    la = torch.mean((out["amplitude_reconstruction"] - out["amplitude_target"]) ** 2)
    lp = torch.mean((out["phase_reconstruction"] - out["phase_target"]) ** 2)
    lc = contrastive_loss_safe(out["embedding"], out["aug_embedding"], adj)
    return {"time": lt, "amplitude": la, "phase": lp, "contrastive": lc, "total": lt + 0.1 * la + 0.1 * lp + 0.01 * lc}
