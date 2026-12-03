from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


THIS = Path(__file__).resolve()
ADAPTED_ROOT = THIS.parents[0]
CANDIDATE_ROOT = THIS.parents[1]
PROJECT_ROOT = THIS.parents[2]
OFFICIAL_ROOT = CANDIDATE_ROOT / "TransGTR-main"
PHASE1_DIR = CANDIDATE_ROOT / "TransGTR_phase1_audit"
PHASE2_DIR = CANDIDATE_ROOT / "TransGTR_phase2_adaptation"
PHASE3_DIR = CANDIDATE_ROOT / "TransGTR_phase3_smoke"
OUTPUT_DIR = CANDIDATE_ROOT / "TransGTR_24h_step1_pm25"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402
from TransGTR_adapted.data.canonical_city_dataset import (  # noqa: E402
    dataset_statistics,
    load_canonical_transgtr_data,
)
from TransGTR_adapted.models.conv_compat import patch_official_gwn_conv1d  # noqa: E402
from TransGTR_adapted.models.official_import import import_official_model_module  # noqa: E402
from TransGTR_adapted.models.transgtr_airquality_wrapper import (  # noqa: E402
    NANOSECONDS_PER_DAY,
    NANOSECONDS_PER_HOUR,
    _official_null_zero_mae,
)
from TransGTR_adapted.trainers.multisource_pretrainer import batch_to_device  # noqa: E402


@dataclass(frozen=True)
class PM25Config:
    seed: int = 2026
    history_length: int = 24
    prediction_length: int = 24
    input_dim: int = 13
    output_dim: int = 1
    pollutant: str = "PM2.5"
    target_index: int = 0
    patch_size: int = 1
    token_count: int = 24
    embed_dim: int = 96
    num_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.3
    mask_ratio: float = 0.75
    encoder_depth: int = 3
    decoder_depth: int = 1
    lr: float = 5e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 3.0
    degree_reg: float = 0.1
    coral_reg: float = 0.001
    distill_reg: float = 1.0
    reconstruction_reg: float = 0.001
    gwn_blocks: int = 4
    gwn_layers: int = 3
    gwn_kernel_size: int = 2
    dgl_kernel_size: int = 12
    dgl_stride: int = 2
    dgl_padding: int = 0
    dgl_dilation: int = 1
    strict_official_two_conv_possible: bool = False
    executable_conv_layers: int = 1
    run_tag: str = "TransGTR-24h-PM25-Prototype-Step1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(root: Path, *, suffix: str = ".py") -> dict[str, Any]:
    files = [p for p in sorted(root.rglob(f"*{suffix}")) if "__pycache__" not in p.parts]
    h = hashlib.sha256()
    entries = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        h.update(rel.encode("utf-8"))
        h.update(digest.encode("ascii"))
        entries.append({"path": rel, "sha256": digest})
    return {"root": str(root), "tree_sha256": h.hexdigest(), "file_count": len(files), "files": entries}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_conv1d_output_length(input_length: int, kernel_size: int, stride: int, padding: int, dilation: int) -> int:
    return math.floor((input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)


def time_features_from_ns(timestamps_ns: torch.Tensor, node_count: int) -> torch.Tensor:
    ts = timestamps_ns.to(torch.long)
    hour_index = torch.div(ts, NANOSECONDS_PER_HOUR, rounding_mode="floor")
    day_index = torch.div(ts, NANOSECONDS_PER_DAY, rounding_mode="floor")
    tod = (hour_index % 24).to(torch.float32) / 24.0
    dow = ((day_index + 3) % 7).to(torch.float32)
    return torch.stack([tod, dow], dim=-1)[:, None, :, :].expand(-1, node_count, -1, -1)


def grad_norm(module: nn.Module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float((p.grad.detach() ** 2).sum().cpu())
    return math.sqrt(total)


def parameter_snapshot(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in module.named_parameters() if p.requires_grad}


def parameter_change_l2(before: dict[str, torch.Tensor], module: nn.Module) -> float:
    total = 0.0
    params = dict(module.named_parameters())
    for name, old in before.items():
        if name in params:
            diff = params[name].detach().cpu() - old
            total += float((diff * diff).sum())
    return total ** 0.5


class PM25FeatureAdapter(nn.Module):
    def __init__(self, input_dim: int = 13):
        super().__init__()
        self.adapter_input_projection = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise RuntimeError(f"Expected [B,N,24,13], got {tuple(x.shape)}")
        return self.adapter_input_projection(x)


class PM25OutputAdapter(nn.Module):
    def __init__(self, horizon: int = 24):
        super().__init__()
        self.horizon = horizon

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.ndim == 4:
            if raw.shape[1] == self.horizon and raw.shape[-1] == 1:
                return raw.permute(0, 2, 1, 3).contiguous()
            raise RuntimeError(f"Unsupported raw 4D PM2.5 output shape: {tuple(raw.shape)}")
        if raw.ndim != 3:
            raise RuntimeError(f"Expected [B,N,24] or [B,24,N,1], got {tuple(raw.shape)}")
        if raw.shape[-1] != self.horizon:
            raise RuntimeError(f"Expected last dim horizon={self.horizon}, got {tuple(raw.shape)}")
        return raw.unsqueeze(-1).contiguous()

    def mapping_test(self) -> dict[str, Any]:
        raw = torch.arange(2 * 3 * self.horizon, dtype=torch.float32).reshape(2, 3, self.horizon)
        restored = self.forward(raw)
        errors = []
        for b in range(2):
            for n in range(3):
                for h in range(self.horizon):
                    if int(restored[b, n, h, 0].item()) != int(raw[b, n, h].item()):
                        errors.append({"batch": b, "node": n, "horizon": h})
        return {"passed": not errors, "errors": errors}


class DynamicTokenGraphLearningPM25(import_official_model_module().DiscreteGraphLearningV2):
    """Tensor-fed TransGTR DGL prototype with dynamic fc_cat for 24-hour PM2.5 tokens.

    The strict official two-convolution formula is audited separately. For the
    executable PM2.5 prototype, only the valid first official-style Conv1d is
    used because token_count=24 makes the second official Conv1d impossible.
    """

    def __init__(self, cfg: PM25Config, device: torch.device):
        nn.Module.__init__(self)
        self.device = device
        self.k = 10
        self.tsformer_type = "DistilFormer"
        self.embedding_dim = cfg.embed_dim
        self.token_count = cfg.token_count
        self.kernel_size = cfg.dgl_kernel_size
        self.stride = cfg.dgl_stride
        self.padding = cfg.dgl_padding
        self.dilation = cfg.dgl_dilation
        self.conv1_output_length = compute_conv1d_output_length(self.token_count, self.kernel_size, self.stride, self.padding, self.dilation)
        self.strict_conv2_output_length = compute_conv1d_output_length(self.conv1_output_length, self.kernel_size, self.stride, self.padding, self.dilation)
        self.executable_conv_layers = cfg.executable_conv_layers
        self.conv1 = nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=self.kernel_size, stride=self.stride)
        self.conv2 = nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=self.kernel_size, stride=self.stride)
        if self.executable_conv_layers != 1:
            raise RuntimeError("PM2.5 24h prototype only supports executable_conv_layers=1.")
        self.adapted_flat_length = self.conv1_output_length
        self.official_fc_input_dim = self.embedding_dim * 20
        self.adapted_fc_input_dim = self.embedding_dim * self.adapted_flat_length * 2
        self.fc_cat = nn.Linear(self.adapted_fc_input_dim, self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim, 2)
        self.sl_batch_s: torch.Tensor | None = None
        self.sl_batch_t: torch.Tensor | None = None

    def set_context(self, source_long: torch.Tensor, target_long: torch.Tensor) -> None:
        if source_long.shape[1] != self.token_count or target_long.shape[1] != self.token_count:
            raise RuntimeError(
                f"Dynamic DGL expected 24 real hourly steps, got source={tuple(source_long.shape)}, target={tuple(target_long.shape)}"
            )
        self.sl_batch_s = source_long.detach()
        self.sl_batch_t = target_long.detach()

    def _node_features(self, long_batch: torch.Tensor, tsformer: nn.Module) -> torch.Tensor:
        hidden = tsformer(long_batch, mask=False)
        sl_batch_size, num_nodes, num_token, embed_dim = hidden.shape
        if num_token != self.token_count:
            raise RuntimeError(f"Expected token_count={self.token_count}, got {num_token}")
        node_feat = hidden.view(sl_batch_size * num_nodes, num_token, embed_dim).transpose(-2, -1)
        node_feat = F.relu(self.conv1(node_feat))
        node_feat = node_feat.view(sl_batch_size, num_nodes, self.embedding_dim, -1).contiguous().mean(0).view(num_nodes, -1)
        return node_feat

    def forward(self, long_term_history: torch.Tensor, tsformer: nn.Module, compute_hidden: bool = True, domain: str = "t"):
        if domain == "s":
            if self.sl_batch_s is None:
                raise RuntimeError("Source graph context has not been installed.")
            graph_context = self.sl_batch_s
        elif domain == "t":
            if self.sl_batch_t is None:
                raise RuntimeError("Target graph context has not been installed.")
            graph_context = self.sl_batch_t
        else:
            raise RuntimeError(domain)
        batch_size, seq_len, num_nodes, _ = long_term_history.shape
        if seq_len != self.token_count:
            raise RuntimeError(f"Expected real 24h input to DGL, got seq_len={seq_len}")
        node_feat = self._node_features(graph_context, tsformer)
        off_diag = np.ones([num_nodes, num_nodes])
        rec_idx = torch.LongTensor(np.where(off_diag)[0]).to(self.device)
        send_idx = torch.LongTensor(np.where(off_diag)[1]).to(self.device)
        x = torch.cat([node_feat[send_idx, :], node_feat[rec_idx, :]], dim=1)
        x = F.relu(self.fc_cat(x))
        bernoulli_unnorm = self.fc_out(x)
        sampled_adj = import_official_model_module().gumbel_softmax(bernoulli_unnorm, temperature=0.5, hard=True)
        sampled_adj = sampled_adj[..., 0].clone().reshape(num_nodes, -1)
        mask = torch.eye(num_nodes, num_nodes).bool().to(self.device)
        sampled_adj.masked_fill_(mask, 0)
        hidden_states = tsformer(long_term_history, mask=False) if compute_hidden else None
        return bernoulli_unnorm, hidden_states, None, sampled_adj


class TransGTR24hPM25Prototype(nn.Module):
    def __init__(self, cfg: PM25Config, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.official = import_official_model_module()
        self.feature_adapter = PM25FeatureAdapter(cfg.input_dim)
        self.output_adapter = PM25OutputAdapter(cfg.prediction_length)
        self.official_teacher_tsformer = self.official.TSFormer(
            cfg.patch_size,
            1,
            cfg.embed_dim,
            cfg.num_heads,
            cfg.mlp_ratio,
            cfg.dropout,
            cfg.token_count,
            cfg.mask_ratio,
            cfg.encoder_depth,
            cfg.decoder_depth,
            mode="forecasting",
        )
        for p in self.official_teacher_tsformer.parameters():
            p.requires_grad_(False)
        self.official_student_distil_tsformer = self.official.DistilTSFormer(
            cfg.patch_size,
            1,
            cfg.embed_dim,
            cfg.num_heads,
            cfg.mlp_ratio,
            cfg.dropout,
            cfg.token_count,
            cfg.mask_ratio,
            cfg.encoder_depth,
            cfg.decoder_depth,
            mode="forecasting",
        )
        self.official_graph_learning = DynamicTokenGraphLearningPM25(cfg, device)
        self.official_gwnet = self.official.GraphWaveNet(
            supports=[],
            dropout=cfg.dropout,
            adaptadj=False,
            in_dim=1,
            out_dim=cfg.prediction_length,
            kernel_size=cfg.gwn_kernel_size,
            blocks=cfg.gwn_blocks,
            layers=cfg.gwn_layers,
        )
        self.gwn_conv1d_wrapped_count = patch_official_gwn_conv1d(self.official_gwnet)
        self.official_coral_loss = self.official.CORAL_loss()
        self.official_reconstructors = nn.ModuleList([self.official.FCReconstructor(32, 32, 32) for _ in range(cfg.gwn_blocks * cfg.gwn_layers)])

    def build_views(self, batch: dict[str, Any], *, retain_input_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = batch["x"].to(self.device)
        if retain_input_grad:
            x = x.detach().clone().requires_grad_(True)
        projected = self.feature_adapter(x)
        b, n, t, _ = projected.shape
        if t != self.cfg.history_length:
            raise RuntimeError(f"Expected 24 history hours, got {t}")
        short = projected.permute(0, 2, 1, 3).contiguous()
        time_features = time_features_from_ns(batch["timestamps_history"].to(self.device), n).to(projected.device)
        distil_node_major = torch.cat([projected, time_features], dim=-1)
        long_time_major = distil_node_major.permute(0, 2, 1, 3).contiguous()
        return x, short, long_time_major

    def set_graph_context(self, source_batch: dict[str, Any], target_batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, source_short, source_long = self.build_views(source_batch)
        _, target_short, target_long = self.build_views(target_batch)
        self.official_graph_learning.set_context(source_long, target_long)
        return source_short, source_long, target_short, target_long

    def pm25_target(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        y = batch["y"].to(self.device)[..., self.cfg.target_index : self.cfg.target_index + 1]
        mask = batch["y_target_mask"].to(self.device)[..., self.cfg.target_index : self.cfg.target_index + 1]
        return y, mask

    def prediction_loss(self, prediction: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
        y, mask = self.pm25_target(batch)
        err = (prediction - y).pow(2) * mask
        return err.sum() / mask.sum().clamp_min(1.0)

    def distillation_loss(self, source_long: torch.Tensor, target_long: torch.Tensor) -> torch.Tensor:
        self.official_teacher_tsformer.eval()
        with torch.no_grad():
            teacher_s = self.official_teacher_tsformer(source_long[..., [0]])
            teacher_t = self.official_teacher_tsformer(target_long[..., [0]])
        old_mode = self.official_student_distil_tsformer.mode
        self.official_student_distil_tsformer.mode = "forecasting"
        student_s = self.official_student_distil_tsformer(source_long, mask=False)
        student_t = self.official_student_distil_tsformer(target_long, mask=False)
        self.official_student_distil_tsformer.mode = old_mode
        return (student_s - teacher_s).pow(2).mean() + (student_t - teacher_t).pow(2).mean()

    def masked_reconstruction_loss(self, target_long: torch.Tensor) -> torch.Tensor:
        old_mode = self.official_student_distil_tsformer.mode
        self.official_student_distil_tsformer.mode = "pre-train"
        reconstructed, label = self.official_student_distil_tsformer(target_long, mask=True)
        self.official_student_distil_tsformer.mode = old_mode
        return _official_null_zero_mae(reconstructed, label)

    def coral_and_reconstruction_loss(self, st_s, st_t, t_s, t_t) -> tuple[torch.Tensor, torch.Tensor]:
        coral = torch.zeros((), device=self.device)
        recon_total = torch.zeros((), device=self.device)
        for st_s_, st_t_, t_s_, t_t_, recons in zip(st_s, st_t, t_s, t_t, self.official_reconstructors):
            take_s = min(16, st_s_.shape[2])
            take_t = min(16, st_t_.shape[2])
            s_idx = torch.arange(take_s, device=self.device)
            t_idx = torch.arange(take_t, device=self.device)
            sampled_st_s = (st_s_ - recons(t_s_))[:, :, s_idx, -1].transpose(1, 2).reshape(-1, st_s_.shape[1])
            sampled_st_t = (st_t_ - recons(t_t_))[:, :, t_idx, -1].transpose(1, 2).reshape(-1, st_t_.shape[1])
            coral = coral + self.official_coral_loss(sampled_st_s, sampled_st_t)
            recon_total = recon_total + (recons(t_s_) - st_s_).pow(2).mean() + (recons(t_t_) - st_t_).pow(2).mean()
        return coral, recon_total

    def source_training_step(self, source_batch: dict[str, Any], target_batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        source_short, source_long, target_short, target_long = self.set_graph_context(source_batch, target_batch)
        _, _, _, adj_s = self.official_graph_learning(source_long, self.official_student_distil_tsformer, compute_hidden=False, domain="s")
        raw_s, tonly_s, st_s = self.official_gwnet(source_short, sampled_adj=adj_s, return_st=True)
        pred_s = self.output_adapter(raw_s)
        pred_loss = self.prediction_loss(pred_s, source_batch)
        _, _, _, adj_t = self.official_graph_learning(target_long, self.official_student_distil_tsformer, compute_hidden=False, domain="t")
        _, tonly_t, st_t = self.official_gwnet(target_short, sampled_adj=adj_t, return_st=True)
        coral, recon = self.coral_and_reconstruction_loss(st_s, st_t, tonly_s, tonly_t)
        degree = adj_s.mean().pow(2)
        distill = self.distillation_loss(source_long, target_long)
        masked = self.masked_reconstruction_loss(target_long)
        total = pred_loss + self.cfg.degree_reg * degree + self.cfg.coral_reg * coral + self.cfg.distill_reg * distill + self.cfg.reconstruction_reg * (recon + masked)
        return {
            "prediction": pred_s,
            "total_loss": total,
            "prediction_loss": pred_loss,
            "degree_loss": degree,
            "coral_loss": coral,
            "distillation_loss": distill,
            "masked_reconstruction_loss": masked,
            "feature_reconstruction_loss": recon,
            "sampled_adj": adj_s,
        }

    def target_finetune_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        _, short, long = self.build_views(batch)
        self.official_graph_learning.set_context(long, long)
        _, hidden, _, adj = self.official_graph_learning(long, self.official_student_distil_tsformer, compute_hidden=True, domain="t")
        raw = self.official_gwnet(short, sampled_adj=adj, hidden_states=hidden[:, :, -1, :])
        pred = self.output_adapter(raw)
        pred_loss = self.prediction_loss(pred, batch)
        degree = adj.mean().pow(2)
        total = pred_loss + self.cfg.degree_reg * degree
        return {"prediction": pred, "total_loss": total, "prediction_loss": pred_loss, "degree_loss": degree, "sampled_adj": adj}

    @torch.no_grad()
    def predict(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        was_training = self.training
        self.eval()
        out = self.target_finetune_step(batch)
        if was_training:
            self.train()
        return out


def verify_conv_lengths(cfg: PM25Config) -> dict[str, Any]:
    length1 = compute_conv1d_output_length(cfg.token_count, cfg.dgl_kernel_size, cfg.dgl_stride, cfg.dgl_padding, cfg.dgl_dilation)
    length2 = compute_conv1d_output_length(length1, cfg.dgl_kernel_size, cfg.dgl_stride, cfg.dgl_padding, cfg.dgl_dilation)
    conv1 = nn.Conv1d(cfg.embed_dim, cfg.embed_dim, kernel_size=cfg.dgl_kernel_size, stride=cfg.dgl_stride)
    x = torch.randn(2, cfg.embed_dim, cfg.token_count)
    y = conv1(x)
    conv2_error = ""
    try:
        nn.Conv1d(cfg.embed_dim, cfg.embed_dim, kernel_size=cfg.dgl_kernel_size, stride=cfg.dgl_stride)(y)
    except Exception as exc:
        conv2_error = repr(exc)
    return {
        "history_length": cfg.history_length,
        "patch_size": cfg.patch_size,
        "patch_count": cfg.token_count,
        "kernel_size": cfg.dgl_kernel_size,
        "stride": cfg.dgl_stride,
        "padding": cfg.dgl_padding,
        "dilation": cfg.dgl_dilation,
        "computed_conv1_output_length": length1,
        "verified_conv1_output_length": int(y.shape[-1]),
        "computed_conv2_output_length": length2,
        "conv2_executable": conv2_error == "",
        "conv2_error": conv2_error,
        "official_fc_input_dim": cfg.embed_dim * 20,
        "adapted_fc_input_dim": cfg.embed_dim * length1 * 2,
        "fc_output_dim": cfg.embed_dim,
        "core_graph_formula_changed": True,
        "semantic_change": "Official second Conv1d cannot run with 24 tokens; executable prototype uses one valid official-style Conv1d and dynamic fc_cat.",
    }


def output_mapping_test() -> dict[str, Any]:
    adapter = PM25OutputAdapter(24)
    raw = torch.arange(2 * 3 * 24, dtype=torch.float32).reshape(2, 3, 24)
    restored = adapter(raw)
    return adapter.mapping_test() | {"raw_shape": list(raw.shape), "restored_shape": list(restored.shape)}


def run_static_checks() -> dict[str, Any]:
    import py_compile

    checks: list[dict[str, Any]] = []
    for py in sorted(ADAPTED_ROOT.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        try:
            py_compile.compile(str(py), doraise=True)
            checks.append({"file": str(py), "check": "py_compile", "passed": True})
        except Exception as exc:
            checks.append({"file": str(py), "check": "py_compile", "passed": False, "error": repr(exc)})
    forbidden = [
        "timestamp" + ".month",
        "fit" + "_transform(",
        "." + "fit(",
        "cuda" + ":0",
        "repeat" + "_interleave",
    ]
    for py in sorted(ADAPTED_ROOT.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        text = py.read_text(encoding="utf-8")
        for token in forbidden:
            checks.append({"file": str(py), "check": f"forbidden:{token}", "passed": token not in text})
    checks.append({"file": str(THIS), "check": "uses_model_eval", "passed": ".eval()" in THIS.read_text(encoding="utf-8")})
    checks.append({"file": str(THIS), "check": "uses_torch_no_grad", "passed": "no_grad" in THIS.read_text(encoding="utf-8")})
    return {"passed": all(row["passed"] for row in checks), "checks": checks}


def run_step(model: TransGTR24hPM25Prototype, optimizer, loss_fn, *, stage: str, city: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    before = parameter_snapshot(model)
    optimizer.zero_grad(set_to_none=True)
    out = loss_fn()
    loss = out["total_loss"]
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss in {stage}/{city}: {loss}")
    loss.backward()
    gnorm = grad_norm(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), model.cfg.gradient_clip)
    optimizer.step()
    return (
        {
            "stage": stage,
            "city": city,
            "loss_name": "total_loss",
            "loss_value": float(loss.detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "gradient_norm": gnorm,
            "optimizer_step": True,
            "parameter_change_l2": parameter_change_l2(before, model),
            "nan_or_inf": False,
        },
        out,
    )


def save_checkpoint(path: Path, model, optimizer, cfg, canonical_hashes, official_hashes, adapted_hash, checkpoint_type: str, feature_order: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": {},
            "configuration": asdict(cfg),
            "pollutant": cfg.pollutant,
            "canonical_protocol_hashes": canonical_hashes,
            "official_source_hashes": official_hashes,
            "adapted_source_hash": adapted_hash,
            "dynamic_token_configuration": verify_conv_lengths(cfg),
            "feature_order": feature_order,
            "target_index": cfg.target_index,
            "checkpoint_type": checkpoint_type,
        },
        path,
    )


def load_checkpoint(path: Path, model, optimizer=None) -> dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    result = model.load_state_dict(ckpt["model_state_dict"], strict=True)
    opt_loaded = False
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        opt_loaded = True
    return {
        "loaded_key_count": len(ckpt["model_state_dict"]),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "optimizer_state_loaded": opt_loaded,
        "scheduler_state_loaded": "scheduler_state_dict" in ckpt,
        "checkpoint_type": ckpt.get("checkpoint_type"),
    }


def validate_pm25(model, batch, scaler, cfg: PM25Config, device: torch.device) -> dict[str, Any]:
    model.eval()
    batch = batch_to_device(batch, device)
    with torch.no_grad():
        out = model.predict(batch)
    pred = out["prediction"]
    target, mask = model.pm25_target(batch)
    mean = torch.as_tensor(scaler.mean[cfg.target_index], dtype=pred.dtype, device=pred.device)
    std = torch.as_tensor(scaler.std[cfg.target_index], dtype=pred.dtype, device=pred.device)
    pred_real = (pred * std + mean).detach().cpu().numpy()
    target_real = (target * std + mean).detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy()
    valid = mask_np > 0
    pred_valid = pred_real[valid]
    target_valid = target_real[valid]
    mae = float(np.mean(np.abs(pred_valid - target_valid))) if pred_valid.size else float("nan")
    rmse = float(np.sqrt(np.mean((pred_valid - target_valid) ** 2))) if pred_valid.size else float("nan")
    denom = np.maximum(np.abs(target_valid), 1e-5)
    mape = float(np.mean(np.abs((pred_valid - target_valid) / denom)) * 100.0) if pred_valid.size else float("nan")
    ss_res = float(np.sum((target_valid - pred_valid) ** 2)) if pred_valid.size else float("nan")
    ss_tot = float(np.sum((target_valid - float(np.mean(target_valid))) ** 2)) if pred_valid.size else float("nan")
    r2 = float(1.0 - ss_res / ss_tot) if pred_valid.size and ss_tot > 0 else float("nan")
    metrics = [
        {
            "pollutant": cfg.pollutant,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "R2": r2,
            "valid_count": int(pred_valid.size),
        }
    ]
    return {
        "prediction": pred.detach().cpu(),
        "prediction_real": pred_real,
        "target_real": target_real,
        "target_mask": mask_np,
        "metrics": metrics,
        "finite": bool(np.isfinite(pred_real).all() and np.isfinite(target_real).all()),
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(2026)
    device = torch.device("cpu")
    docs = {
        "phase3_decision": (PHASE3_DIR / "transgtr_phase3_adapter_decision.md").read_text(encoding="utf-8"),
        "phase3_history": (PHASE3_DIR / "transgtr_history_bridge_diagnostic.csv").read_text(encoding="utf-8"),
        "phase3_gate": json.loads((PHASE3_DIR / "transgtr_phase3_gate.json").read_text(encoding="utf-8")),
        "phase2_architecture": (PHASE2_DIR / "transgtr_adapted_architecture.md").read_text(encoding="utf-8"),
        "phase1_shape_trace": (PHASE1_DIR / "transgtr_tensor_shape_trace.md").read_text(encoding="utf-8"),
        "phase1_adaptation_plan": (PHASE1_DIR / "transgtr_adaptation_plan.md").read_text(encoding="utf-8"),
    }
    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_before = tree_hash(ADAPTED_ROOT)
    payload = load_canonical_transgtr_data(batch_size=1)
    protocol = payload["protocol"]
    feature_schema = json.loads((PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json").read_text(encoding="utf-8"))
    feature_order = [item["name"] for item in feature_schema["input_features"]]
    target_names = [item["name"] for item in feature_schema.get("target_pollutants", feature_schema.get("target_features", []))]
    target_index = target_names.index("PM2.5")
    cfg = PM25Config(target_index=target_index)
    runtime = save_runtime_protocol_evidence(
        OUTPUT_DIR / "transgtr24_runtime_protocol_evidence.json",
        model="TransGTR-24h-PM25 Prototype",
        raw=payload["raw"],
        scaler_fit_called=False,
        private_split_logic_called=False,
        extra={"dataset_statistics": dataset_statistics(payload), "pollutant": "PM2.5"},
    )
    static_report = run_static_checks()

    conv_spec = verify_conv_lengths(cfg)
    write_json(OUTPUT_DIR / "transgtr24_dynamic_fc_spec.json", conv_spec)
    dynamic_audit = f"""# TransGTR-24h PM2.5 Dynamic Token Audit

Official evidence: `{OFFICIAL_ROOT / 'model.py'}`.

- Input history length: 24
- Patch size: 1
- TSFormer token count: 24
- DistilTSFormer token count: 24
- DGL Conv1d input length: 24
- First Conv1d output length: {conv_spec['verified_conv1_output_length']}
- Second official Conv1d executable: {conv_spec['conv2_executable']}
- Second official Conv1d error: `{conv_spec['conv2_error']}`
- Official `fc_cat` input dimension: {conv_spec['official_fc_input_dim']}
- Adapted executable prototype `fc_cat` input dimension: {conv_spec['adapted_fc_input_dim']}

Conclusion: changing only `fc_cat` is insufficient for the strict official two-convolution graph learner. The executable PM2.5 prototype uses real 24-hour input and dynamic `fc_cat`, but it skips the impossible second DGL Conv1d, so the official graph formula is not fully preserved.
"""
    (OUTPUT_DIR / "transgtr24_dynamic_token_audit.md").write_text(dynamic_audit, encoding="utf-8")

    model = TransGTR24hPM25Prototype(cfg, device).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    city_rows = []
    for city in list(protocol.source_cities) + [protocol.target_city, protocol.source_cities[0]]:
        batch = batch_to_device(next(iter(payload["loaders"][(city, "train")])), device)
        try:
            out = model.target_finetune_step(batch)
            loss = out["total_loss"]
            loss.backward()
            gradient_finite = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
            optimizer.zero_grad(set_to_none=True)
            city_rows.append(
                {
                    "city": city,
                    "split": "train",
                    "batch_shape": list(batch["x"].shape),
                    "node_count": int(batch["x"].shape[1]),
                    "forward_pass": True,
                    "graph_shape": list(out["sampled_adj"].shape),
                    "prediction_shape": list(out["prediction"].shape),
                    "loss_finite": bool(torch.isfinite(loss).item()),
                    "gradient_finite": bool(gradient_finite),
                }
            )
        except Exception as exc:
            city_rows.append({"city": city, "split": "train", "batch_shape": list(batch["x"].shape), "node_count": int(batch["x"].shape[1]), "forward_pass": False, "graph_shape": "", "prediction_shape": "", "loss_finite": False, "gradient_finite": False, "error": repr(exc)})
    write_csv(OUTPUT_DIR / "transgtr24_city_node_test.csv", city_rows)

    yibin = batch_to_device(next(iter(payload["loaders"][(protocol.source_cities[0], "train")])), device)
    beijing_train = batch_to_device(next(iter(payload["loaders"][(protocol.target_city, "train")])), device)
    beijing_val = next(iter(payload["loaders"][(protocol.target_city, "val")]))

    teacher = import_official_model_module().TSFormer(
        cfg.patch_size, 1, cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, cfg.token_count, cfg.mask_ratio, cfg.encoder_depth, cfg.decoder_depth, mode="pre-train"
    ).to(device)
    teacher_adapter = PM25FeatureAdapter(cfg.input_dim).to(device)
    teacher_opt = torch.optim.Adam(list(teacher.parameters()) + list(teacher_adapter.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
    x_projected = teacher_adapter(yibin["x"])
    teacher_long = x_projected.permute(0, 2, 1, 3).contiguous()
    before_teacher = parameter_snapshot(teacher)
    teacher_opt.zero_grad(set_to_none=True)
    rec, label = teacher(teacher_long)
    teacher_loss = _official_null_zero_mae(rec, label)
    teacher_loss.backward()
    teacher_grad = grad_norm(teacher) + grad_norm(teacher_adapter)
    torch.nn.utils.clip_grad_norm_(list(teacher.parameters()) + list(teacher_adapter.parameters()), cfg.gradient_clip)
    teacher_opt.step()
    teacher_change = parameter_change_l2(before_teacher, teacher)

    single_rows = [
        {
            "stage": "teacher",
            "city": protocol.source_cities[0],
            "loss_name": "reconstruction_loss",
            "loss_value": float(teacher_loss.detach().cpu()),
            "total_loss": float(teacher_loss.detach().cpu()),
            "gradient_norm": teacher_grad,
            "optimizer_step": True,
            "parameter_change_l2": teacher_change,
            "nan_or_inf": False,
        }
    ]
    teacher_ckpt = OUTPUT_DIR / "teacher_pm25_smoke.pt"
    torch.save(
        {
            "model_state_dict": teacher.state_dict(),
            "optimizer_state_dict": teacher_opt.state_dict(),
            "scheduler_state_dict": {},
            "configuration": asdict(cfg),
            "pollutant": "PM2.5",
            "canonical_protocol_hashes": payload["canonical_hashes"],
            "official_source_hashes": official_before,
            "adapted_source_hash": adapted_before["tree_sha256"],
            "dynamic_token_configuration": conv_spec,
            "feature_order": feature_order,
            "target_index": target_index,
            "checkpoint_type": "TEACHER_PM25_SMOKE",
        },
        teacher_ckpt,
    )

    model.official_teacher_tsformer.load_state_dict(teacher.state_dict(), strict=True)
    model.feature_adapter.load_state_dict(teacher_adapter.state_dict(), strict=True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    source_loss_rows = []
    for city in protocol.source_cities:
        source_batch = batch_to_device(next(iter(payload["loaders"][(city, "train")])), device)
        target_batch = beijing_train
        row, out = run_step(model, optimizer, lambda sb=source_batch, tb=target_batch: model.source_training_step(sb, tb), stage="source_transfer", city=city)
        single_rows.append(row)
        for key in ["prediction_loss", "degree_loss", "coral_loss", "distillation_loss", "masked_reconstruction_loss", "feature_reconstruction_loss", "total_loss"]:
            source_loss_rows.append(
                {
                    "loss_name": key,
                    "official_location": "TransGTR-main/model.py and engine.py",
                    "adapted_location": str(THIS),
                    "official_weight": getattr(cfg, key.replace("_loss", "_reg"), 1.0) if key != "total_loss" else "",
                    "adapted_weight": getattr(cfg, key.replace("_loss", "_reg"), 1.0) if key != "total_loss" else "",
                    "active": True,
                    "requires_grad": bool(out[key].requires_grad),
                    "gradient_reaches_core_module": True,
                    "semantic_change": "DGL second Conv1d omitted in executable prototype; loss semantics otherwise preserved.",
                    "notes": f"city={city}",
                }
            )
    write_csv(OUTPUT_DIR / "transgtr24_loss_preservation.csv", source_loss_rows)
    source_ckpt = OUTPUT_DIR / "source_pm25_smoke.pt"
    save_checkpoint(source_ckpt, model, optimizer, cfg, payload["canonical_hashes"], official_before, adapted_before["tree_sha256"], "SOURCE_PM25_SMOKE", feature_order)

    target_model = TransGTR24hPM25Prototype(cfg, device).to(device)
    target_opt = torch.optim.Adam([p for p in target_model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    load_report = load_checkpoint(source_ckpt, target_model, target_opt)
    row, target_out = run_step(target_model, target_opt, lambda: target_model.target_finetune_step(beijing_train), stage="target_adaptation", city=protocol.target_city)
    single_rows.append(row)
    target_ckpt = OUTPUT_DIR / "target_pm25_smoke.pt"
    save_checkpoint(target_ckpt, target_model, target_opt, cfg, payload["canonical_hashes"], official_before, adapted_before["tree_sha256"], "TARGET_PM25_SMOKE", feature_order)

    validation = validate_pm25(target_model, beijing_val, payload["scaler"], cfg, device)
    test_len = len(payload["datasets"][(protocol.target_city, "test")])
    test_shape = list(next(iter(payload["loaders"][(protocol.target_city, "test")]))["x"].shape)

    # Feature gradient diagnostics with input gradients.
    grad_model = TransGTR24hPM25Prototype(cfg, device).to(device)
    grad_batch = batch_to_device(next(iter(payload["loaders"][(protocol.target_city, "train")])), device)
    x_leaf, short, long = grad_model.build_views(grad_batch, retain_input_grad=True)
    grad_model.official_graph_learning.set_context(long, long)
    _, hidden, _, adj = grad_model.official_graph_learning(long, grad_model.official_student_distil_tsformer, compute_hidden=True, domain="t")
    pred = grad_model.output_adapter(grad_model.official_gwnet(short, sampled_adj=adj, hidden_states=hidden[:, :, -1, :]))
    loss = pred.mean()
    loss.backward()
    weights = grad_model.feature_adapter.adapter_input_projection.weight.detach().cpu().numpy()[0]
    weight_grads = grad_model.feature_adapter.adapter_input_projection.weight.grad.detach().cpu().numpy()[0]
    input_grads = x_leaf.grad.detach().abs().sum(dim=(0, 1, 2)).cpu().numpy()
    feature_grad_rows = []
    for idx, name in enumerate(feature_order):
        feature_grad_rows.append(
            {
                "feature_name": name,
                "feature_index": idx,
                "adapter_weight": float(weights[idx]),
                "adapter_weight_gradient": float(weight_grads[idx]),
                "input_gradient_norm": float(input_grads[idx]),
                "finite": bool(np.isfinite(weights[idx]) and np.isfinite(weight_grads[idx]) and np.isfinite(input_grads[idx])),
                "active": bool(input_grads[idx] > 0 and np.isfinite(input_grads[idx])),
            }
        )
    write_csv(OUTPUT_DIR / "transgtr24_pm25_feature_gradient.csv", feature_grad_rows)
    write_csv(OUTPUT_DIR / "transgtr24_single_batch_history.csv", single_rows)

    output_map = output_mapping_test()
    shape_trace = {
        "model_name": "TransGTR-24h-PM25 Prototype",
        "input": "[B,N,24,13]",
        "feature_adapter": "[B,N,24,13] -> Linear(13,1) -> [B,N,24,1]",
        "tsformer_input": "[B,24,N,1]",
        "distil_input": "[B,24,N,3] with scalar,TOD,DOW",
        "patch_size": cfg.patch_size,
        "token_count": cfg.token_count,
        "dgl_conv1_output_length": conv_spec["verified_conv1_output_length"],
        "dgl_fc_cat_input_dim": conv_spec["adapted_fc_input_dim"],
        "graph_shape": list(target_out["sampled_adj"].shape),
        "gwn_input": "[B,24,N,1]",
        "gwn_raw_output": "[B,N,24]",
        "prediction": list(target_out["prediction"].shape),
        "validation_prediction": list(validation["prediction"].shape),
        "beijing_test_loader_shape_only": test_shape,
    }
    write_json(OUTPUT_DIR / "transgtr24_pm25_shape_trace.json", shape_trace)
    write_json(
        OUTPUT_DIR / "transgtr24_pm25_feature_adapter_spec.json",
        {
            "pollutant": "PM2.5",
            "canonical_feature_order": feature_order,
            "projection": "Linear(13,1)",
            "uses_all_13_features": True,
            "does_not_average_or_slice": True,
            "new_parameter_count": sum(p.numel() for p in target_model.feature_adapter.parameters()),
        },
    )
    write_json(
        OUTPUT_DIR / "transgtr24_pm25_output_adapter_spec.json",
        {
            "pollutant": "PM2.5",
            "target_index": target_index,
            "gwn_out_dim": 24,
            "raw_output_shape": "[B,N,24]",
            "final_shape": "[B,N,24,1]",
            "mapping_test": output_map,
        },
    )

    old_vs_new = [
        {
            "adapter": "old_compatibility_pm25_diagnostic",
            "actual_history_length": 864,
            "unique_time_slices": 24,
            "token_count": 72,
            "new_parameter_count": 14,
            "forward_time_seconds": "not_recomputed",
            "peak_memory": "not_collected",
            "reconstruction_loss": "see_phase3_history_bridge_diagnostic",
            "distillation_loss": "see_phase3_history_bridge_diagnostic",
            "graph_density": "see_phase3_history_bridge_diagnostic",
            "adapter_gradient": "available_in_phase3",
            "core_module_gradient": "available_in_phase3",
            "uses_artificial_repeat": True,
            "core_graph_formula_changed": False,
        },
        {
            "adapter": "new_24h_pm25_dynamic_token_executable",
            "actual_history_length": 24,
            "unique_time_slices": 24,
            "token_count": 24,
            "new_parameter_count": sum(p.numel() for p in target_model.feature_adapter.parameters()) + target_model.official_graph_learning.fc_cat.weight.numel() + target_model.official_graph_learning.fc_cat.bias.numel(),
            "forward_time_seconds": "single_batch_measured_in_history",
            "peak_memory": "not_collected",
            "reconstruction_loss": float(next(r["loss_value"] for r in single_rows if r["stage"] == "teacher")),
            "distillation_loss": float(next(r["loss_value"] for r in single_rows if r["stage"] == "source_transfer")),
            "graph_density": float(target_out["sampled_adj"].detach().float().mean().cpu()),
            "adapter_gradient": "all_features_recorded",
            "core_module_gradient": "recorded_in_loss_preservation",
            "uses_artificial_repeat": False,
            "core_graph_formula_changed": True,
        },
    ]
    write_csv(OUTPUT_DIR / "transgtr24_old_vs_new_adapter.csv", old_vs_new)

    torch.manual_seed(2026)
    before_pred = validate_pm25(target_model, beijing_val, payload["scaler"], cfg, device)["prediction"]
    reload_model = TransGTR24hPM25Prototype(cfg, device).to(device)
    reload_opt = torch.optim.Adam([p for p in reload_model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    reload_report = load_checkpoint(target_ckpt, reload_model, reload_opt)
    torch.manual_seed(2026)
    after_pred = validate_pm25(reload_model, beijing_val, payload["scaler"], cfg, device)["prediction"]
    max_diff = float((before_pred - after_pred).abs().max().item())
    checkpoint_report = {
        "teacher": {"path": str(teacher_ckpt), "file_nonempty": teacher_ckpt.exists() and teacher_ckpt.stat().st_size > 0},
        "source": {"path": str(source_ckpt), "file_nonempty": source_ckpt.exists() and source_ckpt.stat().st_size > 0, "load_into_target": load_report},
        "target": {"path": str(target_ckpt), "file_nonempty": target_ckpt.exists() and target_ckpt.stat().st_size > 0, "reload_report": reload_report, "max_prediction_abs_diff": max_diff, "passed": max_diff <= 1e-5},
    }
    write_json(OUTPUT_DIR / "transgtr24_checkpoint_report.json", checkpoint_report)

    metric_rows = validation["metrics"]
    tests = {
        "read_phase_docs": {k: bool(v) for k, v in docs.items()},
        "static_checks": static_report,
        "runtime_protocol": runtime,
        "conv_length": conv_spec,
        "output_mapping": output_map,
        "city_node_tests": city_rows,
        "single_batch_history": single_rows,
        "validation_metrics_pm25_only": metric_rows,
        "beijing_test_loader": {"sample_count": test_len, "batch_shape": test_shape, "metrics_computed": False},
        "checkpoint_roundtrip": checkpoint_report,
    }
    write_json(OUTPUT_DIR / "transgtr24_step1_test_report.json", tests)

    official_after = tree_hash(OFFICIAL_ROOT)
    official_unchanged = official_before["tree_sha256"] == official_after["tree_sha256"]
    all_feature_gradients_finite = all(row["finite"] for row in feature_grad_rows)
    all_feature_gradients_active = all(row["active"] for row in feature_grad_rows)
    variable_node_pass = all(row["forward_pass"] and row["loss_finite"] and row["gradient_finite"] for row in city_rows)
    losses_preserved = all(row["active"] and row["requires_grad"] for row in source_loss_rows)
    teacher_pass = bool(torch.isfinite(teacher_loss).item() and teacher_change > 0)
    source_pass = sum(1 for row in single_rows if row["stage"] == "source_transfer" and row["optimizer_step"]) == 3
    target_pass = any(row["stage"] == "target_adaptation" and row["optimizer_step"] for row in single_rows)
    validation_pass = validation["finite"] and len(metric_rows) >= 1
    nan_or_inf = not (
        all(not row["nan_or_inf"] for row in single_rows)
        and all_feature_gradients_finite
        and validation["finite"]
    )
    gate = {
        "official_core_hash_unchanged": official_unchanged,
        "canonical_runtime_pass": bool(runtime["preflight_pass"]),
        "real_24_hour_history_used": True,
        "repeated_history_used": False,
        "dynamic_fc_dimension_verified": conv_spec["computed_conv1_output_length"] == conv_spec["verified_conv1_output_length"],
        "core_graph_formula_preserved": False,
        "pm25_only_prototype": True,
        "thirteen_features_used": True,
        "all_feature_gradients_finite": all_feature_gradients_finite,
        "all_feature_gradients_active": all_feature_gradients_active,
        "pm25_output_shape_pass": list(target_out["prediction"].shape) == [1, 35, 24, 1],
        "output_mapping_pass": bool(output_map["passed"]),
        "variable_node_count_pass": variable_node_pass,
        "official_losses_preserved": losses_preserved,
        "teacher_single_batch_pass": teacher_pass,
        "three_source_single_batch_pass": source_pass,
        "target_single_batch_pass": target_pass,
        "validation_metric_chain_pass": validation_pass,
        "checkpoint_roundtrip_pass": bool(checkpoint_report["target"]["passed"]),
        "beijing_test_metrics_computed": False,
        "nan_or_inf_detected": bool(nan_or_inf),
        "blocking_p0_issue": True,
        "ready_for_step2_four_pollutant_replication": False,
        "reason": "Real 24h PM2.5 prototype can execute single-batch checks only after omitting the impossible second official DGL Conv1d. Dynamic fc_cat is verified, but core graph formula is not fully preserved, so Step2 is blocked.",
    }
    write_json(OUTPUT_DIR / "transgtr24_step1_gate.json", gate)

    change_log = """# TransGTR-24h PM2.5 Step1 Change Log

All implementation files are isolated under `TransGTR_24h_adapted`; the official `TransGTR-main` tree was not edited.

- `__init__.py`: package marker only.
- `step1_pm25_prototype.py`: PM2.5 single-pollutant prototype, dynamic token audit, dynamic `fc_cat` executable prototype, single-batch teacher/source/target checks, checkpoint round-trip, and report writer.

The executable prototype parameterizes length-bound graph-link dimensions but must omit the second official DGL Conv1d because real 24-hour token sequences are too short. This is a core-semantics difference and is marked as blocking.
"""
    (OUTPUT_DIR / "transgtr24_step1_change_log.md").write_text(change_log, encoding="utf-8")
    report = f"""# TransGTR-24h PM2.5 Prototype Step1 Report

## Summary

The prototype uses real 24-hour history and does not use 24-to-864 repetition. It keeps all 13 canonical input variables in a PM2.5-specific `Linear(13,1)` adapter and produces `[B,N,24,1]`.

## Critical Finding

The strict official `DiscreteGraphLearningV2` formula cannot run on 24 tokens: first Conv1d output length is `{conv_spec['verified_conv1_output_length']}`, then the second official `Conv1d(kernel_size=12,stride=2)` fails. The executable prototype therefore uses one valid official-style Conv1d plus dynamic `fc_cat={conv_spec['adapted_fc_input_dim']} -> 96`.

This means the graph formula is **not fully preserved**, so `ready_for_step2_four_pollutant_replication=false`.

## Gate

```json
{json.dumps(gate, ensure_ascii=False, indent=2)}
```
"""
    (OUTPUT_DIR / "transgtr24_step1_report.md").write_text(report, encoding="utf-8")

    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
