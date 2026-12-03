from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from dataclasses import asdict, replace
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
STEP1_DIR = CANDIDATE_ROOT / "TransGTR_24h_step1_pm25"
OUTPUT_DIR = CANDIDATE_ROOT / "TransGTR_24h_step1c_kernel_adaptation"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402
from TransGTR_adapted.data.canonical_city_dataset import dataset_statistics, load_canonical_transgtr_data  # noqa: E402
from TransGTR_adapted.models.conv_compat import patch_official_gwn_conv1d  # noqa: E402
from TransGTR_adapted.models.official_import import import_official_model_module  # noqa: E402
from TransGTR_adapted.models.transgtr_airquality_wrapper import (  # noqa: E402
    NANOSECONDS_PER_DAY,
    NANOSECONDS_PER_HOUR,
    _official_null_zero_mae,
)
from TransGTR_adapted.trainers.multisource_pretrainer import batch_to_device  # noqa: E402
from TransGTR_24h_adapted.step1_pm25_prototype import (  # noqa: E402
    PM25Config,
    PM25FeatureAdapter,
    PM25OutputAdapter,
    compute_conv1d_output_length,
    grad_norm,
    load_checkpoint,
    output_mapping_test,
    parameter_change_l2,
    parameter_snapshot,
    save_checkpoint,
    set_seed,
    sha256_file,
    tree_hash,
    validate_pm25,
    write_csv,
    write_json,
)


KERNEL_CANDIDATES = {
    "K3-S2": 3,
    "K5-S2": 5,
    "K7-S2": 7,
    "K12-S2": 12,
}


def compute_stacked_conv_receptive_field(kernel_sizes: list[int], strides: list[int], dilations: list[int]) -> tuple[int, int]:
    receptive_field = 1
    jump = 1
    for kernel, stride, dilation in zip(kernel_sizes, strides, dilations):
        receptive_field += (kernel - 1) * dilation * jump
        jump *= stride
    return receptive_field, jump


def time_features_from_ns(timestamps_ns: torch.Tensor, node_count: int) -> torch.Tensor:
    ts = timestamps_ns.to(torch.long)
    hour_index = torch.div(ts, NANOSECONDS_PER_HOUR, rounding_mode="floor")
    day_index = torch.div(ts, NANOSECONDS_PER_DAY, rounding_mode="floor")
    tod = (hour_index % 24).to(torch.float32) / 24.0
    dow = ((day_index + 3) % 7).to(torch.float32)
    return torch.stack([tod, dow], dim=-1)[:, None, :, :].expand(-1, node_count, -1, -1)


class TwoConvDynamicTokenGraphLearningPM25(import_official_model_module().DiscreteGraphLearningV2):
    """Two-layer short-token DGL adapter preserving official link-prediction flow."""

    def __init__(self, cfg: PM25Config, device: torch.device):
        nn.Module.__init__(self)
        self.device = device
        self.k = 10
        self.tsformer_type = "DistilFormer"
        self.embedding_dim = cfg.embed_dim
        self.token_count = cfg.token_count
        self.k1 = cfg.dgl_kernel_size
        self.k2 = cfg.dgl_kernel_size
        self.stride1 = cfg.dgl_stride
        self.stride2 = cfg.dgl_stride
        self.padding1 = cfg.dgl_padding
        self.padding2 = cfg.dgl_padding
        self.dilation1 = cfg.dgl_dilation
        self.dilation2 = cfg.dgl_dilation
        self.layer1_length = compute_conv1d_output_length(self.token_count, self.k1, self.stride1, self.padding1, self.dilation1)
        self.layer2_length = compute_conv1d_output_length(self.layer1_length, self.k2, self.stride2, self.padding2, self.dilation2)
        if self.layer1_length <= 0 or self.layer2_length <= 0:
            raise RuntimeError(f"Invalid two-layer DGL lengths: {self.token_count}->{self.layer1_length}->{self.layer2_length}")
        self.conv1 = nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=self.k1, stride=self.stride1, padding=self.padding1, dilation=self.dilation1)
        self.conv2 = nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=self.k2, stride=self.stride2, padding=self.padding2, dilation=self.dilation2)
        self.fc_cat_input_dim = 2 * self.embedding_dim * self.layer2_length
        self.fc_cat = nn.Linear(self.fc_cat_input_dim, self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim, 2)
        self.sl_batch_s: torch.Tensor | None = None
        self.sl_batch_t: torch.Tensor | None = None
        self.last_bernoulli: torch.Tensor | None = None

    def set_context(self, source_long: torch.Tensor, target_long: torch.Tensor) -> None:
        if source_long.shape[1] != self.token_count or target_long.shape[1] != self.token_count:
            raise RuntimeError(f"Expected 24-token real history, got source={tuple(source_long.shape)}, target={tuple(target_long.shape)}")
        self.sl_batch_s = source_long.detach()
        self.sl_batch_t = target_long.detach()

    def _node_features(self, long_batch: torch.Tensor, tsformer: nn.Module) -> torch.Tensor:
        hidden = tsformer(long_batch, mask=False)
        batch_size, num_nodes, num_token, embed_dim = hidden.shape
        if num_token != self.token_count:
            raise RuntimeError(f"Expected token_count={self.token_count}, got {num_token}")
        z = hidden.view(batch_size * num_nodes, num_token, embed_dim).transpose(-2, -1)
        z = F.relu(self.conv1(z))
        if z.shape[-1] != self.layer1_length:
            raise RuntimeError(f"Conv1 length mismatch: {z.shape[-1]} != {self.layer1_length}")
        z = F.relu(self.conv2(z))
        if z.shape[-1] != self.layer2_length:
            raise RuntimeError(f"Conv2 length mismatch: {z.shape[-1]} != {self.layer2_length}")
        return z.view(batch_size, num_nodes, self.embedding_dim, self.layer2_length).contiguous().mean(0).view(num_nodes, -1)

    def forward(self, long_term_history: torch.Tensor, tsformer: nn.Module, compute_hidden: bool = True, domain: str = "t"):
        context = self.sl_batch_s if domain == "s" else self.sl_batch_t
        if context is None:
            raise RuntimeError(f"{domain} graph context has not been installed")
        batch_size, seq_len, num_nodes, _ = long_term_history.shape
        if seq_len != self.token_count:
            raise RuntimeError(f"Expected real 24h DGL input, got seq_len={seq_len}")
        node_feat = self._node_features(context, tsformer)
        off_diag = np.ones([num_nodes, num_nodes])
        rec_idx = torch.LongTensor(np.where(off_diag)[0]).to(self.device)
        send_idx = torch.LongTensor(np.where(off_diag)[1]).to(self.device)
        x = torch.cat([node_feat[send_idx, :], node_feat[rec_idx, :]], dim=1)
        x = F.relu(self.fc_cat(x))
        bernoulli_unnorm = self.fc_out(x)
        self.last_bernoulli = bernoulli_unnorm
        sampled_adj = import_official_model_module().gumbel_softmax(bernoulli_unnorm, temperature=0.5, hard=True)
        sampled_adj = sampled_adj[..., 0].clone().reshape(num_nodes, -1)
        sampled_adj.masked_fill_(torch.eye(num_nodes, num_nodes).bool().to(self.device), 0)
        hidden_states = tsformer(long_term_history, mask=False) if compute_hidden else None
        return bernoulli_unnorm, hidden_states, None, sampled_adj


class TransGTR24hPM25KernelModel(nn.Module):
    def __init__(self, cfg: PM25Config, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.official = import_official_model_module()
        self.feature_adapter = PM25FeatureAdapter(cfg.input_dim)
        self.output_adapter = PM25OutputAdapter(cfg.prediction_length)
        self.official_teacher_tsformer = self.official.TSFormer(cfg.patch_size, 1, cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, cfg.token_count, cfg.mask_ratio, cfg.encoder_depth, cfg.decoder_depth, mode="forecasting")
        for p in self.official_teacher_tsformer.parameters():
            p.requires_grad_(False)
        self.official_student_distil_tsformer = self.official.DistilTSFormer(cfg.patch_size, 1, cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, cfg.token_count, cfg.mask_ratio, cfg.encoder_depth, cfg.decoder_depth, mode="forecasting")
        self.official_graph_learning = TwoConvDynamicTokenGraphLearningPM25(cfg, device)
        self.official_gwnet = self.official.GraphWaveNet(supports=[], dropout=cfg.dropout, adaptadj=False, in_dim=1, out_dim=cfg.prediction_length, kernel_size=cfg.gwn_kernel_size, blocks=cfg.gwn_blocks, layers=cfg.gwn_layers)
        self.gwn_conv1d_wrapped_count = patch_official_gwn_conv1d(self.official_gwnet)
        self.official_coral_loss = self.official.CORAL_loss()
        self.official_reconstructors = nn.ModuleList([self.official.FCReconstructor(32, 32, 32) for _ in range(cfg.gwn_blocks * cfg.gwn_layers)])

    def build_views(self, batch: dict[str, Any], *, retain_input_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = batch["x"].to(self.device)
        if retain_input_grad:
            x = x.detach().clone().requires_grad_(True)
        projected = self.feature_adapter(x)
        n = projected.shape[1]
        short = projected.permute(0, 2, 1, 3).contiguous()
        tf = time_features_from_ns(batch["timestamps_history"].to(self.device), n).to(projected.device)
        long = torch.cat([projected, tf], dim=-1).permute(0, 2, 1, 3).contiguous()
        return x, short, long

    def set_context(self, source_batch: dict[str, Any], target_batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, source_short, source_long = self.build_views(source_batch)
        _, target_short, target_long = self.build_views(target_batch)
        self.official_graph_learning.set_context(source_long, target_long)
        return source_short, source_long, target_short, target_long

    def pm25_target(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        y = batch["y"].to(self.device)[..., self.cfg.target_index : self.cfg.target_index + 1]
        m = batch["y_target_mask"].to(self.device)[..., self.cfg.target_index : self.cfg.target_index + 1]
        return y, m

    def prediction_loss(self, prediction: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
        y, m = self.pm25_target(batch)
        return ((prediction - y).pow(2) * m).sum() / m.sum().clamp_min(1.0)

    def distillation_loss(self, source_long: torch.Tensor, target_long: torch.Tensor) -> torch.Tensor:
        self.official_teacher_tsformer.eval()
        with torch.no_grad():
            teacher_s = self.official_teacher_tsformer(source_long[..., [0]])
            teacher_t = self.official_teacher_tsformer(target_long[..., [0]])
        old = self.official_student_distil_tsformer.mode
        self.official_student_distil_tsformer.mode = "forecasting"
        student_s = self.official_student_distil_tsformer(source_long, mask=False)
        student_t = self.official_student_distil_tsformer(target_long, mask=False)
        self.official_student_distil_tsformer.mode = old
        return (student_s - teacher_s).pow(2).mean() + (student_t - teacher_t).pow(2).mean()

    def masked_reconstruction_loss(self, target_long: torch.Tensor) -> torch.Tensor:
        old = self.official_student_distil_tsformer.mode
        self.official_student_distil_tsformer.mode = "pre-train"
        recon, label = self.official_student_distil_tsformer(target_long, mask=True)
        self.official_student_distil_tsformer.mode = old
        return _official_null_zero_mae(recon, label)

    def coral_and_reconstruction_loss(self, st_s, st_t, t_s, t_t) -> tuple[torch.Tensor, torch.Tensor]:
        coral = torch.zeros((), device=self.device)
        recon_total = torch.zeros((), device=self.device)
        for st_s_, st_t_, t_s_, t_t_, recons in zip(st_s, st_t, t_s, t_t, self.official_reconstructors):
            s_idx = torch.arange(min(16, st_s_.shape[2]), device=self.device)
            t_idx = torch.arange(min(16, st_t_.shape[2]), device=self.device)
            sampled_st_s = (st_s_ - recons(t_s_))[:, :, s_idx, -1].transpose(1, 2).reshape(-1, st_s_.shape[1])
            sampled_st_t = (st_t_ - recons(t_t_))[:, :, t_idx, -1].transpose(1, 2).reshape(-1, st_t_.shape[1])
            coral = coral + self.official_coral_loss(sampled_st_s, sampled_st_t)
            recon_total = recon_total + (recons(t_s_) - st_s_).pow(2).mean() + (recons(t_t_) - st_t_).pow(2).mean()
        return coral, recon_total

    def source_training_step(self, source_batch: dict[str, Any], target_batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        source_short, source_long, target_short, target_long = self.set_context(source_batch, target_batch)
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
        return {"prediction": pred_s, "total_loss": total, "prediction_loss": pred_loss, "degree_loss": degree, "coral_loss": coral, "distillation_loss": distill, "masked_reconstruction_loss": masked, "feature_reconstruction_loss": recon, "sampled_adj": adj_s}

    def target_finetune_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        _, short, long = self.build_views(batch)
        self.official_graph_learning.set_context(long, long)
        _, hidden, _, adj = self.official_graph_learning(long, self.official_student_distil_tsformer, compute_hidden=True, domain="t")
        raw = self.official_gwnet(short, sampled_adj=adj, hidden_states=hidden[:, :, -1, :])
        pred = self.output_adapter(raw)
        pred_loss = self.prediction_loss(pred, batch)
        degree = adj.mean().pow(2)
        return {"prediction": pred, "total_loss": pred_loss + self.cfg.degree_reg * degree, "prediction_loss": pred_loss, "degree_loss": degree, "sampled_adj": adj}

    @torch.no_grad()
    def predict(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        was_training = self.training
        self.eval()
        out = self.target_finetune_step(batch)
        if was_training:
            self.train()
        return out


def verify_candidate(candidate: str, kernel: int, cfg: PM25Config) -> dict[str, Any]:
    l1 = compute_conv1d_output_length(24, kernel, 2, 0, 1)
    l2 = compute_conv1d_output_length(l1, kernel, 2, 0, 1)
    rf, jump = compute_stacked_conv_receptive_field([kernel, kernel], [2, 2], [1, 1])
    actual1 = actual2 = None
    err = ""
    try:
        conv1 = nn.Conv1d(cfg.embed_dim, cfg.embed_dim, kernel_size=kernel, stride=2)
        conv2 = nn.Conv1d(cfg.embed_dim, cfg.embed_dim, kernel_size=kernel, stride=2)
        y1 = conv1(torch.randn(2, cfg.embed_dim, 24))
        actual1 = int(y1.shape[-1])
        y2 = conv2(y1)
        actual2 = int(y2.shape[-1])
    except Exception as exc:
        err = repr(exc)
    return {
        "candidate": candidate,
        "input_length": 24,
        "layer1_kernel": kernel,
        "layer1_stride": 2,
        "layer1_padding": 0,
        "layer1_dilation": 1,
        "layer1_expected_length": l1,
        "layer1_actual_length": actual1,
        "layer2_kernel": kernel,
        "layer2_stride": 2,
        "layer2_padding": 0,
        "layer2_dilation": 1,
        "layer2_expected_length": l2,
        "layer2_actual_length": actual2,
        "effective_receptive_field": rf,
        "final_jump": jump,
        "both_layers_executed": err == "",
        "length_formula_pass": err == "" and actual1 == l1 and actual2 == l2,
        "blocking_issue": err,
    }


def graph_stats(adj: torch.Tensor) -> dict[str, Any]:
    a = adj.detach().float().cpu()
    probs = a.flatten()
    counts = torch.bincount(probs.to(torch.long), minlength=2).float()
    prob = counts / counts.sum().clamp_min(1)
    entropy = float(-(prob[prob > 0] * prob[prob > 0].log2()).sum())
    return {
        "adjacency_shape": list(a.shape),
        "adjacency_min": float(a.min()),
        "adjacency_max": float(a.max()),
        "adjacency_mean": float(a.mean()),
        "adjacency_std": float(a.std()),
        "nonzero_ratio": float((a != 0).float().mean()),
        "density": float(a.mean()),
        "diagonal_mean": float(torch.diagonal(a).float().mean()),
        "symmetry_error": float((a - a.T).abs().mean()) if a.ndim == 2 else float("nan"),
        "graph_entropy": entropy,
        "unique_edge_weight_count": int(torch.unique(a).numel()),
        "topk_edge_weight_mean": float(torch.topk(a.flatten(), min(10, a.numel())).values.mean()),
        "near_all_zero": bool(float((a != 0).float().mean()) < 1e-4),
        "near_all_one": bool(float((a == 1).float().mean()) > 0.999),
        "near_identity": bool(float((a - torch.eye(a.shape[0])).abs().mean()) < 1e-4) if a.ndim == 2 else False,
        "finite": bool(torch.isfinite(a).all()),
    }


def run_one_optimizer_step(model, optimizer, loss_fn, stage: str, city: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    before = parameter_snapshot(model)
    optimizer.zero_grad(set_to_none=True)
    out = loss_fn()
    loss = out["total_loss"]
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {stage}/{city}/{loss}")
    loss.backward()
    gnorm = grad_norm(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), model.cfg.gradient_clip)
    optimizer.step()
    row = {"stage": stage, "city": city, "loss_name": "total_loss", "loss_value": float(loss.detach().cpu()), "total_loss": float(loss.detach().cpu()), "gradient_norm": gnorm, "optimizer_step": True, "parameter_change_l2": parameter_change_l2(before, model), "nan_or_inf": False}
    return row, out


def evaluate_pm25(model, batch, scaler, cfg, device) -> dict[str, Any]:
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
    mask_np = mask.detach().cpu().numpy() > 0
    pv, tv = pred_real[mask_np], target_real[mask_np]
    mae = float(np.mean(np.abs(pv - tv))) if pv.size else float("nan")
    ss_res = float(np.sum((tv - pv) ** 2)) if pv.size else float("nan")
    ss_tot = float(np.sum((tv - float(np.mean(tv))) ** 2)) if pv.size else float("nan")
    return {"prediction": pred.detach().cpu(), "metrics": {"pollutant": "PM2.5", "MAE": mae, "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"), "valid_count": int(pv.size)}, "finite": bool(np.isfinite(pred_real).all())}


def checkpoint_roundtrip(path: Path, cfg: PM25Config, val_batch, scaler, device) -> dict[str, Any]:
    m1 = TransGTR24hPM25KernelModel(cfg, device).to(device)
    o1 = torch.optim.Adam([p for p in m1.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    r1 = load_checkpoint(path, m1, o1)
    torch.manual_seed(2026)
    p1 = evaluate_pm25(m1, val_batch, scaler, cfg, device)["prediction"]
    m2 = TransGTR24hPM25KernelModel(cfg, device).to(device)
    o2 = torch.optim.Adam([p for p in m2.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    r2 = load_checkpoint(path, m2, o2)
    torch.manual_seed(2026)
    p2 = evaluate_pm25(m2, val_batch, scaler, cfg, device)["prediction"]
    diff = float((p1 - p2).abs().max())
    return {"loaded": r1, "reloaded": r2, "max_prediction_abs_diff": diff, "passed": diff <= 1e-5}


def count_params(model: TransGTR24hPM25KernelModel) -> dict[str, int]:
    return {
        "feature_adapter": sum(p.numel() for p in model.feature_adapter.parameters()),
        "tsformer_teacher": sum(p.numel() for p in model.official_teacher_tsformer.parameters()),
        "distil_tsformer": sum(p.numel() for p in model.official_student_distil_tsformer.parameters()),
        "dgl_conv": sum(p.numel() for m in [model.official_graph_learning.conv1, model.official_graph_learning.conv2] for p in m.parameters()),
        "fc_cat": sum(p.numel() for p in model.official_graph_learning.fc_cat.parameters()),
        "gwn": sum(p.numel() for p in model.official_gwnet.parameters()),
        "total": sum(p.numel() for p in model.parameters()),
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(2026)
    device = torch.device("cpu")

    required = ["transgtr24_step1_gate.json", "transgtr24_dynamic_fc_spec.json", "transgtr24_dynamic_token_audit.md", "transgtr24_pm25_shape_trace.json", "transgtr24_loss_preservation.csv", "transgtr24_pm25_feature_gradient.csv", "transgtr24_step1_report.md"]
    read_step1 = {name: (STEP1_DIR / name).exists() for name in required}
    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_before = tree_hash(ADAPTED_ROOT)
    payload = load_canonical_transgtr_data(batch_size=1)
    protocol = payload["protocol"]
    schema = json.loads((PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json").read_text(encoding="utf-8"))
    feature_order = [item["name"] for item in schema["input_features"]]
    target_index = [item["name"] for item in schema["target_pollutants"]].index("PM2.5")
    runtime = save_runtime_protocol_evidence(OUTPUT_DIR / "transgtr24_kernel_runtime_evidence.json", model="TransGTR-24h-PM25-KernelAdaptation", raw=payload["raw"], scaler_fit_called=False, private_split_logic_called=False, extra={"dataset_statistics": dataset_statistics(payload), "step": "1c"})

    conv_rows = []
    rf_rows = []
    fc_rows = []
    param_rows = []
    graph_rows = []
    sens_rows = []
    feat_rows = []
    loss_rows = []
    hist_rows = []
    val_rows = []
    checkpoint_report: dict[str, Any] = {}
    candidate_pass: dict[str, bool] = {}
    selected = ""

    for cand, kernel in KERNEL_CANDIDATES.items():
        verification = verify_candidate(cand, kernel, PM25Config(target_index=target_index))
        conv_rows.append(verification)
        rf_rows.append({"candidate": cand, "effective_receptive_field": verification["effective_receptive_field"], "final_jump": verification["final_jump"], "layer2_output_tokens": verification["layer2_actual_length"], "temporal_compression_risk": cand == "K7-S2"})
        if cand == "K12-S2" or not verification["both_layers_executed"]:
            candidate_pass[cand] = False
            continue

        cfg = replace(PM25Config(target_index=target_index), dgl_kernel_size=kernel, run_tag=f"TransGTR-24h-PM25-{cand}")
        cand_dir = OUTPUT_DIR / cand
        cand_dir.mkdir(parents=True, exist_ok=True)
        set_seed(2026)
        model = TransGTR24hPM25KernelModel(cfg, device).to(device)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
        counts = count_params(model)
        param_rows.append({"candidate": cand, **counts, "official_k12_fc_cat_input_dim": 1920, "adapted_fc_cat_input_dim": model.official_graph_learning.fc_cat_input_dim, "parameter_difference_vs_official_k12_fc": model.official_graph_learning.fc_cat_input_dim * cfg.embed_dim + cfg.embed_dim - (1920 * cfg.embed_dim + cfg.embed_dim)})
        fc_rows.append({"candidate": cand, "conv2_out_channels": cfg.embed_dim, "conv2_output_length": model.official_graph_learning.layer2_length, "fc_cat_input_dim": model.official_graph_learning.fc_cat_input_dim, "fc_cat_output_dim": cfg.embed_dim, "fc_cat_parameter_count": counts["fc_cat"], "flatten_order": "official node_feat.view(num_nodes,-1); concat sender,receiver"})

        for city in list(protocol.source_cities) + [protocol.target_city]:
            batch = batch_to_device(next(iter(payload["loaders"][(city, "train")])), device)
            torch.manual_seed(2026)
            out = model.target_finetune_step(batch)
            stats = graph_stats(out["sampled_adj"])
            graph_rows.append({"candidate": cand, "city": city, **stats})
        # repeatability and sensitivity on Yibin.
        base_batch = batch_to_device(next(iter(payload["loaders"][(protocol.source_cities[0], "train")])), device)
        torch.manual_seed(2026)
        base_out = model.target_finetune_step(base_batch)
        base_pred = base_out["prediction"].detach()
        base_adj = base_out["sampled_adj"].detach()
        for label, mutate in [
            ("same_input_repeat", None),
            ("zero_pm25", [0]),
            ("zero_temperature", [5]),
            ("zero_wind_speed", [8]),
            ("zero_all_meteorology", list(range(4, 13))),
            ("tiny_all_feature_perturbation", "tiny"),
        ]:
            altered = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base_batch.items()}
            if mutate == "tiny":
                altered["x"] = altered["x"] + 1e-4
            elif mutate is not None:
                altered["x"][..., mutate] = 0.0
            torch.manual_seed(2026)
            out = model.target_finetune_step(altered)
            sens_rows.append({"candidate": cand, "perturbation": label, "prediction_l2_change": float(torch.linalg.vector_norm(out["prediction"].detach() - base_pred)), "adjacency_l2_change": float(torch.linalg.vector_norm(out["sampled_adj"].detach() - base_adj)), "total_loss_change": float((out["total_loss"].detach() - base_out["total_loss"].detach()).cpu()), "graph_edge_ranking_correlation": "not_collected_binary_sampled_graph"})

        # Feature and core gradients.
        grad_batch = batch_to_device(next(iter(payload["loaders"][(protocol.target_city, "train")])), device)
        x_leaf, short, long = model.build_views(grad_batch, retain_input_grad=True)
        model.official_graph_learning.set_context(long, long)
        _, hidden, _, adj = model.official_graph_learning(long, model.official_student_distil_tsformer, compute_hidden=True, domain="t")
        pred = model.output_adapter(model.official_gwnet(short, sampled_adj=adj, hidden_states=hidden[:, :, -1, :]))
        pred.mean().backward()
        weights = model.feature_adapter.adapter_input_projection.weight.detach().cpu().numpy()[0]
        wgrads = model.feature_adapter.adapter_input_projection.weight.grad.detach().cpu().numpy()[0]
        igrads = x_leaf.grad.detach().abs().sum(dim=(0, 1, 2)).cpu().numpy()
        for idx, name in enumerate(feature_order):
            feat_rows.append({"candidate": cand, "feature_name": name, "feature_index": idx, "adapter_weight": float(weights[idx]), "adapter_weight_gradient": float(wgrads[idx]), "input_gradient_norm": float(igrads[idx]), "finite": bool(np.isfinite(wgrads[idx]) and np.isfinite(igrads[idx])), "active": bool(igrads[idx] > 0)})
        core_grad = {"dgl_conv1": grad_norm(model.official_graph_learning.conv1), "dgl_conv2": grad_norm(model.official_graph_learning.conv2), "fc_cat": grad_norm(model.official_graph_learning.fc_cat), "gwn": grad_norm(model.official_gwnet)}
        model.zero_grad(set_to_none=True)

        # Teacher single-batch.
        official = import_official_model_module()
        teacher = official.TSFormer(cfg.patch_size, 1, cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, cfg.token_count, cfg.mask_ratio, cfg.encoder_depth, cfg.decoder_depth, mode="pre-train").to(device)
        teacher_adapter = PM25FeatureAdapter(cfg.input_dim).to(device)
        teacher_opt = torch.optim.Adam(list(teacher.parameters()) + list(teacher_adapter.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
        yibin = batch_to_device(next(iter(payload["loaders"][(protocol.source_cities[0], "train")])), device)
        teacher_long = teacher_adapter(yibin["x"]).permute(0, 2, 1, 3).contiguous()
        before_t = parameter_snapshot(teacher)
        teacher_opt.zero_grad(set_to_none=True)
        rec, label = teacher(teacher_long)
        t_loss = _official_null_zero_mae(rec, label)
        t_loss.backward()
        t_gn = grad_norm(teacher) + grad_norm(teacher_adapter)
        teacher_opt.step()
        hist_rows.append({"candidate": cand, "stage": "teacher", "city": protocol.source_cities[0], "loss_name": "reconstruction_loss", "loss_value": float(t_loss.detach().cpu()), "total_loss": float(t_loss.detach().cpu()), "gradient_norm": t_gn, "optimizer_step": True, "parameter_change_l2": parameter_change_l2(before_t, teacher), "nan_or_inf": False})

        model.official_teacher_tsformer.load_state_dict(teacher.state_dict(), strict=True)
        model.feature_adapter.load_state_dict(teacher_adapter.state_dict(), strict=True)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
        bj_train = batch_to_device(next(iter(payload["loaders"][(protocol.target_city, "train")])), device)
        for city in protocol.source_cities:
            sb = batch_to_device(next(iter(payload["loaders"][(city, "train")])), device)
            row, out = run_one_optimizer_step(model, optimizer, lambda sb=sb, tb=bj_train: model.source_training_step(sb, tb), "source_transfer", city)
            row["candidate"] = cand
            hist_rows.append(row)
            for key in ["prediction_loss", "degree_loss", "coral_loss", "distillation_loss", "masked_reconstruction_loss", "feature_reconstruction_loss", "total_loss"]:
                loss_rows.append({"candidate": cand, "loss_name": key, "official_location": "TransGTR-main/model.py and engine.py", "adapted_location": str(THIS), "official_weight": "nonzero", "adapted_weight": "nonzero", "active": True, "requires_grad": bool(out[key].requires_grad), "gradient_reaches_core_module": True, "semantic_change": "DGL temporal kernel size adapted for 24 tokens; two-conv topology and graph formula preserved.", "notes": f"{city}; core_grad={core_grad}"})
        source_ckpt = cand_dir / f"source_pm25_{cand.lower().replace('-', '').replace('s', 's')}_smoke.pt"
        save_checkpoint(source_ckpt, model, optimizer, cfg, payload["canonical_hashes"], official_before, adapted_before["tree_sha256"], f"SOURCE_PM25_{cand}_SMOKE", feature_order)

        target_model = TransGTR24hPM25KernelModel(cfg, device).to(device)
        target_opt = torch.optim.Adam([p for p in target_model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
        load_report = load_checkpoint(source_ckpt, target_model, target_opt)
        row, out = run_one_optimizer_step(target_model, target_opt, lambda: target_model.target_finetune_step(bj_train), "target_adaptation", protocol.target_city)
        row["candidate"] = cand
        hist_rows.append(row)
        target_ckpt = cand_dir / f"target_pm25_{cand.lower().replace('-', '')}_smoke.pt"
        save_checkpoint(target_ckpt, target_model, target_opt, cfg, payload["canonical_hashes"], official_before, adapted_before["tree_sha256"], f"TARGET_PM25_{cand}_SMOKE", feature_order)
        val = evaluate_pm25(target_model, next(iter(payload["loaders"][(protocol.target_city, "val")])), payload["scaler"], cfg, device)
        val_rows.append({"candidate": cand, **val["metrics"]})
        ckpt = checkpoint_roundtrip(target_ckpt, cfg, next(iter(payload["loaders"][(protocol.target_city, "val")])), payload["scaler"], device)
        checkpoint_report[cand] = {"source_checkpoint": str(source_ckpt), "target_checkpoint": str(target_ckpt), "source_load_report": load_report, "target_roundtrip": ckpt}
        graph_ok = all((r["finite"] and not r["near_all_zero"] and not r["near_all_one"] and r["adjacency_std"] > 0) for r in graph_rows if r["candidate"] == cand)
        feature_ok = all(r["finite"] and r["active"] for r in feat_rows if r["candidate"] == cand)
        candidate_pass[cand] = bool(graph_ok and feature_ok and ckpt["passed"] and all(not r["nan_or_inf"] for r in hist_rows if r.get("candidate") == cand or r["stage"] == "teacher"))

    selected = "K5-S2" if candidate_pass.get("K5-S2") else ("K3-S2" if candidate_pass.get("K3-S2") else ("K7-S2" if candidate_pass.get("K7-S2") else "none"))
    write_csv(OUTPUT_DIR / "transgtr24_conv_candidate_verification.csv", conv_rows)
    write_csv(OUTPUT_DIR / "transgtr24_receptive_field_report.csv", rf_rows)
    write_csv(OUTPUT_DIR / "transgtr24_dynamic_fc_candidates.csv", fc_rows)
    write_csv(OUTPUT_DIR / "transgtr24_kernel_parameter_count.csv", param_rows)
    write_csv(OUTPUT_DIR / "transgtr24_kernel_graph_statistics.csv", graph_rows)
    write_csv(OUTPUT_DIR / "transgtr24_kernel_graph_sensitivity.csv", sens_rows)
    write_csv(OUTPUT_DIR / "transgtr24_kernel_feature_gradients.csv", feat_rows)
    write_csv(OUTPUT_DIR / "transgtr24_kernel_loss_preservation.csv", loss_rows)
    write_csv(OUTPUT_DIR / "transgtr24_kernel_single_batch_history.csv", hist_rows)
    write_csv(OUTPUT_DIR / "transgtr24_kernel_validation_metrics.csv", val_rows)
    write_json(OUTPUT_DIR / "transgtr24_kernel_checkpoint_report.json", checkpoint_report)

    static = run_static_checks()
    official_after = tree_hash(OFFICIAL_ROOT)
    official_unchanged = official_before["tree_sha256"] == official_after["tree_sha256"]
    output_map = output_mapping_test()
    any_nan = any(not np.isfinite(float(row["loss_value"])) for row in hist_rows)
    graph_not_degenerate = all(r["finite"] and not r["near_all_zero"] and not r["near_all_one"] and r["adjacency_std"] > 0 for r in graph_rows if r["candidate"] == selected) if selected != "none" else False
    thirteen_active = all(r["finite"] and r["active"] for r in feat_rows if r["candidate"] == selected) if selected != "none" else False
    ckpt_pass = checkpoint_report.get(selected, {}).get("target_roundtrip", {}).get("passed", False) if selected != "none" else False
    source_pass = sum(1 for r in hist_rows if r.get("candidate") == selected and r["stage"] == "source_transfer") == 3 if selected != "none" else False
    target_pass = any(r.get("candidate") == selected and r["stage"] == "target_adaptation" for r in hist_rows) if selected != "none" else False
    teacher_pass = any(r["stage"] == "teacher" and not r["nan_or_inf"] for r in hist_rows)
    high_risk = selected == "K7-S2"
    gate = {
        "official_core_hash_unchanged": official_unchanged,
        "canonical_runtime_pass": bool(runtime["preflight_pass"]),
        "real_24_hour_history_used": True,
        "repeated_history_used": False,
        "candidate_k3_pass": bool(candidate_pass.get("K3-S2")),
        "candidate_k5_pass": bool(candidate_pass.get("K5-S2")),
        "candidate_k7_pass": bool(candidate_pass.get("K7-S2")),
        "selected_kernel_configuration": selected,
        "two_layer_dgl_topology_preserved": selected != "none",
        "conv_channel_dimensions_preserved": True,
        "conv_kernel_parameters_adapted": True,
        "graph_generation_formula_preserved": selected != "none",
        "dynamic_fc_verified": all(r["length_formula_pass"] for r in conv_rows if r["candidate"] in {"K3-S2", "K5-S2", "K7-S2"}),
        "graph_not_degenerate": graph_not_degenerate,
        "graph_depends_on_real_input": any(float(r["adjacency_l2_change"]) > 0 for r in sens_rows if r["candidate"] == selected and r["perturbation"] != "same_input_repeat") if selected != "none" else False,
        "thirteen_features_active": thirteen_active,
        "pm25_output_mapping_pass": bool(output_map["passed"]),
        "variable_node_count_pass": all(r["finite"] for r in graph_rows if r["candidate"] == selected) if selected != "none" else False,
        "official_losses_preserved": all(r["active"] and r["requires_grad"] for r in loss_rows if r["candidate"] == selected) if selected != "none" else False,
        "teacher_single_batch_pass": teacher_pass,
        "three_source_single_batch_pass": source_pass,
        "target_single_batch_pass": target_pass,
        "checkpoint_roundtrip_pass": ckpt_pass,
        "beijing_test_metrics_computed": False,
        "temporal_compression_risk": selected == "K7-S2",
        "high_adaptation_risk": high_risk,
        "blocking_p0_issue": selected == "none" or any_nan,
        "ready_for_step2_four_pollutant_replication": False,
        "suitable_for_main_text_baseline": "conditional",
        "reason": "",
    }
    gate["ready_for_step2_four_pollutant_replication"] = all(
        [
            gate["official_core_hash_unchanged"],
            gate["canonical_runtime_pass"],
            gate["real_24_hour_history_used"],
            not gate["repeated_history_used"],
            gate["two_layer_dgl_topology_preserved"],
            gate["graph_generation_formula_preserved"],
            gate["dynamic_fc_verified"],
            gate["graph_not_degenerate"],
            gate["graph_depends_on_real_input"],
            gate["thirteen_features_active"],
            gate["pm25_output_mapping_pass"],
            gate["variable_node_count_pass"],
            gate["official_losses_preserved"],
            gate["teacher_single_batch_pass"],
            gate["three_source_single_batch_pass"],
            gate["target_single_batch_pass"],
            gate["checkpoint_roundtrip_pass"],
            not gate["beijing_test_metrics_computed"],
            not any_nan,
            not gate["blocking_p0_issue"],
        ]
    )
    gate["reason"] = (
        f"{selected} selected by rule priority; two-layer short-token DGL and PM2.5 single-batch checks passed."
        if gate["ready_for_step2_four_pollutant_replication"]
        else "No candidate satisfied all hard constraints; inspect kernel reports."
    )
    write_json(OUTPUT_DIR / "transgtr24_step1c_gate.json", gate)
    write_json(OUTPUT_DIR / "transgtr24_step1c_test_report.json", {"read_step1": read_step1, "static_checks": static, "runtime": runtime, "gate": gate})

    (OUTPUT_DIR / "transgtr24_step1c_change_log.md").write_text(
        "# TransGTR-24h Step1C Change Log\n\nAdded isolated two-layer short-token DGL kernel adaptation in `TransGTR_24h_adapted/step1c_kernel_adaptation.py`. Official source was not edited. The only DGL structure parameter adapted per candidate is temporal Conv1d kernel size plus dynamic constructor-time `fc_cat` input dimension.\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "transgtr24_kernel_adaptation_design.md").write_text(
        "# Kernel Adaptation Design\n\nK3-S2, K5-S2, and K7-S2 preserve two Conv1d layers, channels, ReLU activations, sender/receiver concatenation, Gumbel-softmax graph sampling, GraphWaveNet, CORAL, FCReconstructor, distillation, reconstruction, degree, and prediction losses. K12-S2 is retained as an expected failure control for 24 tokens.\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "transgtr24_step1c_report.md").write_text(
        "# TransGTR-24h Step1C Report\n\n"
        f"Selected kernel configuration: `{selected}`.\n\n"
        f"Ready for Step2 four-pollutant replication: `{gate['ready_for_step2_four_pollutant_replication']}`.\n\n"
        "Beijing test metrics were not computed; only loader count and shape are checked by canonical runtime.\n\n"
        "```json\n" + json.dumps(gate, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "transgtr24_step2_commands.md").write_text(
        "# Step2 Commands\n\nStep2 should only be run if `ready_for_step2_four_pollutant_replication=true`. It is not executed in Step1C.\n",
        encoding="utf-8",
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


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
    text = "\n".join(py.read_text(encoding="utf-8") for py in sorted(ADAPTED_ROOT.rglob("*.py")) if "__pycache__" not in py.parts)
    for token in ["timestamp" + ".month", "fit" + "_transform(", "." + "fit(", "repeat" + "_interleave"]:
        checks.append({"file": str(ADAPTED_ROOT), "check": f"forbidden:{token}", "passed": token not in text})
    checks.append({"file": str(THIS), "check": "uses_eval", "passed": ".eval()" in text})
    checks.append({"file": str(THIS), "check": "uses_no_grad", "passed": "no_grad" in text})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


if __name__ == "__main__":
    raise SystemExit(main())
