from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn

from common.masks import masked_mae, masked_mse

from ..config.transgtr_airquality_config import TransGTRAirQualityConfig
from .conv_compat import patch_official_gwn_conv1d
from .feature_adapter import FeatureAdapter
from .official_import import import_official_model_module
from .output_adapter import OutputAdapter


NANOSECONDS_PER_HOUR = 3_600_000_000_000
NANOSECONDS_PER_DAY = 24 * NANOSECONDS_PER_HOUR


def _time_features_from_ns(timestamps_ns: torch.Tensor, node_count: int) -> torch.Tensor:
    ts = timestamps_ns.to(torch.long)
    hour_index = torch.div(ts, NANOSECONDS_PER_HOUR, rounding_mode="floor")
    day_index = torch.div(ts, NANOSECONDS_PER_DAY, rounding_mode="floor")
    tod = (hour_index % 24).to(torch.float32) / 24.0
    dow = ((day_index + 3) % 7).to(torch.float32)
    feats = torch.stack([tod, dow], dim=-1)
    return feats[:, None, :, :].expand(-1, node_count, -1, -1)


def _official_null_zero_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mask = ((target - 0.0).abs() > 1e-5).to(dtype=pred.dtype, device=pred.device)
    mask = mask / mask.mean().clamp_min(1e-8)
    loss = (pred - target).abs() * mask
    return torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss)).mean()


class CanonicalDiscreteGraphLearningV2(import_official_model_module().DiscreteGraphLearningV2):
    """Official DGL forward with canonical tensor-fed context instead of private pkl files."""

    def __init__(self, official_module, cfg: TransGTRAirQualityConfig, device: torch.device):
        nn.Module.__init__(self)
        self.device = device
        self.k = 10
        self.tsformer_type = "DistilFormer"
        self.input_seq_len = cfg.virtual_history_length
        self.num_nodes = {}
        self.train_length = {}
        self.num_nodes_s = 0
        self.num_nodes_t = 0
        self.train_length_s = 0
        self.train_length_t = 0
        self.sl_batch_s = None
        self.sl_batch_t = None
        self.embedding_dim = cfg.embed_dim
        self.conv1 = nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=12, stride=2)
        self.conv2 = nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=12, stride=2)
        self.fc_cat = nn.Linear(self.embedding_dim * 20, self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim, 2)

    def set_context(self, source_long: torch.Tensor, target_long: torch.Tensor) -> None:
        self.sl_batch_s = source_long.detach()
        self.sl_batch_t = target_long.detach()
        self.num_nodes_s = int(source_long.shape[2])
        self.num_nodes_t = int(target_long.shape[2])


class TransGTRAirQualityWrapper(nn.Module):
    def __init__(self, cfg: TransGTRAirQualityConfig, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.official = import_official_model_module()
        self.feature_adapter = FeatureAdapter(cfg.input_dim, 1)
        self.output_adapter = OutputAdapter(cfg.pre_len, cfg.pollutant_count, cfg.output_layout)
        self.official_teacher_tsformer = self.official.TSFormer(
            cfg.official_patch_size,
            1,
            cfg.embed_dim,
            cfg.num_heads,
            cfg.mlp_ratio,
            cfg.dropout,
            cfg.official_num_token,
            cfg.mask_ratio,
            cfg.encoder_depth,
            cfg.decoder_depth,
            mode="forecasting",
        )
        for parameter in self.official_teacher_tsformer.parameters():
            parameter.requires_grad_(False)
        self.official_student_distil_tsformer = self.official.DistilTSFormer(
            cfg.official_patch_size,
            1,
            cfg.embed_dim,
            cfg.num_heads,
            cfg.mlp_ratio,
            cfg.dropout,
            cfg.official_num_token,
            cfg.mask_ratio,
            cfg.encoder_depth,
            cfg.decoder_depth,
            mode="forecasting",
        )
        self.official_graph_learning = CanonicalDiscreteGraphLearningV2(self.official, cfg, device)
        self.official_gwnet = self.official.GraphWaveNet(
            supports=[],
            dropout=cfg.dropout,
            adaptadj=False,
            in_dim=1,
            out_dim=cfg.pre_len * cfg.pollutant_count,
            kernel_size=cfg.gwn_kernel_size,
            blocks=cfg.gwn_blocks,
            layers=cfg.gwn_layers,
        )
        self.gwn_conv1d_wrapped_count = patch_official_gwn_conv1d(self.official_gwnet)
        self.official_coral_loss = self.official.CORAL_loss()
        self.official_reconstructors = nn.ModuleList(
            [self.official.FCReconstructor(32, 32, 32) for _ in range(cfg.gwn_blocks * cfg.gwn_layers)]
        )

    def _build_views(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        x = batch["x"].to(self.device)
        projected = self.feature_adapter(x)
        b, n, t, _ = projected.shape
        if t != self.cfg.lag:
            raise RuntimeError(f"Expected lag={self.cfg.lag}, got {t}")
        short = projected.permute(0, 2, 1, 3).contiguous()
        time_features = _time_features_from_ns(batch["timestamps_history"].to(self.device), n).to(projected.device)
        distil_hourly = torch.cat([projected, time_features], dim=-1)
        long_node_major = torch.repeat_interleave(distil_hourly, self.cfg.virtual_repeat_factor, dim=2)
        if long_node_major.shape[2] != self.cfg.virtual_history_length:
            raise RuntimeError(f"Virtual history length mismatch: {long_node_major.shape}")
        long_time_major = long_node_major.permute(0, 2, 1, 3).contiguous()
        return short, long_time_major

    def set_graph_context(self, source_batch: dict[str, Any], target_batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        source_short, source_long = self._build_views(source_batch)
        target_short, target_long = self._build_views(target_batch)
        self.official_graph_learning.set_context(source_long, target_long)
        return source_short, source_long, target_short, target_long

    def _prediction_loss(self, pred: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
        y = batch["y"].to(self.device)
        mask = batch["y_target_mask"].to(self.device)
        return masked_mse(pred, y, mask)

    def _distillation_loss(self, source_long: torch.Tensor, target_long: torch.Tensor) -> torch.Tensor:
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

    def _masked_reconstruction_loss(self, target_long: torch.Tensor) -> torch.Tensor:
        old_mode = self.official_student_distil_tsformer.mode
        self.official_student_distil_tsformer.mode = "pre-train"
        reconstructed, label = self.official_student_distil_tsformer(target_long, mask=True)
        self.official_student_distil_tsformer.mode = old_mode
        return _official_null_zero_mae(reconstructed, label)

    def _coral_and_reconstruction_loss(self, st_s, st_t, t_s, t_t) -> tuple[torch.Tensor, torch.Tensor]:
        coral = torch.zeros((), device=self.device)
        recons_total = torch.zeros((), device=self.device)
        for st_s_, st_t_, t_s_, t_t_, recons in zip(st_s, st_t, t_s, t_t, self.official_reconstructors):
            n_s = st_s_.shape[2]
            n_t = st_t_.shape[2]
            take_s = min(16, n_s)
            take_t = min(16, n_t)
            s_idx = torch.arange(take_s, device=self.device)
            t_idx = torch.arange(take_t, device=self.device)
            sampled_st_s = (st_s_ - recons(t_s_))[:, :, s_idx, -1].transpose(1, 2).reshape(-1, st_s_.shape[1])
            sampled_st_t = (st_t_ - recons(t_t_))[:, :, t_idx, -1].transpose(1, 2).reshape(-1, st_t_.shape[1])
            coral = coral + self.official_coral_loss(sampled_st_s, sampled_st_t)
            recons_total = recons_total + (recons(t_s_) - st_s_).pow(2).mean() + (recons(t_t_) - st_t_).pow(2).mean()
        return coral, recons_total

    def source_training_step(self, source_batch: dict[str, Any], target_batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        source_short, source_long, target_short, target_long = self.set_graph_context(source_batch, target_batch)
        _, _, _, sampled_adj_s = self.official_graph_learning(source_long, tsformer=self.official_student_distil_tsformer, compute_hidden=False, domain="s")
        raw_s, tonly_s, st_s = self.official_gwnet(source_short, sampled_adj=sampled_adj_s, return_st=True)
        pred_s = self.output_adapter(raw_s)
        pred_loss = self._prediction_loss(pred_s, source_batch)

        _, _, _, sampled_adj_t = self.official_graph_learning(target_long, tsformer=self.official_student_distil_tsformer, compute_hidden=False, domain="t")
        _, tonly_t, st_t = self.official_gwnet(target_short, sampled_adj=sampled_adj_t, return_st=True)
        coral_loss, recons_loss = self._coral_and_reconstruction_loss(st_s, st_t, tonly_s, tonly_t)
        degree_loss = sampled_adj_s.mean().pow(2)
        distill_loss = self._distillation_loss(source_long, target_long)
        masked_reconstruction_loss = self._masked_reconstruction_loss(target_long)
        total = (
            pred_loss
            + self.cfg.degree_reg * degree_loss
            + self.cfg.coral_reg * coral_loss
            + self.cfg.distill_reg * distill_loss
            + self.cfg.reconstruction_reg * (recons_loss + masked_reconstruction_loss)
        )
        return {
            "prediction": pred_s,
            "total_loss": total,
            "prediction_loss": pred_loss,
            "degree_loss": degree_loss,
            "coral_loss": coral_loss,
            "distillation_loss": distill_loss,
            "masked_reconstruction_loss": masked_reconstruction_loss,
            "feature_reconstruction_loss": recons_loss,
            "sampled_adj": sampled_adj_s,
        }

    def target_finetune_step(self, target_batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        target_short, target_long = self._build_views(target_batch)
        self.official_graph_learning.set_context(target_long, target_long)
        _, hidden, _, sampled_adj = self.official_graph_learning(target_long, tsformer=self.official_student_distil_tsformer, compute_hidden=True, domain="t")
        raw = self.official_gwnet(target_short, sampled_adj=sampled_adj, hidden_states=hidden[:, :, -1, :])
        pred = self.output_adapter(raw)
        pred_loss = self._prediction_loss(pred, target_batch)
        degree_loss = sampled_adj.mean().pow(2)
        total = pred_loss + self.cfg.degree_reg * degree_loss
        return {"prediction": pred, "total_loss": total, "prediction_loss": pred_loss, "degree_loss": degree_loss, "sampled_adj": sampled_adj}

    @torch.no_grad()
    def predict(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        was_training = self.training
        self.eval()
        out = self.target_finetune_step(batch)
        if was_training:
            self.train()
        return out

    def metadata(self) -> dict[str, Any]:
        official_param = 0
        adapter_param = 0
        for name, p in self.named_parameters():
            if name.startswith(("feature_adapter", "output_adapter")):
                adapter_param += p.numel()
            else:
                official_param += p.numel()
        total = official_param + adapter_param
        return {
            "config": asdict(self.cfg),
            "official_parameter_count": official_param,
            "adapter_parameter_count": adapter_param,
            "official_parameter_ratio": official_param / max(total, 1),
            "gwn_conv1d_wrapped_count": self.gwn_conv1d_wrapped_count,
            "official_classes": {
                "TSFormer": "model.TSFormer",
                "DistilTSFormer": "model.DistilTSFormer",
                "DiscreteGraphLearningV2": "model.DiscreteGraphLearningV2",
                "GraphWaveNet": "model.GraphWaveNet",
                "CORAL_loss": "model.CORAL_loss",
                "FCReconstructor": "model.FCReconstructor",
            },
        }
