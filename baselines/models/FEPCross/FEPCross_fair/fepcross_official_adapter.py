from __future__ import annotations

from pathlib import Path
import importlib.util
import sys
import types
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


if importlib.util.find_spec("torch_geometric") is None:
    torch_geometric = types.ModuleType("torch_geometric")
    torch_geometric_nn = types.ModuleType("torch_geometric.nn")

    class _UnusedOfficialSGConv(nn.Module):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()

        def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise RuntimeError("The unused official SGConv branch was unexpectedly invoked.")

    torch_geometric_nn.SGConv = _UnusedOfficialSGConv
    torch_geometric.nn = torch_geometric_nn
    sys.modules["torch_geometric"] = torch_geometric
    sys.modules["torch_geometric.nn"] = torch_geometric_nn

# combined_model.py imports the official metric/data utility module with `*`,
# although none of those symbols participate in FEPCross_combined.forward.
# Avoid requiring scikit-learn solely for that dead import.
if importlib.util.find_spec("sklearn") is None and "utils" not in sys.modules:
    sys.modules["utils"] = types.ModuleType("utils")

from FEPCross.adapted.model_runtime import (
    OfficialCombined,
    OfficialFEPCross,
    source_sha256,
    suppress_official_np_save,
    wrap_gwn_conv1d,
)
from FEPCross.adapted.transfer_runtime import freeze_momentum_update


OFFICIAL_ROOT = _repo_root() / "models" / "FEPCross" / "_official" / "FEPCross"


def _normalized_component(loss: torch.Tensor) -> torch.Tensor:
    """Match the official loss/loss.item() gradient normalization safely."""
    denominator = loss.detach()
    denominator = torch.where(
        denominator.abs() < 1e-8,
        torch.ones_like(denominator),
        denominator,
    )
    return loss / denominator


def official_contrastive_loss_device_safe(
    x1: torch.Tensor,
    x2: torch.Tensor,
    tau: float = 0.1,
) -> torch.Tensor:
    """Device-safe equivalent of official Contrastive_loss_exp(contrastive_m=False)."""
    n = x1.shape[1]
    dtype = x1.dtype
    device = x1.device
    eye = torch.eye(n, device=device, dtype=dtype)

    # The official code randomly keeps roughly 10% of off-diagonal pairs as negatives.
    sampled = torch.sign(torch.rand(n, n, device=device, dtype=dtype) - 0.1) + 1.0 + eye
    sampled = torch.where(sampled > 0, torch.ones_like(sampled), sampled)
    negative = 1.0 - sampled

    def one_batch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        similarity = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(-1, -2)
        distance = torch.exp(similarity / tau)
        positive_sum = (eye * distance).sum(dim=1).clamp_min(1e-8)
        negative_sum = (negative * distance).sum(dim=1).clamp_min(1e-8)
        return -torch.log(positive_sum / negative_sum).sum()

    if x1.ndim == 3:
        return torch.stack([one_batch(x1[i], x2[i]) for i in range(x1.shape[0])]).mean()
    return one_batch(x1, x2)


class FEPCrossOfficialFair(nn.Module):
    """Thin canonical-data adapter around the unmodified official FEPCross modules."""

    def __init__(
        self,
        horizon: int = 24,
        patch_size: int = 1,
        mask_ratio: float = 0.75,
        momentum_ratio: float = 0.9,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if horizon != 24 or patch_size != 1:
            raise ValueError("Canonical FEPCross requires lag=24, horizon=24, patch_size=1 (24 official patches).")

        self.horizon = int(horizon)
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.momentum_ratio = float(momentum_ratio)
        self.device_obj = torch.device(device)
        cfg = {
            "patch_size": self.patch_size,
            "in_channel": 1,
            "out_channel": 128,
            "dropout": 0.1,
            "mask_size": 24,
            "mask_ratio": self.mask_ratio,
            "L": 2,
            "Gconv": True,
            "Contrastive": True,
        }
        self.official_encoder = OfficialFEPCross(cfg, device=self.device_obj, mode="Pretrain")
        self.official_combined: nn.Module | None = None
        self.register_buffer("momentum_graph", torch.empty(0), persistent=True)
        self.gwn_conv1d_wrapped_count = 0
        self.monitor: dict[str, int] = {
            "pretrain_calls": 0,
            "forecast_calls": 0,
            "singleton_batch_compat_calls": 0,
            "future_meteorology_reads": 0,
            "future_pollutant_reads": 0,
        }
        self.protocol_flags: dict[str, Any] = {
            "official_core": "FEPCross + FEPCross_combined + BatchA_patch_gwnet",
            "official_source_modified": False,
            "pollutant_wise_univariate": True,
            "historical_pollutant_only": True,
            "future_meteorology_supported_by_official_model": False,
            "future_meteorology_used": False,
            "future_pollutant_truth_used": False,
            "official_recent_history_branch": 12,
            "canonical_history_hours": 24,
            "canonical_forecast_hours": 24,
            "adapted_layer": "official Linear(384,12) -> Linear(384,24)",
            "position_semantics": "canonical timestamps -> official hour-of-week index",
            "singleton_batch_compatibility": "duplicate B=1 before official squeeze, return first prediction",
        }
        self.official_source_hashes = {
            "FEPCross": source_sha256(OfficialFEPCross),
            "FEPCross_combined": source_sha256(OfficialCombined),
        }

    @staticmethod
    def _position_from_timestamps(
        timestamps_history: torch.Tensor | None,
        batch_size: int,
        num_nodes: int,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if timestamps_history is None:
            hour_of_week = torch.arange(length, device=device, dtype=torch.long).view(1, length)
            hour_of_week = hour_of_week.expand(batch_size, length)
        else:
            timestamps = timestamps_history.to(device=device, dtype=torch.long)
            if timestamps.ndim == 1:
                timestamps = timestamps.unsqueeze(0)
            if tuple(timestamps.shape) != (batch_size, length):
                raise RuntimeError(
                    f"timestamps_history must be [B,T]={batch_size,length}, got {tuple(timestamps.shape)}"
                )
            unix_hours = torch.div(timestamps, 3_600_000_000_000, rounding_mode="floor")
            # 1970-01-01 was Thursday, i.e. Monday-based day index 3.
            hour_of_week = torch.remainder(unix_hours + 72, 168)
        official_position = hour_of_week.to(dtype=dtype) * 12.0
        return official_position[:, None, :].expand(batch_size, num_nodes, length)

    def _series_views(
        self,
        x: torch.Tensor,
        timestamps_history: torch.Tensor | None,
        augment_amplitude: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[-1] != 1 or x.shape[2] != 24:
            raise RuntimeError(f"FEPCross expects [B,N,24,1], got {tuple(x.shape)}")
        scalar = x[..., 0]
        spectrum = torch.fft.fft(scalar, dim=-1)
        amplitude = torch.abs(spectrum)
        phase = torch.angle(spectrum)
        if augment_amplitude:
            amplitude = amplitude[:, torch.randperm(x.shape[1], device=x.device), :]
        position = self._position_from_timestamps(
            timestamps_history,
            x.shape[0],
            x.shape[1],
            x.shape[2],
            x.device,
            x.dtype,
        )
        return (
            torch.stack([scalar, position], dim=2).contiguous(),
            torch.stack([amplitude, position], dim=2).contiguous(),
            torch.stack([phase, position], dim=2).contiguous(),
        )

    def pretrain_forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        timestamps_history: torch.Tensor | None,
        include_augmented: bool = True,
    ) -> dict[str, torch.Tensor]:
        self.monitor["pretrain_calls"] += 1
        self.official_encoder.mode = "Pretrain"
        time_x, amplitude_x, phase_x = self._series_views(x, timestamps_history)
        with suppress_official_np_save():
            raw = self.official_encoder([time_x, amplitude_x, phase_x], adjacency)
            if include_augmented:
                amplitude_augmented = self._series_views(
                    x, timestamps_history, augment_amplitude=True
                )[1]
                raw_augmented = self.official_encoder(
                    [time_x, amplitude_augmented, phase_x], adjacency
                )
                augmented_embedding = raw_augmented[-1]
            else:
                augmented_embedding = raw[-1]
        return {
            "time_reconstruction": raw[0],
            "time_target": raw[1],
            "amplitude_reconstruction": raw[2],
            "amplitude_target": raw[3],
            "phase_reconstruction": raw[4],
            "phase_target": raw[5],
            "embedding": raw[-1],
            "augmented_embedding": augmented_embedding,
        }

    def pretrain_losses(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        timestamps_history: torch.Tensor | None,
        include_contrastive: bool = True,
    ) -> dict[str, torch.Tensor]:
        output = self.pretrain_forward(x, adjacency, timestamps_history)
        time_loss = F.mse_loss(output["time_reconstruction"], output["time_target"])
        amplitude_loss = F.mse_loss(output["amplitude_reconstruction"], output["amplitude_target"])
        phase_loss = F.mse_loss(output["phase_reconstruction"], output["phase_target"])
        if include_contrastive:
            contrastive = official_contrastive_loss_device_safe(
                output["embedding"], output["augmented_embedding"]
            )
            total = (
                _normalized_component(time_loss)
                + _normalized_component(amplitude_loss)
                + _normalized_component(phase_loss)
                + _normalized_component(contrastive)
            )
        else:
            contrastive = time_loss.new_zeros(())
            total = time_loss + amplitude_loss + phase_loss
        return {
            "total": total,
            "time": time_loss,
            "amplitude": amplitude_loss,
            "phase": phase_loss,
            "contrastive": contrastive,
        }

    def ensure_forecaster(
        self,
        num_nodes: int,
        device: torch.device,
        encoder_trainable: bool = False,
    ) -> None:
        if self.official_combined is not None:
            if self.official_combined.N != num_nodes:
                raise RuntimeError("A FEPCross target forecaster cannot change node count after initialization.")
            return
        self.official_encoder.mode = "Finetune"
        args = type("Args", (), {"momentum_ratio": self.momentum_ratio})()
        combined = OfficialCombined(
            [self.official_encoder],
            device,
            model_args=None,
            args=args,
            encoders_trainable=encoder_trainable,
            generate_A=True,
            baseline=False,
            N=num_nodes,
        )
        combined.STmodel.fc = nn.Linear(384, self.horizon).to(device)
        self.gwn_conv1d_wrapped_count = wrap_gwn_conv1d(combined.STmodel.STmodel)
        self.official_combined = combined.to(device)

    def load_fair_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        saved_graph = state_dict.get("momentum_graph")
        if saved_graph is not None and self.momentum_graph.shape != saved_graph.shape:
            self.momentum_graph = saved_graph.detach().clone().to(self.device_obj)
        self.load_state_dict(state_dict)

    def forward_target(
        self,
        batch: dict[str, Any],
        adjacency: torch.Tensor,
        update_momentum: bool,
    ) -> torch.Tensor:
        if self.official_combined is None:
            raise RuntimeError("Call ensure_forecaster() before target forecasting.")
        self.monitor["forecast_calls"] += 1
        x = batch["x"]
        timestamps = batch.get("timestamps_history")
        original_batch_size = x.shape[0]
        if original_batch_size == 1:
            # Official combined_model.py uses torch.squeeze(en_t), which removes
            # the batch axis for B=1. Duplicate only the runtime batch and keep
            # the first prediction so every canonical validation/test window is retained.
            self.monitor["singleton_batch_compat_calls"] += 1
            x = torch.cat([x, x], dim=0)
            if timestamps is not None:
                timestamps = torch.cat([timestamps, timestamps], dim=0)
        time_x, amplitude_x, phase_x = self._series_views(x, timestamps)
        scalar = x[..., 0]
        recent_history = scalar[:, :, -12:].unsqueeze(-1)
        official_adj = adjacency.to(device=x.device, dtype=x.dtype).unsqueeze(0).contiguous()
        means = scalar.new_zeros(1)
        stds = scalar.new_ones(1)

        if not update_momentum and self.momentum_graph.numel():
            graph = self.momentum_graph.to(device=x.device, dtype=x.dtype)
            self.official_combined.momentum_A = graph.unsqueeze(0).expand(x.shape[0], -1, -1).contiguous()
        with suppress_official_np_save(), freeze_momentum_update(
            self.official_combined, enabled=not update_momentum
        ):
            prediction = self.official_combined(
                amplitude_x,
                time_x,
                phase_x,
                scalar.unsqueeze(1),
                recent_history,
                [official_adj, official_adj.transpose(1, 2)],
                means=means,
                stds=stds,
                train=update_momentum,
            )
        if update_momentum and self.official_combined.momentum_A is not None:
            self.momentum_graph = self.official_combined.momentum_A.detach().mean(dim=0).clone()
        prediction = prediction.reshape(x.shape[0], x.shape[1], self.horizon, 1)
        return prediction[:original_batch_size]
