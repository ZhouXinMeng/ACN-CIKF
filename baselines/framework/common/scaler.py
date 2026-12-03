from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SourceGlobalScaler:
    mean: np.ndarray
    std: np.ndarray
    fill_values: np.ndarray

    def transform_array(self, values: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(values), values, self.fill_values.reshape(1, 1, -1))
        return (filled - self.mean.reshape(1, 1, -1)) / self.std.reshape(1, 1, -1)

    def inverse_pollutants_tensor(self, tensor: torch.Tensor, variable_dim: int = -1, pollutant_count: int = 4) -> torch.Tensor:
        mean = torch.as_tensor(self.mean[:pollutant_count], dtype=tensor.dtype, device=tensor.device)
        std = torch.as_tensor(self.std[:pollutant_count], dtype=tensor.dtype, device=tensor.device)
        shape = [1] * tensor.ndim
        shape[variable_dim % tensor.ndim] = pollutant_count
        return tensor * std.view(*shape) + mean.view(*shape)

    def state_dict(self) -> dict:
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
            "fill_values": self.fill_values.astype(float).tolist(),
            "hash": self.hash(),
        }

    def hash(self) -> str:
        h = hashlib.sha256()
        h.update(np.asarray(self.mean, dtype=np.float64).tobytes())
        h.update(np.asarray(self.std, dtype=np.float64).tobytes())
        h.update(np.asarray(self.fill_values, dtype=np.float64).tobytes())
        return h.hexdigest()


def fit_source_global_scaler(city_arrays: dict[str, dict], train_months: tuple[int, ...]) -> SourceGlobalScaler:
    chunks = []
    for arrays in city_arrays.values():
        timestamps = arrays["timestamps"]
        values = arrays["values"]
        obs = arrays["observation_mask"]
        months = np.array([ts.astype("datetime64[M]").astype(object).month for ts in timestamps])
        idx = np.isin(months, list(train_months))
        train_values = values[idx]
        train_obs = obs[idx]
        masked = np.where(train_obs > 0, train_values, np.nan)
        chunks.append(masked.reshape(-1, values.shape[-1]))
    merged = np.concatenate(chunks, axis=0)
    mean = np.nanmean(merged, axis=0).astype(np.float32)
    std = np.nanstd(merged, axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    fill = mean.copy()
    return SourceGlobalScaler(mean=mean, std=std, fill_values=fill)

