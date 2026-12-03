from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from Airformer.core.data_protocol import AirFormerProtocol
from Airformer.preprocess.build_city_artifacts import build_city_artifacts
from Airformer.preprocess.station_alignment import validate_city_station_alignment
from common.canonical_protocol import (
    canonical_window_starts,
    load_mainmodel_manifest,
    load_mainmodel_scaler,
)


@dataclass(frozen=True)
class AirFormerCityMetadata:
    city: str
    data_file: str
    station_file: str
    num_nodes: int
    station_order_hash: str
    coordinate_hash: str


class SourceGlobalScaler:
    def __init__(self, mean, std, fill_values=None):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.std = np.where(self.std < 1e-6, 1.0, self.std).astype(np.float32)
        self.fill_values = np.asarray(fill_values if fill_values is not None else mean, dtype=np.float32)

    def transform_continuous(self, values):
        return (values - self.mean) / self.std

    def inverse_pollutants(self, values):
        mean = self.mean[:4].reshape((1,) * (values.ndim - 2) + (4, 1))
        std = self.std[:4].reshape((1,) * (values.ndim - 2) + (4, 1))
        return values * std + mean

    def state_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "fill_values": self.fill_values.tolist()}


def inverse_pollutants_tensor(tensor: torch.Tensor, scaler, pollutant_count: int = 4, variable_dim: int = 2) -> torch.Tensor:
    mean = torch.as_tensor(scaler.mean[:pollutant_count], device=tensor.device, dtype=tensor.dtype)
    std = torch.as_tensor(scaler.std[:pollutant_count], device=tensor.device, dtype=tensor.dtype)
    shape = [1] * tensor.ndim
    shape[variable_dim] = pollutant_count
    return tensor * std.view(*shape) + mean.view(*shape)


def load_city_metadata(city_name, protocol=None):
    protocol = protocol or AirFormerProtocol()
    report = validate_city_station_alignment(city_name, protocol)
    return AirFormerCityMetadata(
        city=report["city"],
        data_file=report["data_file"],
        station_file=report["station_file"],
        num_nodes=report["num_nodes"],
        station_order_hash=report["station_order_hash"],
        coordinate_hash=report["coordinate_hash"],
    )


def ensure_city_artifacts(city_name, protocol=None, dartboard="50_200", weather_category_mode="constant_available_unknown", timestamp_semantics="local", force_rebuild=False):
    protocol = protocol or AirFormerProtocol()
    root = Path(__file__).resolve().parents[1] / "cache" / "airformer_artifacts"
    city_dir = root / city_name
    required = [
        "continuous_data.npy",
        "continuous_observation_mask.npy",
        "pollutant_target_mask.npy",
        "official_raw_input.npy",
        "timestamps.npy",
        "normalized_local_timestamps.npy",
        "assignment.npy",
        "mask.npy",
    ]
    if force_rebuild or not all((city_dir / name).exists() for name in required):
        build_city_artifacts(
            city_name,
            output_root=root,
            protocol=protocol,
            dartboard=dartboard,
            weather_category_mode=weather_category_mode,
            timestamp_semantics=timestamp_semantics,
        )
    return city_dir


def load_city_arrays(city_name, protocol=None, dartboard="50_200", weather_category_mode="constant_available_unknown", timestamp_semantics="local", force_rebuild=False):
    city_dir = ensure_city_artifacts(city_name, protocol, dartboard, weather_category_mode, timestamp_semantics, force_rebuild)
    continuous = np.load(city_dir / "continuous_data.npy").astype(np.float32)
    return {
        "city": city_name,
        "artifact_dir": city_dir,
        "continuous": continuous,
        "observation_mask": np.load(city_dir / "continuous_observation_mask.npy").astype(np.float32),
        "pollutant_target_mask": np.load(city_dir / "pollutant_target_mask.npy").astype(np.float32),
        "official_raw": np.load(city_dir / "official_raw_input.npy").astype(np.float32),
        "timestamps": np.load(city_dir / "timestamps.npy", allow_pickle=False),
        "local_timestamps": np.load(city_dir / "normalized_local_timestamps.npy", allow_pickle=False),
        "station_mask": np.ones(continuous.shape[1], dtype=np.float32),
        "station_order": json.loads((city_dir / "station_order.json").read_text(encoding="utf-8")),
    }


def month_mask(timestamps, months):
    months = set(int(m) for m in months)
    datetime = timestamps.astype("datetime64[M]").astype(object)
    return np.array([ts.month in months for ts in datetime], dtype=bool)


def _months_for_range(values):
    return np.array([v.astype("datetime64[M]").astype(object).month for v in values], dtype=np.int64)


def _is_hourly_contiguous(values):
    hours = values.astype("datetime64[h]")
    return bool(np.all(np.diff(hours) == np.timedelta64(1, "h")))


def window_start_indices(timestamps, lag, pre_len, months, allow_history_cross_split=False):
    ts = np.asarray(timestamps)
    starts = []
    removed_split = 0
    removed_gap = 0
    months = set(int(m) for m in months)
    for start in range(0, len(ts) - lag - pre_len + 1):
        hist = ts[start:start + lag]
        fut = ts[start + lag:start + lag + pre_len]
        full = ts[start:start + lag + pre_len]
        if not _is_hourly_contiguous(full):
            removed_gap += 1
            continue
        future_ok = all(month in months for month in _months_for_range(fut))
        history_ok = allow_history_cross_split or all(month in months for month in _months_for_range(hist))
        if future_ok and history_ok:
            starts.append(start)
        else:
            removed_split += 1
    stats = {
        "num_windows_kept": int(len(starts)),
        "num_windows_removed_split_crossing": int(removed_split),
        "num_windows_removed_time_gap": int(removed_gap),
    }
    return np.asarray(starts, dtype=np.int64), stats


def fit_source_global_scaler(city_arrays, protocol):
    canonical = load_mainmodel_scaler()
    return SourceGlobalScaler(canonical.mean, canonical.std, fill_values=canonical.fill_values)


def fit_target_train_scaler(city_arrays, protocol):
    manifest = load_mainmodel_manifest()
    split = manifest["cities"][city_arrays["city"]]["splits"]["target_train"]
    rows = [int(x) for x in split["row_indices"]]
    if not rows:
        raise RuntimeError(f"Empty target_train split for city={city_arrays['city']}")
    train = city_arrays["continuous"][rows[0] : rows[-1] + 1]
    mean = np.nanmean(train, axis=(0, 1)).astype(np.float32)
    std = np.nanstd(train, axis=(0, 1)).astype(np.float32)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    std = np.where(np.isfinite(std) & (std >= 1e-6), std, 1.0).astype(np.float32)
    return SourceGlobalScaler(mean, std, fill_values=mean)


def normalized_official_raw(official_raw, scaler):
    out = official_raw.copy()
    continuous = np.concatenate([official_raw[..., :11], official_raw[..., 15:]], axis=-1)
    continuous = np.where(np.isfinite(continuous), continuous, scaler.fill_values)
    transformed = scaler.transform_continuous(continuous)
    out[..., :11] = transformed[..., :11]
    uv = transformed[..., 11:]
    out[..., 15:] = uv
    return out.astype(np.float32)


class AirFormerWindowDataset(Dataset):
    def __init__(self, city_arrays, scaler, split, protocol, allow_history_cross_split=False):
        self.city = city_arrays["city"]
        self.artifact_dir = city_arrays["artifact_dir"]
        self.timestamps = city_arrays["timestamps"]
        self.lag = protocol.lag
        self.pre_len = protocol.pre_len
        self.indices = np.asarray(
            canonical_window_starts(self.city, split, self.city == "\u5317\u4eac"),
            dtype=np.int64,
        )
        self.window_stats = {
            "source": "canonical_mainmodel_split_manifest",
            "num_windows_kept": int(len(self.indices)),
            "num_windows_removed_split_crossing": "precomputed_in_manifest",
            "num_windows_removed_time_gap": "precomputed_in_manifest",
        }
        self.official_raw = normalized_official_raw(city_arrays["official_raw"], scaler)
        filled = np.where(np.isfinite(city_arrays["continuous"]), city_arrays["continuous"], scaler.fill_values)
        self.continuous = scaler.transform_continuous(filled).astype(np.float32)
        self.observation_mask = city_arrays["observation_mask"].astype(np.float32)
        self.pollutant_target_mask = city_arrays["pollutant_target_mask"].astype(np.float32)
        self.station_mask = city_arrays["station_mask"].astype(np.float32)
        self.local_timestamps = city_arrays["local_timestamps"]

    def __len__(self):
        return int(len(self.indices))

    def __getitem__(self, item):
        start = int(self.indices[item])
        hist = slice(start, start + self.lag)
        fut = slice(start + self.lag, start + self.lag + self.pre_len)
        target = self.continuous[fut, :, :4].transpose(1, 2, 0).copy()
        target_mask = self.pollutant_target_mask[fut].transpose(1, 2, 0).copy()
        hist_mask = self.observation_mask[hist, :, :4].copy()
        return {
            "city_name": self.city,
            "official_raw_input": torch.from_numpy(self.official_raw[hist].copy()),
            "target": torch.from_numpy(target),
            "target_mask": torch.from_numpy(target_mask),
            "history_input": torch.from_numpy(self.official_raw[hist].copy()),
            "history_observation_mask": torch.from_numpy(hist_mask),
            "station_mask": torch.from_numpy(self.station_mask.copy()),
            "raw_future_timestamps": [str(value) for value in self.timestamps[fut].astype("datetime64[ns]")],
            "local_future_timestamps": [str(value) for value in self.local_timestamps[fut].astype("datetime64[ns]")],
        }


def make_loader(dataset, batch_size, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
