from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.std[self.std == 0] = 1e-5

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean


def read_table(path):
    path = str(path)
    lower = path.lower()
    if lower.endswith(".csv"):
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="gbk")
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported table file: {path}")


def build_calendar_month_split_indices(times, train_start_month, train_months, val_months, test_months):
    times = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    if times.empty:
        raise ValueError("Empty timestamp array.")
    if not times.is_monotonic_increasing:
        raise ValueError("Timestamps are not sorted.")

    periods = times.dt.to_period("M")
    unique_periods = pd.Index(periods.drop_duplicates().tolist())

    start_pos = int(train_start_month) - 1
    end_pos = start_pos + int(train_months) + int(val_months) + int(test_months)
    if start_pos < 0 or end_pos > len(unique_periods):
        raise ValueError(
            f"Requested month range [{start_pos + 1}, {end_pos}] but only "
            f"{len(unique_periods)} months exist: {list(map(str, unique_periods))}"
        )

    train_periods = unique_periods[start_pos:start_pos + int(train_months)]
    val_periods = unique_periods[start_pos + int(train_months):start_pos + int(train_months) + int(val_months)]
    test_periods = unique_periods[start_pos + int(train_months) + int(val_months):end_pos]

    def period_range(selected):
        mask = periods.isin(selected)
        idx = np.flatnonzero(mask.values)
        if idx.size == 0:
            raise ValueError(f"No timestamps found for periods {list(map(str, selected))}")
        return int(idx[0]), int(idx[-1] + 1)

    train_start, train_end = period_range(train_periods)
    val_start, val_end = period_range(val_periods)
    test_start, test_end = period_range(test_periods)

    labels = {
        "train": f"{train_periods[0]}~{train_periods[-1]}" if len(train_periods) > 1 else str(train_periods[0]),
        "val": f"{val_periods[0]}~{val_periods[-1]}" if len(val_periods) > 1 else str(val_periods[0]),
        "test": f"{test_periods[0]}~{test_periods[-1]}" if len(test_periods) > 1 else str(test_periods[0]),
        "all_months": ",".join(map(str, unique_periods)),
    }
    return {
        "train_start": train_start,
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "test_start": test_start,
        "test_end": test_end,
    }, labels


def load_beijing_tensor(data_file, station_file, features):
    data_file = Path(data_file)
    station_file = Path(station_file)

    data = read_table(data_file)
    station_info = read_table(station_file)
    if "utc_time" not in data.columns:
        raise KeyError(f"{data_file} missing utc_time column")
    if "stationId" not in data.columns:
        raise KeyError(f"{data_file} missing stationId column")
    missing = [col for col in features if col not in data.columns]
    if missing:
        raise KeyError(f"{data_file} missing feature columns: {missing}")

    data["utc_time"] = pd.to_datetime(data["utc_time"])
    station_col = "stationId" if "stationId" in station_info.columns else station_info.columns[0]
    station_order = station_info[station_col].astype(str).str.strip().tolist()

    frames = []
    base_times = None
    for station in station_order:
        frame = data[data["stationId"].astype(str).str.strip() == station].copy()
        if frame.empty:
            continue
        frame = frame.sort_values("utc_time").reset_index(drop=True)
        frame[features] = frame[features].ffill().bfill()
        current_times = pd.to_datetime(frame["utc_time"])
        if base_times is None:
            base_times = current_times
        elif len(current_times) != len(base_times) or not np.array_equal(current_times.values, base_times.values):
            raise ValueError(f"Station {station} timestamps do not align with the first station.")
        frames.append(frame)

    if not frames:
        raise ValueError("No station data matched station metadata.")

    values = np.stack([frame[features].values.astype(np.float32) for frame in frames], axis=1)
    mask = np.ones(len(frames), dtype=np.float32)
    return values, mask, base_times, station_order[:len(frames)]


class BeijingOnlyDataset(Dataset):
    def __init__(self, data, mask, graph_data, split_indices, mode, lag, pre_len, var_dim, scaler=None):
        self.mode = mode
        self.mask = mask.astype(np.float32)
        self.graph_data = graph_data
        self.lag = int(lag)
        self.pre_len = int(pre_len)
        self.var_dim = int(var_dim)

        train_slice = slice(split_indices["train_start"], split_indices["train_end"])
        val_slice = slice(split_indices["val_start"], split_indices["val_end"])
        test_slice = slice(split_indices["test_start"], split_indices["test_end"])

        if scaler is None:
            train_data = data[train_slice]
            mean = train_data.mean(axis=(0, 1))
            std = train_data.std(axis=(0, 1))
            scaler = StandardScaler(mean, std)
        self.scaler = scaler

        pieces = {
            "train": self.scaler.transform(data[train_slice]),
            "val": self.scaler.transform(data[val_slice]),
            "test": self.scaler.transform(data[test_slice]),
        }
        self.data = pieces[mode].astype(np.float32)
        max_start = len(self.data) - self.lag - self.pre_len + 1
        self.sample_indices = list(range(max(0, max_start)))
        if not self.sample_indices:
            raise ValueError(f"No samples for mode={mode}. len={len(self.data)}, lag={lag}, pre_len={pre_len}")

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        start = self.sample_indices[idx]
        hist = self.data[start:start + self.lag]
        future = self.data[start + self.lag:start + self.lag + self.pre_len]
        target = future[:, :, :self.var_dim]

        hist = hist.transpose(1, 2, 0)
        target = target.transpose(1, 2, 0)
        future = future.transpose(1, 2, 0)

        return (
            torch.from_numpy(hist).float(),
            torch.from_numpy(target).float(),
            torch.from_numpy(future).float(),
            torch.from_numpy(self.mask).float(),
            self.graph_data["adj_mx"].float(),
            self.graph_data["edge_index"].long(),
            self.graph_data["edge_attr"].float(),
            self.graph_data["edge_mask"].float(),
        )


