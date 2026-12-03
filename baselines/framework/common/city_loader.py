from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from .data_protocol import DATA_ROOT, CrossCityProtocol
from .scaler import SourceGlobalScaler
from .canonical_protocol import canonical_window_starts


def _find_city_dir(city: str) -> Path:
    path = DATA_ROOT / "data" / city
    if not path.exists():
        raise FileNotFoundError(f"City data directory not found: {path}")
    return path


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _read_table_head(path: Path, nrows: int = 5) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, nrows=nrows)
    return pd.read_csv(path, nrows=nrows)


def _norm_col(col: str) -> str:
    return str(col).strip().lower().replace(" ", "").replace("_", "")


def _u(*codes: int) -> str:
    return "".join(chr(code) for code in codes)


TIME_ALIASES = ["timestamp", "time", "datetime", "date", "utc_time", "local_time", _u(0x65e5, 0x671f), _u(0x65f6, 0x95f4)]
STATION_ID_ALIASES = [
    "station_id",
    "station",
    "stationId",
    _u(0x7ad9, 0x70b9) + "ID",
    _u(0x7ad9, 0x70b9) + "id",
    _u(0x7ad9, 0x70b9),
    _u(0x76d1, 0x6d4b, 0x70b9) + "ID",
    _u(0x76d1, 0x6d4b, 0x70b9) + "id",
    _u(0x76d1, 0x6d4b, 0x70b9),
    "site_id",
    "site",
    "id",
]
LONGITUDE_ALIASES = ["longitude", "lon", "lng", _u(0x7ecf, 0x5ea6)]
LATITUDE_ALIASES = ["latitude", "lat", _u(0x7eac, 0x5ea6)]


def _choose_data_file(city_dir: Path, features: tuple[str, ...]) -> Path:
    candidates = sorted(
        list(city_dir.glob("*.xlsx")) + list(city_dir.glob("*.csv")),
        key=lambda file: (file.suffix.lower() != ".csv", file.stat().st_size, str(file)),
    )
    scored = []
    expected = {_norm_col(f) for f in features}
    for file in candidates:
        try:
            cols = {_norm_col(c) for c in _read_table_head(file).columns}
        except Exception:
            continue
        score = len(expected & cols)
        name = file.name.lower()
        if file.suffix.lower() == ".csv" and score == len(expected):
            return file
        if "timeseries" in name or "时间" in name or "数据" in name:
            score += 2
        if file.suffix.lower() == ".csv":
            score += 3
        if "station" in name or "站点" in name:
            score -= 2
        scored.append((score, -file.stat().st_size, file))
    if not scored:
        raise FileNotFoundError(f"No readable timeseries file in {city_dir}")
    scored.sort(key=lambda x: (x[0], x[1], str(x[2])), reverse=True)
    return scored[0][2]


def _choose_station_file(city_dir: Path, station_ids: list[str]) -> Path:
    candidates = list(city_dir.glob("*.xlsx")) + list(city_dir.glob("*.csv"))
    scored = []
    wanted = set(map(str, station_ids))
    for file in candidates:
        try:
            df = _read_table_head(file, nrows=20)
        except Exception:
            continue
        cols = {_norm_col(c): c for c in df.columns}
        id_col = _pick_column(df, STATION_ID_ALIASES, required=False)
        lon_col = _pick_column(df, LONGITUDE_ALIASES, required=False)
        lat_col = _pick_column(df, LATITUDE_ALIASES, required=False)
        match = 0
        has_coords = int(lon_col is not None and lat_col is not None)
        if id_col is not None and has_coords:
            full_df = _read_table(file)
            match = len(wanted & set(full_df[id_col].astype(str)))
        schema = int(id_col is not None) + int(lon_col is not None) + int(lat_col is not None)
        name = file.name.lower()
        filename_score = int(any(k in name for k in ["station", "site", "站点"])) - int(any(k in name for k in ["adj", "matrix", "邻接", "矩阵"]))
        # Station metadata must have coordinates; a time-series file can match
        # every station id but is not a valid station table.
        scored.append((has_coords, match, schema, filename_score, file))
    if not scored:
        raise FileNotFoundError(f"No station file in {city_dir}")
    scored.sort(key=lambda x: (x[0], x[1], x[2], str(x[3])), reverse=True)
    selected = scored[0][-1]
    if scored[0][0] != 1:
        raise RuntimeError(f"No station table with longitude/latitude found for {city_dir}. selected={selected}")
    if scored[0][1] != len(wanted):
        raise RuntimeError(f"Station table does not cover all stations for {city_dir}. selected={selected}, matched={scored[0][1]}, expected={len(wanted)}")
    return selected


def _pick_column(df: pd.DataFrame, names: list[str], required: bool = True) -> str | None:
    norm = {_norm_col(c): c for c in df.columns}
    for name in names:
        key = _norm_col(name)
        if key in norm:
            return norm[key]
    for name in names:
        key = _norm_col(name)
        for col_key, original in norm.items():
            if key and (key in col_key or col_key in key):
                return original
    if required:
        raise KeyError(f"Cannot find any of columns {names} in {list(df.columns)}")
    return None


def _parse_timeseries(df: pd.DataFrame, features: tuple[str, ...]) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    time_col = _pick_column(df, TIME_ALIASES)
    station_col = _pick_column(df, STATION_ID_ALIASES)
    feature_cols = [_pick_column(df, [f]) for f in features]
    frame = df[[time_col, station_col] + feature_cols].copy()
    frame[time_col] = pd.to_datetime(frame[time_col])
    frame[station_col] = frame[station_col].astype(str)
    timestamps = np.array(sorted(frame[time_col].dropna().unique()), dtype="datetime64[ns]")
    station_order = list(dict.fromkeys(frame[station_col].astype(str).tolist()))
    values = np.full((len(timestamps), len(station_order), len(features)), np.nan, dtype=np.float32)
    obs = np.zeros_like(values, dtype=np.float32)
    grouped = frame.groupby([time_col, station_col], sort=False)[feature_cols].mean(numeric_only=True)
    if grouped.empty:
        return timestamps, station_order, values, obs
    time_level = grouped.index.get_level_values(0)
    station_level = grouped.index.get_level_values(1).astype(str)
    t_codes = pd.Categorical(time_level, categories=pd.to_datetime(timestamps)).codes
    s_codes = pd.Categorical(station_level, categories=station_order).codes
    valid = (t_codes >= 0) & (s_codes >= 0)
    t_codes = t_codes[valid]
    s_codes = s_codes[valid]
    grouped_values = grouped.to_numpy(dtype=np.float32)[valid]
    finite = np.isfinite(grouped_values)
    for fi in range(len(feature_cols)):
        ok = finite[:, fi]
        values[t_codes[ok], s_codes[ok], fi] = grouped_values[ok, fi]
        obs[t_codes[ok], s_codes[ok], fi] = 1.0
    return timestamps, station_order, values, obs


def _file_signature(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _cache_path(city: str) -> Path:
    safe = hashlib.sha256(city.encode("utf-8")).hexdigest()[:12]
    return Path(__file__).resolve().parents[1] / "cache" / "city_tensors" / f"{safe}.npz"


def _read_cached_city(cache: Path, city: str, data_file: Path, station_file: Path) -> dict:
    try:
        npz = np.load(cache, allow_pickle=True)
        return {
            "city": city,
            "data_file": str(data_file),
            "station_file": str(station_file),
            "timestamps": npz["timestamps"],
            "station_order": list(npz["station_order"].astype(str)),
            "values": npz["values"],
            "observation_mask": npz["observation_mask"],
            "coordinates": npz["coordinates"],
        }
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("numpy._core"):
            raise RuntimeError(f"Incompatible NumPy cache format: {cache}") from exc
        raise


def load_city_raw(city: str, protocol: CrossCityProtocol) -> dict:
    city_dir = _find_city_dir(city)
    data_file = _choose_data_file(city_dir, protocol.features)
    cache = _cache_path(city)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache_meta_path = cache.with_suffix(".json")
    if cache.exists() and cache_meta_path.exists():
        old = json.loads(cache_meta_path.read_text(encoding="utf-8")).get("cache_key", {})
        old_station_file = Path(old.get("station_file", {}).get("path", ""))
        fast_key_matches = (
            old.get("city") == city
            and old.get("data_file") == _file_signature(data_file)
            and old.get("features") == list(protocol.features)
            and old.get("timestamp_semantics") == "local"
            and old.get("preprocessing_version") == "crosscity_city_loader_v2_no_airformer_cache"
            and old_station_file.exists()
            and old.get("station_file") == _file_signature(old_station_file)
        )
        if fast_key_matches:
            try:
                return _read_cached_city(cache, city, data_file, old_station_file)
            except RuntimeError as exc:
                if "Incompatible NumPy cache format" not in str(exc):
                    raise
    # Quick station order probe from the data file is still needed for station-table selection.
    df = _read_table(data_file)
    time_col_probe = _pick_column(df, TIME_ALIASES)
    station_col_probe = _pick_column(df, STATION_ID_ALIASES)
    station_order_probe = list(dict.fromkeys(df[station_col_probe].astype(str).tolist()))
    station_file = _choose_station_file(city_dir, station_order_probe)
    expected_meta = {
        "city": city,
        "data_file": _file_signature(data_file),
        "station_file": _file_signature(station_file),
        "features": list(protocol.features),
        "timestamp_semantics": "local",
        "preprocessing_version": "crosscity_city_loader_v2_no_airformer_cache",
    }
    if cache.exists() and cache_meta_path.exists():
        old = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        if old.get("cache_key") == expected_meta:
            try:
                return _read_cached_city(cache, city, data_file, station_file)
            except RuntimeError as exc:
                if "Incompatible NumPy cache format" not in str(exc):
                    raise
    timestamps, station_order, values, obs = _parse_timeseries(df, protocol.features)
    stations = _read_table(station_file)
    id_col = _pick_column(stations, STATION_ID_ALIASES)
    lon_col = _pick_column(stations, LONGITUDE_ALIASES)
    lat_col = _pick_column(stations, LATITUDE_ALIASES)
    stations[id_col] = stations[id_col].astype(str)
    if stations[id_col].duplicated().any():
        dup = stations.loc[stations[id_col].duplicated(), id_col].tolist()
        raise RuntimeError(f"Duplicate station ids in {station_file}: {dup[:10]}")
    indexed = stations.set_index(id_col)
    coords = []
    missing = []
    for sid in station_order:
        if sid not in indexed.index:
            missing.append(sid)
        else:
            coords.append([float(indexed.loc[sid, lon_col]), float(indexed.loc[sid, lat_col])])
    if missing:
        raise RuntimeError(f"Missing station ids in {station_file}: {missing[:20]}")
    result = {
        "city": city,
        "data_file": str(data_file),
        "station_file": str(station_file),
        "timestamps": timestamps,
        "station_order": station_order,
        "values": values,
        "observation_mask": obs,
        "coordinates": np.asarray(coords, dtype=np.float32),
    }
    np.savez_compressed(
        cache,
        timestamps=timestamps,
        station_order=np.asarray(station_order, dtype=object),
        values=values,
        observation_mask=obs,
        coordinates=result["coordinates"],
    )
    cache_meta_path.write_text(json.dumps({"cache_key": expected_meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def window_start_indices(timestamps: np.ndarray, months: tuple[int, ...], lag: int, pre_len: int) -> tuple[np.ndarray, dict]:
    starts = []
    removed_split = 0
    removed_gap = 0
    months_set = set(months)
    total = max(0, len(timestamps) - lag - pre_len + 1)
    for start in range(total):
        window = timestamps[start:start + lag + pre_len].astype("datetime64[h]")
        if not np.all(np.diff(window) == np.timedelta64(1, "h")):
            removed_gap += 1
            continue
        pandas_times = pd.to_datetime(window)
        if not all(ts.month in months_set for ts in pandas_times):
            removed_split += 1
            continue
        starts.append(start)
    return np.asarray(starts, dtype=np.int64), {
        "num_windows_kept": int(len(starts)),
        "num_windows_removed_split_crossing": int(removed_split),
        "num_windows_removed_time_gap": int(removed_gap),
    }


class CrossCityWindowDataset(Dataset):
    def __init__(self, city_arrays: dict, scaler: SourceGlobalScaler, split: str, protocol: CrossCityProtocol, is_target: bool):
        self.city_arrays = city_arrays
        self.scaler = scaler
        self.split = split
        self.protocol = protocol
        self.is_target = is_target
        if split not in {"train", "val", "test"}:
            raise ValueError(split)
        self.indices = canonical_window_starts(city_arrays["city"], split, is_target)
        self.window_stats = {
            "source": "canonical_mainmodel_split_manifest",
            "num_windows_kept": len(self.indices),
            "num_windows_removed_split_crossing": "precomputed_in_manifest",
            "num_windows_removed_time_gap": "precomputed_in_manifest",
        }
        self.normalized = scaler.transform_array(city_arrays["values"]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        start = int(self.indices[idx])
        lag = self.protocol.lag
        pre = self.protocol.pre_len
        x = self.normalized[start:start + lag]
        y = self.normalized[start + lag:start + lag + pre, :, :self.protocol.output_dim]
        x_mask = self.city_arrays["observation_mask"][start:start + lag]
        y_mask = self.city_arrays["observation_mask"][start + lag:start + lag + pre, :, :self.protocol.output_dim]
        # [T,N,C] -> [N,T,C]
        return {
            "x": torch.from_numpy(np.transpose(x, (1, 0, 2))).float(),
            "y": torch.from_numpy(np.transpose(y, (1, 0, 2))).float(),
            "x_observation_mask": torch.from_numpy(np.transpose(x_mask, (1, 0, 2))).float(),
            "y_target_mask": torch.from_numpy(np.transpose(y_mask, (1, 0, 2))).float(),
            "station_mask": torch.ones(len(self.city_arrays["station_order"]), dtype=torch.float32),
            "timestamps_history": self.city_arrays["timestamps"][start:start + lag].astype("datetime64[ns]").astype(np.int64),
            "timestamps_future": self.city_arrays["timestamps"][start + lag:start + lag + pre].astype("datetime64[ns]").astype(np.int64),
            "city_name": self.city_arrays["city"],
        }


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def station_order_hash(station_order: list[str]) -> str:
    return hashlib.sha256(json.dumps(station_order, ensure_ascii=False).encode("utf-8")).hexdigest()
