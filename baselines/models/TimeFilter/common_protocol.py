import csv
import hashlib
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)




PROJECT_ROOT = _repo_root()


if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.dataset_clean import (  # noqa: E402
    StandardScaler,
    build_calendar_month_split_indices,
    load_beijing_tensor,
)
from common.get_adjacency_matrix import get_adjacency_matrix  # noqa: E402
from canonical_mainmodel_runtime import (
    canonical_station_order_for_city,
    load_canonical_manifest,
    load_canonical_scaler,
    obtain_split_timestamps_or_indices,
)  # noqa: E402


CACHE_DIR = Path(__file__).resolve().parent / "cache"


def parse_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class Logger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", encoding="utf-8")

    def log(self, message):
        print(message, flush=True)
        self.file.write(str(message) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def _visible_table_files(city_dir):
    suffixes = {".xlsx", ".xls", ".csv"}
    return sorted(
        p for p in Path(city_dir).iterdir()
        if p.is_file() and p.suffix.lower() in suffixes and not p.name.startswith("~$")
    )


def find_city_files(root, city_name):
    city_dir = Path(root) / "data" / city_name
    if not city_dir.exists():
        raise FileNotFoundError(f"Missing city data directory: {city_dir}")

    files = _visible_table_files(city_dir)
    data_candidates = [
        p for p in files
        if "timeseries" in p.name.lower()
        or "数据" in p.name
        or "data" in p.name.lower()
    ]
    station_candidates = [
        p for p in files
        if "站点" in p.name
        or "station" in p.name.lower()
        or "site" in p.name.lower()
    ]

    if not data_candidates:
        raise FileNotFoundError(f"No timeseries data file found under {city_dir}")
    if not station_candidates:
        raise FileNotFoundError(f"No station metadata file found under {city_dir}")

    suffix_rank = {".csv": 0, ".xlsx": 1, ".xls": 2}
    data_candidates = sorted(
        data_candidates,
        key=lambda p: (
            0 if "timeseries" in p.name.lower() else 1,
            suffix_rank.get(p.suffix.lower(), 9),
            len(p.name),
            p.name,
        ),
    )
    station_candidates = sorted(
        station_candidates,
        key=lambda p: (
            0 if "站点信息" in p.name else 1,
            0 if "station" in p.name.lower() or "site" in p.name.lower() else 1,
            suffix_rank.get(p.suffix.lower(), 9),
            len(p.name),
            p.name,
        ),
    )
    return data_candidates[0], station_candidates[0]


def build_graph_data(station_file, dist_threshold):
    adj_mx, edge_index, edge_attr, _ = get_adjacency_matrix(station_file, None, dist_threshold)
    edge_mask = np.ones(edge_index.shape[1], dtype=np.float32)
    return {
        "adj_mx": torch.tensor(adj_mx, dtype=torch.float32),
        "edge_index": torch.tensor(edge_index, dtype=torch.long),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
        "edge_mask": torch.tensor(edge_mask, dtype=torch.float32),
    }


def _reorder_city_data_to_canonical(city_name, data, mask, station_order):
    canonical_order = canonical_station_order_for_city(city_name)
    current_order = [str(x).strip() for x in station_order]
    if current_order == canonical_order:
        return data, mask, station_order, list(range(len(current_order)))
    missing = [station for station in canonical_order if station not in current_order]
    if missing:
        raise RuntimeError(f"Cannot reorder {city_name} to canonical station order; missing={missing}")
    indices = [current_order.index(station) for station in canonical_order]
    return data[:, indices, :], mask[indices], canonical_order, indices


def _reorder_graph_to_canonical(graph_data, indices):
    if indices == list(range(len(indices))):
        return graph_data
    idx = torch.as_tensor(indices, dtype=torch.long)
    adj = graph_data["adj_mx"][idx][:, idx].contiguous()
    edge_index = torch.nonzero(adj > 0, as_tuple=False).t().contiguous()
    old_edge_index = graph_data["edge_index"]
    old_edge_attr = graph_data["edge_attr"]
    attr_dim = int(old_edge_attr.shape[1]) if old_edge_attr.ndim == 2 else 1
    attr_lookup = {
        (int(old_edge_index[0, k]), int(old_edge_index[1, k])): old_edge_attr[k].reshape(-1)
        for k in range(old_edge_index.shape[1])
    }
    attrs = []
    for k in range(edge_index.shape[1]):
        new_i, new_j = int(edge_index[0, k]), int(edge_index[1, k])
        old_pair = (int(indices[new_i]), int(indices[new_j]))
        value = attr_lookup.get(old_pair)
        if value is None:
            value = torch.zeros(attr_dim, dtype=torch.float32)
            value[0] = adj[new_i, new_j]
        attrs.append(value.float())
    edge_attr = torch.stack(attrs, dim=0).contiguous() if attrs else torch.zeros((0, attr_dim), dtype=torch.float32)
    return {
        "adj_mx": adj,
        "edge_index": edge_index.long(),
        "edge_attr": edge_attr.float(),
        "edge_mask": torch.ones(edge_index.shape[1], dtype=torch.float32),
    }


def _city_cache_path(city_name, data_file, station_file, features):
    data_file = Path(data_file)
    station_file = Path(station_file)
    parts = [
        str(city_name),
        str(data_file.resolve()),
        str(station_file.resolve()),
        str(data_file.stat().st_size),
        str(data_file.stat().st_mtime_ns),
        str(station_file.stat().st_size),
        str(station_file.stat().st_mtime_ns),
        ",".join(features),
    ]
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
    safe_city = "".join(ch if ch.isalnum() else "_" for ch in str(city_name))
    return CACHE_DIR / f"{safe_city}_{digest}.npz"


def load_city_tensor_cached(data_file, station_file, features, city_name):
    cache_path = _city_cache_path(city_name, data_file, station_file, features)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            data = cached["data"].astype(np.float32)
            mask = cached["mask"].astype(np.float32)
            times = cached["times"].astype(str)
            station_order = cached["station_order"].astype(str).tolist()
        return data, mask, times, station_order

    data, mask, times, station_order = load_beijing_tensor(data_file, station_file, features)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        data=data.astype(np.float32),
        mask=mask.astype(np.float32),
        times=np.asarray([str(item) for item in times]),
        station_order=np.asarray(station_order, dtype=str),
    )
    tmp_path.replace(cache_path)
    return data, mask, times, station_order


def official_timexer_hourly_time_features(times):
    """Official TimeXer hourly timeF order: hour, weekday, day-of-month, day-of-year."""
    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(times)))
    hour = index.hour / 23.0 - 0.5
    weekday = index.dayofweek / 6.0 - 0.5
    day = (index.day - 1) / 30.0 - 0.5
    day_of_year = (index.dayofyear - 1) / 365.0 - 0.5
    return np.vstack([hour, weekday, day, day_of_year]).transpose(1, 0).astype(np.float32)


def build_time_mark_array(times):
    stamp = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    timexer_features = official_timexer_hourly_time_features(stamp)
    tod = (stamp.dt.hour.to_numpy(np.float32) * 3600.0 + stamp.dt.minute.to_numpy(np.float32) * 60.0) / 86400.0
    dow_raw = stamp.dt.weekday.to_numpy(np.float32)
    return np.concatenate([timexer_features, tod[:, None], dow_raw[:, None]], axis=-1).astype(np.float32)


def _time_mark_array(times):
    return build_time_mark_array(times)


class AlignedWindowDataset(Dataset):
    """Unified data adapter; official source code is not modified here."""

    def __init__(self, data, mask, times, graph_data, split_indices, mode, lag, pre_len, var_dim, label_len, scaler=None):
        self.mode = mode
        self.mask = mask.astype(np.float32)
        self.graph_data = graph_data
        self.lag = int(lag)
        self.pre_len = int(pre_len)
        self.var_dim = int(var_dim)
        self.label_len = int(label_len)

        train_slice = slice(split_indices["train_start"], split_indices["train_end"])
        split_slices = {
            "train": train_slice,
            "val": slice(split_indices["val_start"], split_indices["val_end"]),
            "test": slice(split_indices["test_start"], split_indices["test_end"]),
        }

        if scaler is None:
            train_data = data[train_slice]
            mean = train_data.mean(axis=(0, 1))
            std = train_data.std(axis=(0, 1))
            scaler = StandardScaler(mean, std)
        self.scaler = scaler

        selected = split_slices[mode]
        self.data = self.scaler.transform(data[selected]).astype(np.float32)
        self.times = np.asarray(times)[selected]
        self.time_marks = _time_mark_array(pd.to_datetime(pd.Series(times))[selected])
        global_starts = split_indices.get(f"{mode}_window_start_indices")
        if global_starts is None:
            max_start = len(self.data) - self.lag - self.pre_len + 1
            self.sample_indices = list(range(max(0, max_start)))
        else:
            offset = int(selected.start or 0)
            self.sample_indices = [int(idx) - offset for idx in global_starts]
        if not self.sample_indices:
            raise ValueError(f"No samples for mode={mode}. len={len(self.data)}, lag={lag}, pre_len={pre_len}")

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        start = self.sample_indices[idx]
        hist = self.data[start:start + self.lag]
        future = self.data[start + self.lag:start + self.lag + self.pre_len]
        target = future[:, :, :self.var_dim]
        hist_mark = self.time_marks[start:start + self.lag]

        dec_start = start + self.lag - self.label_len
        dec_end = start + self.lag + self.pre_len
        dec_history = self.data[dec_start:start + self.lag]
        dec_future_zeros = np.zeros((self.pre_len, self.data.shape[1], self.data.shape[2]), dtype=np.float32)
        dec_data = np.concatenate([dec_history, dec_future_zeros], axis=0)
        dec_mark = self.time_marks[dec_start:dec_end]

        hist = hist.transpose(1, 2, 0)
        target = target.transpose(1, 2, 0)
        future = future.transpose(1, 2, 0)
        dec_data = dec_data.transpose(1, 2, 0)

        return (
            torch.from_numpy(hist).float(),
            torch.from_numpy(target).float(),
            torch.from_numpy(future).float(),
            torch.from_numpy(self.mask).float(),
            self.graph_data["adj_mx"].float(),
            self.graph_data["edge_index"].long(),
            self.graph_data["edge_attr"].float(),
            self.graph_data["edge_mask"].float(),
            torch.from_numpy(hist_mark).float(),
            torch.from_numpy(dec_mark).float(),
            torch.from_numpy(dec_data).float(),
        )


def build_city_data(root, city_name, args, features, var_dim, scaler=None):
    data_file, station_file = find_city_files(root, city_name)
    data, mask, times, station_order = load_city_tensor_cached(data_file, station_file, features, city_name)
    data, mask, station_order, station_reorder_indices = _reorder_city_data_to_canonical(city_name, data, mask, station_order)
    split_indices, split_labels = build_canonical_mainmodel_split_indices(args, city_name)
    graph_data = _reorder_graph_to_canonical(build_graph_data(station_file, args.dist_threshold), station_reorder_indices)
    label_len = getattr(args, "label_len", max(1, int(args.lag) // 2))
    train_ds = AlignedWindowDataset(data, mask, times, graph_data, split_indices, "train", args.lag, args.pre_len, var_dim, label_len, scaler=scaler)
    val_ds = AlignedWindowDataset(data, mask, times, graph_data, split_indices, "val", args.lag, args.pre_len, var_dim, label_len, scaler=train_ds.scaler)
    test_ds = AlignedWindowDataset(data, mask, times, graph_data, split_indices, "test", args.lag, args.pre_len, var_dim, label_len, scaler=train_ds.scaler)
    return {
        "city_name": city_name,
        "data_file": data_file,
        "station_file": station_file,
        "data": data,
        "mask": mask,
        "times": times,
        "station_order": station_order,
        "split_indices": split_indices,
        "split_labels": split_labels,
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
    }


def build_canonical_mainmodel_split_indices(args, city_name):
    manifest = load_canonical_manifest()
    is_target = city_name == args.target_city
    key_map = {
        "train": "target_train" if is_target else "source_train",
        "val": "target_val" if is_target else "source_val",
        "test": "target_test" if is_target else "source_test_not_used",
    }
    city_entry = manifest["cities"][city_name]
    split = {}
    labels = {}
    for mode, manifest_key in key_map.items():
        entry = city_entry["splits"][manifest_key]
        rows = [int(x) for x in entry["row_indices"]]
        if not rows:
            raise RuntimeError(f"Canonical main-model split is empty: city={city_name}, split={manifest_key}")
        split[f"{mode}_start"] = rows[0]
        split[f"{mode}_end"] = rows[-1] + 1
        split[f"{mode}_window_start_indices"] = obtain_split_timestamps_or_indices(city_name, mode, is_target=is_target)
        labels[mode] = ",".join(entry["year_months"])
    return split, labels


def build_source_global_scaler(source_bundles):
    canonical = load_canonical_scaler()
    return StandardScaler(canonical.mean, canonical.std)


class CityTaggedDataset(Dataset):
    def __init__(self, base_dataset, city_id):
        self.base_dataset = base_dataset
        self.city_id = int(city_id)
        self.scaler = getattr(base_dataset, "scaler", None)
        self.graph_data = base_dataset.graph_data

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        return (*self.base_dataset[idx], torch.tensor(self.city_id, dtype=torch.long))


def attach_city_id(bundle, city_id):
    tagged = dict(bundle)
    for split in ("train", "val", "test"):
        tagged[split] = CityTaggedDataset(bundle[split], city_id)
    return tagged


def compute_padding_shape(bundles):
    max_nodes = 0
    max_edges = 0
    for bundle in bundles:
        max_nodes = max(max_nodes, int(bundle["data"].shape[1]))
        max_edges = max(max_edges, int(bundle["train"].graph_data["edge_index"].shape[1]))
    return max_nodes, max_edges


def pad_clean_batch(batch, fixed_nodes=None, fixed_edges=None):
    max_nodes = int(fixed_nodes or max(item[0].shape[0] for item in batch))
    max_edges = int(fixed_edges or max(item[5].shape[1] for item in batch))

    padded = []
    city_ids = []
    for item in batch:
        if len(item) == 12:
            *core, city_id = item
            city_ids.append(torch.as_tensor(city_id, dtype=torch.long))
        else:
            core = item
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x = core

        num_nodes = x.shape[0]
        num_edges = edge_index.shape[1]
        if num_nodes > max_nodes or num_edges > max_edges:
            raise ValueError(
                f"Batch item exceeds padding capacity: nodes {num_nodes}/{max_nodes}, edges {num_edges}/{max_edges}"
            )

        x_pad = x.new_zeros((max_nodes, x.shape[1], x.shape[2]))
        y_pad = y.new_zeros((max_nodes, y.shape[1], y.shape[2]))
        future_pad = future_x.new_zeros((max_nodes, future_x.shape[1], future_x.shape[2]))
        mask_pad = mask.new_zeros((max_nodes,))
        adj_pad = adj_mx.new_zeros((max_nodes, max_nodes))
        edge_index_pad = edge_index.new_zeros((2, max_edges))
        edge_attr_pad = edge_attr.new_zeros((max_edges,) + tuple(edge_attr.shape[1:]))
        edge_mask_pad = edge_mask.new_zeros((max_edges,))
        dec_x_pad = dec_x.new_zeros((max_nodes, dec_x.shape[1], dec_x.shape[2]))

        x_pad[:num_nodes] = x
        y_pad[:num_nodes] = y
        future_pad[:num_nodes] = future_x
        mask_pad[:num_nodes] = mask
        adj_pad[:num_nodes, :num_nodes] = adj_mx
        edge_index_pad[:, :num_edges] = edge_index
        edge_attr_pad[:num_edges] = edge_attr
        edge_mask_pad[:num_edges] = edge_mask
        dec_x_pad[:num_nodes] = dec_x

        padded.append((x_pad, y_pad, future_pad, mask_pad, adj_pad, edge_index_pad, edge_attr_pad, edge_mask_pad, hist_mark, dec_mark, dec_x_pad))

    stacked = tuple(torch.stack(items, dim=0) for items in zip(*padded))
    if city_ids:
        return stacked + (torch.stack(city_ids, dim=0),)
    return stacked


def make_loader(dataset, batch_size, shuffle, fixed_nodes=None, fixed_edges=None):
    collate_fn = partial(pad_clean_batch, fixed_nodes=fixed_nodes, fixed_edges=fixed_edges)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False, collate_fn=collate_fn)


def make_mixed_source_loader(source_bundles, split_name, batch_size, shuffle, fixed_nodes=None, fixed_edges=None):
    datasets = [bundle[split_name] for bundle in source_bundles.values()]
    return make_loader(
        ConcatDataset(datasets),
        batch_size,
        shuffle=shuffle,
        fixed_nodes=fixed_nodes,
        fixed_edges=fixed_edges,
    )


def masked_huber(pred, target, mask, delta=0.5):
    valid = mask.view(mask.shape[0], mask.shape[1], 1, 1)
    raw = F.huber_loss(pred, target, delta=float(delta), reduction="none")
    denom = valid.sum().clamp_min(1.0) * target.shape[2] * target.shape[3]
    return (raw * valid).sum() / (denom + 1e-8)


def unpack_batch(batch, device):
    batch = [item.to(device) for item in batch]
    if len(batch) == 12:
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x, city_ids = batch
    else:
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x = batch
        city_ids = None
    return x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x, city_ids


def inverse_pollutants(tensor, scaler, var_dim, device):
    mean = torch.tensor(scaler.mean[:var_dim], dtype=torch.float32, device=device).view(1, 1, var_dim, 1)
    std = torch.tensor(scaler.std[:var_dim], dtype=torch.float32, device=device).view(1, 1, var_dim, 1)
    return tensor * std + mean


def adapter_prediction(output):
    if isinstance(output, dict):
        return output["prediction"]
    return output


@torch.no_grad()
def evaluate_metrics(model, loader, device, scaler, pollutants, max_batches=0):
    model.eval()
    pred_chunks = []
    target_chunks = []
    mask_chunks = []
    var_dim = len(pollutants)

    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x, city_ids = unpack_batch(batch, device)
        output = model(
            x,
            future_x,
            adj_mx,
            edge_index,
            edge_attr,
            mask,
            edge_mask,
            hist_time=hist_mark,
            dec_time=dec_mark,
            dec_x=dec_x,
            target=y,
            city_ids=city_ids,
        )
        pred = adapter_prediction(output)
        pred_real = inverse_pollutants(pred, scaler, var_dim, device)
        target_real = inverse_pollutants(y, scaler, var_dim, device)
        pred_chunks.append(pred_real.cpu().numpy())
        target_chunks.append(target_real.cpu().numpy())
        mask_chunks.append(mask.cpu().numpy())

    pred_all = np.concatenate(pred_chunks, axis=0)
    target_all = np.concatenate(target_chunks, axis=0)
    mask_all = np.concatenate(mask_chunks, axis=0) > 0

    rows = []
    for p_idx, name in enumerate(pollutants):
        valid = np.broadcast_to(mask_all[:, :, None], target_all[:, :, p_idx, :].shape)
        y_pred = pred_all[:, :, p_idx, :][valid]
        y_true = target_all[:, :, p_idx, :][valid]
        err = y_pred - y_true
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
        rows.append({"pollutant": name, "MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2})

    all_valid = np.broadcast_to(mask_all[:, :, None, None], target_all.shape)
    y_pred_all = pred_all[all_valid]
    y_true_all = target_all[all_valid]
    err_all = y_pred_all - y_true_all
    ss_res_all = float(np.sum(err_all ** 2))
    ss_tot_all = float(np.sum((y_true_all - np.mean(y_true_all)) ** 2))
    rows.append({
        "pollutant": "AVG",
        "MAE": float(np.mean(np.abs(err_all))),
        "RMSE": float(np.sqrt(np.mean(err_all ** 2))),
        "MAPE": float(np.mean(np.abs(err_all) / np.maximum(np.abs(y_true_all), 1e-6)) * 100.0),
        "R2": float(1.0 - ss_res_all / ss_tot_all) if ss_tot_all > 1e-12 else float("nan"),
    })
    return rows


@torch.no_grad()
def collect_prediction_arrays(model, loader, device, scaler, pollutants, max_batches=0):
    model.eval()
    pred_chunks = []
    target_chunks = []
    mask_chunks = []
    var_dim = len(pollutants)
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x, city_ids = unpack_batch(batch, device)
        output = model(
            x,
            future_x,
            adj_mx,
            edge_index,
            edge_attr,
            mask,
            edge_mask,
            hist_time=hist_mark,
            dec_time=dec_mark,
            dec_x=dec_x,
            target=y,
            city_ids=city_ids,
        )
        pred = adapter_prediction(output)
        pred_real = inverse_pollutants(pred, scaler, var_dim, device)
        target_real = inverse_pollutants(y, scaler, var_dim, device)
        pred_chunks.append(pred_real.cpu().numpy())
        target_chunks.append(target_real.cpu().numpy())
        mask_chunks.append(mask.cpu().numpy())
    prediction = np.concatenate(pred_chunks, axis=0)
    target = np.concatenate(target_chunks, axis=0)
    station_mask = np.concatenate(mask_chunks, axis=0)
    target_mask = np.broadcast_to(
        station_mask[:, :, None, None] > 0,
        target.shape,
    ).astype(np.float32)
    dataset = loader.dataset
    timestamps = []
    if hasattr(dataset, "base_dataset"):
        dataset = dataset.base_dataset
    if hasattr(dataset, "sample_indices") and hasattr(dataset, "times"):
        for start in dataset.sample_indices[:prediction.shape[0]]:
            timestamps.append([str(t) for t in dataset.times[start + dataset.lag:start + dataset.lag + dataset.pre_len]])
    return {
        "prediction": prediction,
        "target": target,
        "target_mask": target_mask,
        "station_mask": station_mask,
        "timestamps_future": np.asarray(timestamps, dtype=object),
    }


def write_metrics(path, run_info, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(run_info.keys()) + ["pollutant", "MAE", "RMSE", "MAPE", "R2"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({**run_info, **row})
