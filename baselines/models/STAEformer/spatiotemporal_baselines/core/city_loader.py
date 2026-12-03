import hashlib
import sys
import re
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from zoneinfo import ZoneInfo
from torch.utils.data import DataLoader, Dataset



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


from common.dataset_clean import StandardScaler, build_calendar_month_split_indices, load_beijing_tensor  # noqa: E402
from common.get_adjacency_matrix import get_adjacency_matrix  # noqa: E402
from canonical_mainmodel_runtime import (
    canonical_station_order_for_city,
    load_canonical_manifest,
    load_canonical_scaler,
    obtain_split_timestamps_or_indices,
)  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache" / "city_tensors"


def _visible_table_files(city_dir):
    suffixes = {".xlsx", ".xls", ".csv"}
    return sorted(p for p in Path(city_dir).iterdir() if p.is_file() and p.suffix.lower() in suffixes and not p.name.startswith("~$"))


def _read_columns(path):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        last_error = None
        for encoding in ('utf-8', 'gbk', 'gb18030'):
            try:
                return set(pd.read_csv(path, nrows=0, encoding=encoding).columns)
            except UnicodeDecodeError as exc:
                last_error = exc
        raise last_error
    return set(pd.read_excel(path, nrows=0).columns)


def _read_table_small(path, columns=None):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        last_error = None
        for encoding in ('utf-8-sig', 'utf-8', 'gbk', 'gb18030'):
            try:
                return pd.read_csv(path, usecols=columns, encoding=encoding)
            except UnicodeDecodeError as exc:
                last_error = exc
            except ValueError:
                return pd.read_csv(path, encoding=encoding)
        raise last_error
    return pd.read_excel(path, usecols=columns) if columns is not None else pd.read_excel(path)


def _xlsx_shared_strings(zf):
    try:
        data = zf.read('xl/sharedStrings.xml')
    except KeyError:
        return []
    strings = []
    root = ET.fromstring(data)
    ns = {'a': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    for si in root.findall('a:si', ns):
        text = ''.join(t.text or '' for t in si.findall('.//a:t', ns))
        strings.append(text)
    return strings


def _xlsx_cell_text(cell, shared_strings):
    cell_type = cell.attrib.get('t')
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    if cell_type == 'inlineStr':
        return ''.join(t.text or '' for t in cell.findall('.//' + ns + 't'))
    value = cell.find(ns + 'v')
    if value is None or value.text is None:
        return ''
    if cell_type == 's':
        idx = int(value.text)
        return shared_strings[idx] if 0 <= idx < len(shared_strings) else ''
    return value.text


def _xlsx_column_values_fast(path, preferred_columns):
    with zipfile.ZipFile(path) as zf:
        shared_strings = _xlsx_shared_strings(zf)
        sheet_name = 'xl/worksheets/sheet1.xml'
        try:
            stream = zf.open(sheet_name)
        except KeyError:
            sheet_name = sorted(name for name in zf.namelist() if name.startswith('xl/worksheets/sheet'))[0]
            stream = zf.open(sheet_name)
        wanted_col = None
        values = []
        ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
        with stream:
            for _, elem in ET.iterparse(stream, events=('end',)):
                if elem.tag != ns + 'row':
                    continue
                row_idx = int(elem.attrib.get('r', '0') or 0)
                cells = list(elem.findall(ns + 'c'))
                if row_idx == 1:
                    headers = {}
                    for cell in cells:
                        ref = cell.attrib.get('r', '')
                        match = re.match(r'([A-Z]+)', ref)
                        if not match:
                            continue
                        headers[match.group(1)] = _xlsx_cell_text(cell, shared_strings).strip()
                    lowered = {key: value.lower() for key, value in headers.items()}
                    for col in preferred_columns:
                        for key, value in headers.items():
                            if value == col or lowered[key] == col.lower():
                                wanted_col = key
                                break
                        if wanted_col is not None:
                            break
                    if wanted_col is None:
                        wanted_col = sorted(headers)[0] if headers else 'A'
                else:
                    for cell in cells:
                        ref = cell.attrib.get('r', '')
                        match = re.match(r'([A-Z]+)', ref)
                        if match and match.group(1) == wanted_col:
                            text = _xlsx_cell_text(cell, shared_strings).strip()
                            if text:
                                values.append(text)
                            break
                elem.clear()
        return values


def _excel_column_values(path, preferred_columns):
    path = Path(path)
    if path.suffix.lower() in ('.xlsx', '.xlsm'):
        return _xlsx_column_values_fast(path, preferred_columns)
    df = _read_table_small(path)
    col = None
    for candidate in preferred_columns:
        if candidate in df.columns:
            col = candidate
            break
    if col is None:
        col = df.columns[0]
    return df[col].astype(str).str.strip().dropna().tolist()


def _unique_and_duplicates(values):
    seen = set()
    duplicates = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        else:
            seen.add(value)
    return tuple(sorted(seen)), tuple(sorted(duplicates))


@lru_cache(maxsize=128)
def _station_ids_from_data(path):
    path = Path(path)
    try:
        if path.suffix.lower() in ('.xlsx', '.xlsm'):
            return _unique_and_duplicates(_excel_column_values(path, ['stationId']))
        df = _read_table_small(path, columns=['stationId'])
    except Exception:
        return tuple(), tuple()
    if 'stationId' not in df.columns:
        return tuple(), tuple()
    return _unique_and_duplicates(df['stationId'].astype(str).str.strip().dropna().tolist())


@lru_cache(maxsize=128)
def _station_ids_from_station_file(path):
    path = Path(path)
    try:
        if path.suffix.lower() in ('.xlsx', '.xlsm'):
            return _unique_and_duplicates(_excel_column_values(path, ['stationId', '\u76d1\u6d4b\u70b9ID', '\u70b9\u4f4dID']))
        df = _read_table_small(path)
    except Exception:
        return tuple(), tuple()
    if df.empty:
        return tuple(), tuple()
    col = 'stationId' if 'stationId' in df.columns else df.columns[0]
    return _unique_and_duplicates(df[col].astype(str).str.strip().dropna().tolist())


def _station_match_details(data_file, station_file):
    data_ids, data_duplicates = _station_ids_from_data(str(Path(data_file).resolve()))
    station_ids, station_duplicates = _station_ids_from_station_file(str(Path(station_file).resolve()))
    data_set = set(data_ids)
    station_set = set(station_ids)
    matched = sorted(data_set.intersection(station_set))
    missing = sorted(data_set.difference(station_set))
    return {
        'match_count': len(matched),
        'data_station_count': len(data_set),
        'match_ratio': (len(matched) / len(data_set)) if data_set else 0.0,
        'missing_station_ids': missing,
        'data_duplicate_station_ids': list(data_duplicates),
        'station_duplicate_station_ids': list(station_duplicates),
    }


def _station_match_count(data_file, station_file):
    details = _station_match_details(data_file, station_file)
    return details['match_count'], details['data_station_count']


def _station_extension_bonus(path):
    suffix = Path(path).suffix.lower()
    if suffix == '.xlsx':
        return 2
    if suffix == '.csv':
        return 1
    return 0


def _has_required_features(path, features):
    try:
        cols = _read_columns(path)
    except Exception:
        return False
    return all(col in cols for col in features)


def _is_data_file(path):
    name = path.name.lower()
    return "timeseries" in name or "\u6570\u636e" in path.name or "data" in name


def _is_station_file(path):
    name = path.name.lower()
    if any(token in name for token in ('adj', 'matrix')) or "\u90bb\u63a5" in path.name or "\u77e9\u9635" in path.name:
        return False
    return "\u7ad9\u70b9" in path.name or "station" in name or "site" in name


def _station_schema_score(path):
    if not _is_station_file(path):
        return -1
    try:
        cols = {str(c).lower() for c in _read_columns(path)}
    except Exception:
        return 0
    score = 0
    if any('station' in c or 'site' in c or 'id' in c or '\u70b9id' in c or '\u6d4b\u70b9id' in c for c in cols):
        score += 2
    if any('lon' in c or '\u7ecf\u5ea6' in c for c in cols):
        score += 2
    if any('lat' in c or '\u7eac\u5ea6' in c for c in cols):
        score += 2
    return score


def _station_filename_score(path):
    if not _is_station_file(path):
        return -100
    name = Path(path).name.lower()
    score = 0
    if 'station' in name or 'site' in name or '\u7ad9\u70b9' in Path(path).name:
        score += 1
    if any(token in name for token in ('adj', 'matrix')) or '\u90bb\u63a5' in Path(path).name or '\u77e9\u9635' in Path(path).name:
        score -= 100
    return score


def _station_file_score(path):
    return _station_schema_score(path) + _station_filename_score(path)


def _visible_table_files_recursive(root):
    suffixes = {".xlsx", ".xls", ".csv"}
    return sorted(p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in suffixes and not p.name.startswith('~$'))


def _select_station_file(data_file, station_candidates):
    scored = []
    for station_file in station_candidates:
        details = _station_match_details(data_file, station_file)
        scored.append((
            details['match_count'],
            details['match_ratio'],
            _station_schema_score(station_file),
            _station_filename_score(station_file),
            _station_extension_bonus(station_file),
            station_file,
            details,
        ))
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], str(x[5])), reverse=True)
    if not scored:
        raise FileNotFoundError(f'No station candidates for {data_file}')
    best = scored[0]
    details = best[-1]
    if details['data_station_count'] <= 0 or details['match_ratio'] < 1.0:
        candidate_report = [
            {
                'station_file': str(item[5]),
                'match_count': item[0],
                'match_ratio': item[1],
                'schema_score': item[2],
                'filename_score': item[3],
            }
            for item in scored
        ]
        raise RuntimeError(
            'Station metadata does not fully match time-series station IDs. '
            f'data_file={data_file}; selected_station_file={best[5]}; '
            f'data_station_count={details["data_station_count"]}; '
            f'match_count={details["match_count"]}; '
            f'missing_station_ids={details["missing_station_ids"]}; '
            f'data_duplicate_station_ids={details["data_duplicate_station_ids"]}; '
            f'station_duplicate_station_ids={details["station_duplicate_station_ids"]}; '
            f'candidate_scores={candidate_report}'
        )
    return best[5]


def find_city_files(root, city_name, features=None):
    data_root = Path(root) / "data"
    city_dir = data_root / city_name
    local_files = _visible_table_files(city_dir) if city_dir.exists() else []
    data_candidates = [p for p in local_files if _is_data_file(p)]
    station_candidates = [p for p in local_files if _station_file_score(p) >= 0]
    if features is not None:
        feature_complete = [p for p in data_candidates if _has_required_features(p, features)]
        if feature_complete and station_candidates:
            data_file = feature_complete[0]
            return data_file, _select_station_file(data_file, station_candidates)
        recursive = _visible_table_files_recursive(data_root)
        city_data = [p for p in recursive if city_name in str(p) and _is_data_file(p) and _has_required_features(p, features)]
        city_station = [p for p in recursive if city_name in str(p) and _station_file_score(p) >= 0]
        if city_data and city_station:
            data_file = city_data[0]
            return data_file, _select_station_file(data_file, city_station)
    if data_candidates and station_candidates:
        data_file = data_candidates[0]
        return data_file, _select_station_file(data_file, station_candidates)
    raise FileNotFoundError(f"Missing feature-complete data/station file for {city_name} under {data_root}")


def _cache_path(city_name, data_file, station_file, features, timestamp_semantics):
    data_file = Path(data_file)
    station_file = Path(station_file)
    parts = [
        city_name,
        str(data_file.resolve()), str(data_file.stat().st_size), str(data_file.stat().st_mtime_ns),
        str(station_file.resolve()), str(station_file.stat().st_size), str(station_file.stat().st_mtime_ns),
        ','.join(features),
        str(timestamp_semantics),
    ]
    key = "|".join(parts)
    return CACHE_DIR / (hashlib.sha1(key.encode('utf-8')).hexdigest()[:16] + ".npz")


def load_city_tensor_cached(root, city_name, features, timestamp_semantics):
    data_file, station_file = find_city_files(root, city_name, features)
    cache = _cache_path(city_name, data_file, station_file, features, timestamp_semantics)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return z['data'].astype(np.float32), z['mask'].astype(np.float32), z['times'].astype(str), z['station_order'].astype(str).tolist(), data_file, station_file
    data, mask, times, station_order = load_beijing_tensor(data_file, station_file, features)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, data=data.astype(np.float32), mask=mask.astype(np.float32), times=np.asarray([str(t) for t in times]), station_order=np.asarray(station_order, dtype=str))
    return data.astype(np.float32), mask.astype(np.float32), np.asarray([str(t) for t in times]), station_order, data_file, station_file


def build_graph(station_file, dist_threshold):
    adj, edge_index, edge_attr, _ = get_adjacency_matrix(station_file, None, dist_threshold)
    coords = None
    try:
        df = pd.read_excel(station_file) if str(station_file).lower().endswith((".xlsx", ".xls")) else pd.read_csv(station_file)
        lon_cols = [c for c in df.columns if "lon" in str(c).lower() or "\u7ecf\u5ea6" in str(c)]
        lat_cols = [c for c in df.columns if "lat" in str(c).lower() or "\u7eac\u5ea6" in str(c)]
        if lon_cols and lat_cols:
            coords = df[[lon_cols[0], lat_cols[0]]].to_numpy(np.float32)
    except Exception:
        coords = None
    return {
        "adjacency": torch.tensor(adj, dtype=torch.float32),
        "edge_index": torch.tensor(edge_index, dtype=torch.long),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
        "station_coordinates": None if coords is None else torch.tensor(coords, dtype=torch.float32),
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


def _reorder_graph_to_canonical(graph, indices):
    if indices == list(range(len(indices))):
        return graph
    idx = torch.as_tensor(indices, dtype=torch.long)
    adj = graph["adjacency"][idx][:, idx].contiguous()
    edge_index = torch.nonzero(adj > 0, as_tuple=False).t().contiguous()
    old_edge_index = graph["edge_index"]
    old_edge_attr = graph["edge_attr"]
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
    out = dict(graph)
    out["adjacency"] = adj
    out["edge_index"] = edge_index.long()
    out["edge_attr"] = edge_attr.float()
    if graph.get("station_coordinates") is not None:
        out["station_coordinates"] = graph["station_coordinates"][idx].contiguous()
    return out


CITY_TIMEZONES = {
    "\u5317\u4eac": "Asia/Shanghai",
    "\u5b9c\u5bbe": "Asia/Shanghai",
    "\u6b66\u6c49": "Asia/Shanghai",
    "\u4f26\u6566": "Europe/London",
}


def _city_local_timestamp_series(times, city_name, timestamp_semantics):
    stamp = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    if timestamp_semantics == 'local':
        return stamp
    if timestamp_semantics != 'utc':
        raise ValueError(f"timestamp_semantics must be local or utc, got {timestamp_semantics}")
    tz = CITY_TIMEZONES.get(city_name)
    if tz is None:
        raise KeyError(f"Missing city timezone for {city_name}")
    dt_index = pd.DatetimeIndex(stamp)
    if dt_index.tz is None:
        dt_index = dt_index.tz_localize('UTC')
    else:
        dt_index = dt_index.tz_convert('UTC')
    return pd.Series(dt_index.tz_convert(ZoneInfo(tz))).reset_index(drop=True)


def time_features(times, city_name, timestamp_semantics='local'):
    stamp = _city_local_timestamp_series(times, city_name, timestamp_semantics)
    local_hour = stamp.dt.hour.to_numpy(np.float32)
    tod = local_hour / 24.0
    dow = stamp.dt.weekday.to_numpy(np.float32)
    time_index = tod.copy()
    return np.stack([tod, dow, time_index], axis=-1).astype(np.float32)


class CityWindowDataset(Dataset):
    def __init__(self, city_name, data, mask, times, graph, split_indices, mode, lag, pre_len, var_dim, scaler, station_order, timestamp_semantics):
        self.city_name = city_name
        self.var_dim = int(var_dim)
        self.lag = int(lag)
        self.pre_len = int(pre_len)
        slices = {
            'train': slice(split_indices['train_start'], split_indices['train_end']),
            'val': slice(split_indices['val_start'], split_indices['val_end']),
            'test': slice(split_indices['test_start'], split_indices['test_end']),
        }
        s = slices[mode]
        self.data = scaler.transform(data[s]).astype(np.float32)
        self.mask = mask.astype(np.float32)
        self.times = np.asarray(times)[s]
        self.station_order = list(station_order)
        self.time_features = time_features(self.times, city_name, timestamp_semantics)
        self.graph = graph
        global_starts = split_indices.get(f'{mode}_window_start_indices')
        if global_starts is None:
            max_start = len(self.data) - self.lag - self.pre_len + 1
            self.indices = list(range(max(0, max_start)))
        else:
            offset = int(s.start or 0)
            self.indices = [int(idx) - offset for idx in global_starts]
        if not self.indices:
            raise ValueError(f"No samples for {city_name}/{mode}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        hist = self.data[start:start+self.lag]
        future = self.data[start+self.lag:start+self.lag+self.pre_len]
        tf_hist = self.time_features[start:start+self.lag]
        tf_future = self.time_features[start+self.lag:start+self.lag+self.pre_len]
        return {
            'city_name': self.city_name,
            'x': torch.from_numpy(hist.transpose(1, 2, 0)).float(),
            'target': torch.from_numpy(future[:, :, :self.var_dim].transpose(1, 2, 0)).float(),
            'future_x': torch.from_numpy(future.transpose(1, 2, 0)).float(),
            'time_features': torch.from_numpy(tf_hist).float(),
            'future_time_features': torch.from_numpy(tf_future).float(),
            'station_mask': torch.from_numpy(self.mask).float(),
            'adjacency': self.graph['adjacency'].float(),
            'edge_index': self.graph['edge_index'].long(),
            'edge_attr': self.graph['edge_attr'].float(),
            'station_coordinates': self.graph['station_coordinates'],
            'city_specific_artifacts': {},
            'history_timestamps': [str(t) for t in self.times[start:start+self.lag]],
            'future_timestamps': [str(t) for t in self.times[start+self.lag:start+self.lag+self.pre_len]],
            'station_order': self.station_order,
        }


def collate_city_batch(items):
    city = items[0]['city_name']
    for item in items:
        if item['city_name'] != city:
            raise RuntimeError('Cross-city batch is forbidden for spatiotemporal baselines.')
    out = {}
    stack_keys = {'x', 'target', 'future_x', 'time_features', 'future_time_features', 'station_mask'}
    for key in items[0]:
        if key in stack_keys:
            out[key] = torch.stack([it[key] for it in items], dim=0)
        elif key in {'history_timestamps', 'future_timestamps'}:
            out[key] = [it[key] for it in items]
        else:
            out[key] = items[0][key]
    return out


def build_city_bundle(protocol, city_name, scaler=None):
    data, mask, times, station_order, data_file, station_file = load_city_tensor_cached(protocol.data_root, city_name, protocol.features, protocol.timestamp_semantics)
    data, mask, station_order, station_reorder_indices = _reorder_city_data_to_canonical(city_name, data, mask, station_order)
    split, labels = build_canonical_mainmodel_split_indices(protocol, city_name)
    if scaler is None:
        train = data[split['train_start']:split['train_end']]
        scaler = StandardScaler(train.mean(axis=(0, 1)), train.std(axis=(0, 1)))
    graph = _reorder_graph_to_canonical(build_graph(station_file, protocol.dist_threshold), station_reorder_indices)
    datasets = {mode: CityWindowDataset(city_name, data, mask, times, graph, split, mode, protocol.lag, protocol.pre_len, protocol.var_dim, scaler, station_order, protocol.timestamp_semantics) for mode in ('train', 'val', 'test')}
    return {'city_name': city_name, 'data': data, 'mask': mask, 'times': times, 'station_order': station_order, 'split_indices': split, 'split_labels': labels, 'scaler': scaler, 'graph': graph, **datasets}


def build_canonical_mainmodel_split_indices(protocol, city_name):
    manifest = load_canonical_manifest()
    is_target = city_name == protocol.target_city
    key_map = {
        'train': 'target_train' if is_target else 'source_train',
        'val': 'target_val' if is_target else 'source_val',
        'test': 'target_test' if is_target else 'source_test_not_used',
    }
    city_entry = manifest['cities'][city_name]
    split = {}
    labels = {}
    for mode, manifest_key in key_map.items():
        entry = city_entry['splits'][manifest_key]
        rows = [int(x) for x in entry['row_indices']]
        if not rows:
            raise RuntimeError(f'Canonical main-model split is empty: city={city_name}, split={manifest_key}')
        split[f'{mode}_start'] = rows[0]
        split[f'{mode}_end'] = rows[-1] + 1
        split[f'{mode}_window_start_indices'] = obtain_split_timestamps_or_indices(city_name, mode, is_target=is_target)
        labels[mode] = ','.join(entry['year_months'])
    return split, labels


def build_source_global_scaler(protocol, source_bundles):
    canonical = load_canonical_scaler()
    return StandardScaler(canonical.mean, canonical.std)


def make_city_loader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False, collate_fn=collate_city_batch)
