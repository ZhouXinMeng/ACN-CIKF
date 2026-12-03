from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, DataLoader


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

from common.city_loader import CrossCityWindowDataset, load_city_raw  # noqa: E402
from common.graph_artifacts import build_graph_artifacts  # noqa: E402
from common.trainer_utils import adjacency_tensor, batch_to_device  # noqa: E402
from common.canonical_protocol import (  # noqa: E402
    canonical_file_hashes,
    load_mainmodel_scaler,
    validate_mainmodel_preflight,
)
from common.data_protocol import CrossCityProtocol  # noqa: E402


POLLUTANT_ORDER = ["PM2.5", "PM10", "O3", "NO2"]
EXPECTED_COUNTS = {
    "宜宾": {"train": 5785, "val": 673, "test": 2161},
    "伦敦": {"train": 5785, "val": 673, "test": 2161},
    "武汉": {"train": 5784, "val": 673, "test": 2161},
    "北京": {"train": 5785, "val": 673, "test": 2161},
}


def build_protocol(args) -> CrossCityProtocol:
    return CrossCityProtocol(
        source_cities=tuple(x.strip() for x in args.source_cities.split(",") if x.strip()),
        target_city=args.target_city,
        lag=args.lag,
        pre_len=args.pre_len,
        source_train_months=tuple(int(x) for x in args.source_train_months.split(",") if x),
        source_val_months=tuple(int(x) for x in args.source_val_months.split(",") if x),
        target_train_months=tuple(int(x) for x in args.target_train_months.split(",") if x),
        target_val_months=tuple(int(x) for x in args.target_val_months.split(",") if x),
        target_test_months=tuple(int(x) for x in args.target_test_months.split(",") if x),
        normalization=args.normalization,
        graph_mode="distance",
        graph_k=8,
        seed=args.seed,
    )


def schema_mapping(pollutants: list[str]) -> dict[str, dict[str, int]]:
    schema = json.loads((PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json").read_text(encoding="utf-8"))
    input_map = {item["name"]: int(item["index"]) for item in schema["input_features"]}
    target_map = {item["name"]: int(item["index"]) for item in schema["target_pollutants"]}
    out = {}
    for pol in pollutants:
        if pol not in input_map or pol not in target_map:
            raise RuntimeError(f"Pollutant not found uniquely in canonical schema: {pol}")
        out[pol] = {
            "feature_index": input_map[pol],
            "target_index": target_map[pol],
            "scaler_mean_index": input_map[pol],
            "scaler_std_index": input_map[pol],
        }
    return out


class UnivariatePollutantDataset(Dataset):
    def __init__(self, base: Dataset, feature_index: int, target_index: int):
        self.base = base
        self.feature_index = int(feature_index)
        self.target_index = int(target_index)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base[idx])
        item["x"] = item["x"][..., self.feature_index:self.feature_index + 1]
        item["y"] = item["y"][..., self.target_index:self.target_index + 1]
        item["y_target_mask"] = item["y_target_mask"][..., self.target_index:self.target_index + 1]
        return item


def prepare_canonical(args):
    protocol = build_protocol(args)
    raw = {}
    for city in list(protocol.source_cities) + [protocol.target_city]:
        raw[city] = build_graph_artifacts(load_city_raw(city, protocol), protocol)
    preflight = validate_mainmodel_preflight(raw)
    scaler = load_mainmodel_scaler()
    return protocol, raw, scaler, preflight


def build_univariate_datasets(raw, scaler, protocol, pollutant: str, mapping: dict[str, int]):
    datasets = {}
    for city in protocol.source_cities:
        for split in ("train", "val", "test"):
            base = CrossCityWindowDataset(raw[city], scaler, split, protocol, is_target=False)
            datasets[(city, split)] = UnivariatePollutantDataset(base, mapping["feature_index"], mapping["target_index"])
    for split in ("train", "val", "test"):
        base = CrossCityWindowDataset(raw[protocol.target_city], scaler, split, protocol, is_target=True)
        datasets[(protocol.target_city, split)] = UnivariatePollutantDataset(base, mapping["feature_index"], mapping["target_index"])
    return datasets


def make_loader(dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def window_count_report(datasets, protocol) -> dict[str, Any]:
    report = {}
    for city in list(protocol.source_cities) + [protocol.target_city]:
        report[city] = {}
        for split in ("train", "val", "test"):
            key = (city, split)
            if key in datasets:
                report[city][split] = len(datasets[key])
    return report


def canonical_evidence(preflight, datasets, protocol) -> dict[str, Any]:
    counts = window_count_report(datasets, protocol)
    return {
        "canonical_runtime_pass": bool(preflight["passed"]),
        "canonical_hashes": canonical_file_hashes(),
        "window_counts": counts,
        "window_counts_pass": all(counts.get(c, {}).get(s) == EXPECTED_COUNTS[c][s] for c in EXPECTED_COUNTS for s in EXPECTED_COUNTS[c]),
        "scaler_fit_called": False,
        "private_split_logic_called": False,
        "beijing_test_loader_windows": counts.get(protocol.target_city, {}).get("test"),
        "beijing_test_metrics_computed": False,
    }
