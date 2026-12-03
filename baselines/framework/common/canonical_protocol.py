from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from .data_protocol import CROSSCITY_ROOT, PROJECT_ROOT
from .scaler import SourceGlobalScaler


CANONICAL_MAINMODEL_FILES = {
    "split_manifest": CROSSCITY_ROOT / "canonical_mainmodel_split_manifest.json",
    "scaler": CROSSCITY_ROOT / "canonical_mainmodel_scaler.npz",
    "scaler_metadata": CROSSCITY_ROOT / "canonical_mainmodel_scaler_metadata.json",
    "feature_schema": CROSSCITY_ROOT / "canonical_mainmodel_feature_schema.json",
    "station_order": CROSSCITY_ROOT / "canonical_mainmodel_station_order.json",
}

DEPRECATED_CANONICAL_FILES = {
    CROSSCITY_ROOT / "canonical_split_manifest.json",
    CROSSCITY_ROOT / "canonical_scaler.npz",
    CROSSCITY_ROOT / "canonical_scaler_metadata.json",
    PROJECT_ROOT / "canonical_split_manifest.json",
    PROJECT_ROOT / "canonical_scaler.npz",
    PROJECT_ROOT / "canonical_scaler_metadata.json",
}

EXPECTED_SPLITS = {
    "宜宾": {
        "source_train": ["2021-01", "2021-02", "2021-03", "2021-04", "2021-05", "2021-06", "2021-07", "2021-08"],
        "source_val": ["2021-09"],
        "source_test_not_used": ["2021-10", "2021-11", "2021-12"],
    },
    "伦敦": {
        "source_train": ["2017-01", "2017-02", "2017-03", "2017-04", "2017-05", "2017-06", "2017-07", "2017-08"],
        "source_val": ["2017-09"],
        "source_test_not_used": ["2017-10", "2017-11", "2017-12"],
    },
    "武汉": {
        "source_train": ["2018-01", "2018-02", "2018-03", "2018-04", "2018-05", "2018-06", "2018-07", "2018-08"],
        "source_val": ["2018-09"],
        "source_test_not_used": ["2018-10", "2018-11", "2018-12"],
    },
    "北京": {
        "target_train": ["2017-01", "2017-02", "2017-03", "2017-04", "2017-05", "2017-06", "2017-07", "2017-08"],
        "target_val": ["2017-09"],
        "target_test": ["2017-10", "2017-11", "2017-12"],
    },
}

EXPECTED_POLLUTANT_MEAN = {
    "PM2.5": 28.6330,
    "PM10": 47.2625,
    "O3": 46.8531,
    "NO2": 37.6231,
}

EXPECTED_POLLUTANT_STD = {
    "PM2.5": 27.2013,
    "PM10": 45.2717,
    "O3": 37.5380,
    "NO2": 25.0921,
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_mainmodel_canonical_paths(*, split_manifest: str | Path | None = None, scaler: str | Path | None = None) -> None:
    requested = [Path(split_manifest)] if split_manifest else []
    requested += [Path(scaler)] if scaler else []
    for path in requested:
        if path.name in {"canonical_split_manifest.json", "canonical_scaler.npz", "canonical_scaler_metadata.json"}:
            raise RuntimeError(
                f"Deprecated canonical protocol path requested: {path}. "
                "Formal runs must use canonical_mainmodel_* artifacts."
            )


def load_mainmodel_manifest() -> dict[str, Any]:
    path = CANONICAL_MAINMODEL_FILES["split_manifest"]
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical main-model split manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_mainmodel_scaler() -> SourceGlobalScaler:
    path = CANONICAL_MAINMODEL_FILES["scaler"]
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical main-model scaler: {path}")
    data = np.load(path, allow_pickle=True)
    return SourceGlobalScaler(
        mean=np.asarray(data["mean"], dtype=np.float32),
        std=np.asarray(data["std"], dtype=np.float32),
        fill_values=np.asarray(data["fill_values"], dtype=np.float32),
    )


def canonical_file_hashes() -> dict[str, str]:
    return {
        key: file_sha256(path)
        for key, path in CANONICAL_MAINMODEL_FILES.items()
        if path.exists()
    }


def split_key_for_city(city: str, split: str, is_target: bool) -> str:
    if is_target:
        return f"target_{split}"
    if split == "test":
        return "source_test_not_used"
    return f"source_{split}"


def canonical_window_starts(city: str, split: str, is_target: bool) -> list[int]:
    manifest = load_mainmodel_manifest()
    split_key = split_key_for_city(city, split, is_target)
    try:
        return [int(x) for x in manifest["cities"][city]["splits"][split_key]["valid_window_start_indices"]]
    except KeyError as exc:
        raise RuntimeError(f"Canonical main-model split missing: city={city}, split={split_key}") from exc


def validate_mainmodel_preflight(raw: dict[str, dict] | None = None) -> dict[str, Any]:
    manifest = load_mainmodel_manifest()
    scaler_meta_path = CANONICAL_MAINMODEL_FILES["scaler_metadata"]
    schema_path = CANONICAL_MAINMODEL_FILES["feature_schema"]
    station_path = CANONICAL_MAINMODEL_FILES["station_order"]
    if not scaler_meta_path.exists() or not schema_path.exists() or not station_path.exists():
        raise FileNotFoundError("Missing one or more canonical_mainmodel metadata files.")
    scaler_meta = json.loads(scaler_meta_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    station = json.loads(station_path.read_text(encoding="utf-8"))

    checks: list[dict[str, Any]] = []
    def add(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    for city, splits in EXPECTED_SPLITS.items():
        add(f"{city}_exists", city in manifest.get("cities", {}), "")
        for split, expected_months in splits.items():
            actual = manifest["cities"][city]["splits"][split]["year_months"]
            add(f"{city}_{split}_year_months", actual == expected_months, {"actual": actual, "expected": expected_months})
    add("beijing_test_valid_window_count", manifest["cities"]["北京"]["splits"]["target_test"]["valid_window_count"] == 2161, manifest["cities"]["北京"]["splits"]["target_test"]["valid_window_count"])
    feature_order = [item["name"] for item in schema["input_features"]]
    add("feature_order", feature_order == [
        "PM2.5", "PM10", "O3", "NO2", "Pressure", "Temperature", "Humidity", "Wind_dir", "Wind_speed", "era5_tp_mm", "era5_rh", "era5_u10", "era5_v10"
    ], feature_order)
    means = scaler_meta["pollutant_mean"]
    stds = scaler_meta.get("pollutant_std", {})
    for pol, expected in EXPECTED_POLLUTANT_MEAN.items():
        add(f"scaler_mean_{pol}", abs(float(means[pol]) - expected) < 5e-3, {"actual": means[pol], "expected_approx": expected})
    for pol, expected in EXPECTED_POLLUTANT_STD.items():
        add(f"scaler_std_{pol}", abs(float(stds[pol]) - expected) < 5e-3, {"actual": stds.get(pol), "expected_approx": expected})
    for city, entry in station["cities"].items():
        add(f"{city}_station_order_matches_adjacency", bool(entry["data_and_adjacency_order_identical"]), "")
        if raw and city in raw:
            actual_order = [unicodedata.normalize("NFKC", str(x)).strip() for x in raw[city]["station_order"]]
            expected_order = [unicodedata.normalize("NFKC", str(x)).strip() for x in entry["station_order"]]
            add(
                f"{city}_runtime_station_order",
                actual_order == expected_order,
                {"actual_first10": actual_order[:10], "expected_first10": expected_order[:10]},
            )
    passed = all(item["passed"] for item in checks)
    return {
        "protocol": "canonical_mainmodel",
        "passed": passed,
        "files": {key: str(path) for key, path in CANONICAL_MAINMODEL_FILES.items()},
        "file_hashes": canonical_file_hashes(),
        "checks": checks,
    }


def write_deprecated_marker() -> dict[str, Any]:
    report = {
        "deprecated": [str(path) for path in DEPRECATED_CANONICAL_FILES],
        "replacement": {key: str(path) for key, path in CANONICAL_MAINMODEL_FILES.items()},
        "status": "deprecated_do_not_use_for_formal_runs",
    }
    (CROSSCITY_ROOT / "canonical_deprecation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in DEPRECATED_CANONICAL_FILES:
        if path.exists():
            sidecar = path.with_suffix(path.suffix + ".deprecated.json")
            sidecar.write_text(json.dumps({"deprecated_file": str(path), "replacement": report["replacement"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
