from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json

from common.canonical_protocol import (
    CANONICAL_MAINMODEL_FILES,
    canonical_file_hashes,
    canonical_window_starts,
    load_mainmodel_manifest,
    load_mainmodel_scaler,
    require_mainmodel_canonical_paths,
    validate_mainmodel_preflight,
)


def load_canonical_manifest() -> dict[str, Any]:
    return load_mainmodel_manifest()


def load_canonical_scaler():
    return load_mainmodel_scaler()


def validate_protocol_hash() -> dict[str, str]:
    return canonical_file_hashes()


def obtain_split_timestamps_or_indices(city: str, split: str, *, is_target: bool) -> list[int]:
    return canonical_window_starts(city, split, is_target)


def validate_feature_schema() -> dict[str, Any]:
    report = validate_mainmodel_preflight()
    failed = [item for item in report["checks"] if item["check"] == "feature_order" and not item["passed"]]
    if failed:
        raise RuntimeError(f"Canonical feature schema validation failed: {failed}")
    return report


def validate_station_order(raw: dict[str, dict] | None = None) -> dict[str, Any]:
    report = validate_mainmodel_preflight(raw)
    failed = [item for item in report["checks"] if "station_order" in item["check"] and not item["passed"]]
    if failed:
        raise RuntimeError(f"Canonical station order validation failed: {failed}")
    return report


def canonical_station_order_for_city(city: str) -> list[str]:
    station_doc = json.loads(CANONICAL_MAINMODEL_FILES["station_order"].read_text(encoding="utf-8"))
    try:
        return list(station_doc["cities"][city]["station_order"])
    except KeyError as exc:
        raise RuntimeError(f"Canonical station order missing for city={city}") from exc


def validate_window_counts(raw: dict[str, dict] | None = None) -> dict[str, Any]:
    report = validate_mainmodel_preflight(raw)
    failed = [
        item for item in report["checks"]
        if ("year_months" in item["check"] or item["check"] == "beijing_test_valid_window_count")
        and not item["passed"]
    ]
    if failed:
        raise RuntimeError(f"Canonical window-count validation failed: {failed}")
    return report


def save_runtime_protocol_evidence(
    path: str | Path,
    *,
    model: str,
    raw: dict[str, dict] | None = None,
    scaler_fit_called: bool = False,
    private_split_logic_called: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = validate_mainmodel_preflight(raw)
    if scaler_fit_called:
        raise RuntimeError("Private scaler fitting is forbidden for canonical_mainmodel formal runs.")
    if private_split_logic_called:
        raise RuntimeError("Private split logic is forbidden for canonical_mainmodel formal runs.")
    manifest = load_mainmodel_manifest()
    station_doc = json.loads(CANONICAL_MAINMODEL_FILES["station_order"].read_text(encoding="utf-8"))

    def split_hash(split_name: str) -> str:
        payload = {}
        for city, entry in manifest["cities"].items():
            for key, split_entry in entry["splits"].items():
                if key.endswith(split_name) or (split_name == "train" and key.endswith("_train")):
                    payload[f"{city}:{key}"] = split_entry.get("valid_window_start_indices", [])
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    evidence = {
        "model": model,
        "manifest_path": str(CANONICAL_MAINMODEL_FILES["split_manifest"]),
        "manifest_hash": canonical_file_hashes().get("split_manifest"),
        "scaler_path": str(CANONICAL_MAINMODEL_FILES["scaler"]),
        "scaler_hash": canonical_file_hashes().get("scaler"),
        "feature_schema_hash": canonical_file_hashes().get("feature_schema"),
        "station_order_hash": canonical_file_hashes().get("station_order"),
        "actual_train_timestamp_hash": split_hash("train"),
        "actual_val_timestamp_hash": split_hash("val"),
        "actual_test_timestamp_hash": split_hash("test"),
        "actual_window_counts": {
            city: {
                split: data["valid_window_count"]
                for split, data in entry["splits"].items()
            }
            for city, entry in manifest["cities"].items()
        },
        "actual_feature_order": [
            "PM2.5", "PM10", "O3", "NO2", "Pressure", "Temperature",
            "Humidity", "Wind_dir", "Wind_speed", "era5_tp_mm",
            "era5_rh", "era5_u10", "era5_v10",
        ],
        "actual_station_order": {
            city: entry.get("station_order", [])
            for city, entry in station_doc.get("cities", {}).items()
        },
        "scaler_fit_called": False,
        "private_split_logic_called": False,
        "preflight_pass": bool(report["passed"]),
        "preflight_report": report,
    }
    if extra:
        evidence.update(extra)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


def reject_deprecated_canonical_path(path: str | Path) -> None:
    require_mainmodel_canonical_paths(split_manifest=path)
