import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Airformer.core.data_protocol import (
    AirFormerProtocol,
    CATEGORICAL_EMBEDDING_DIM,
    CATEGORICAL_RAW_CHANNEL_COUNT,
    MODEL_START_CONV_INPUT_DIM,
    RAW_OFFICIAL_INPUT_DIM,
    STATUS_SUPPORTED,
)
from Airformer.preprocess.build_airformer_features import (
    OFFICIAL_INPUT_FEATURE_NAMES,
    RAW_FEATURE_NAMES,
    air_embedding_contract,
    build_official_view_tensor,
    local_time_categories,
    normalize_city_timestamps,
    validate_official_view_tensor,
    weather_categories_from_frame,
    wind_direction_categories,
)
from Airformer.preprocess.build_local_partition import (
    PARTITION_ALGORITHM,
    build_paper_dartboard_partition,
    canonical_dartboard,
)
from Airformer.preprocess.station_alignment import (
    find_city_files,
    read_table,
    station_order_hash,
    coordinate_hash,
    write_alignment_report,
)


PREPROCESS_CODE_VERSION = "airformer_adapted_v2_protocol_fix"


def _sha_array(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def _file_fingerprint(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _timestamp_column(frame):
    candidates = ["utc_time", "timestamp", "datetime", "time", "date", "日期", "时间"]
    lowered = {str(col).lower(): col for col in frame.columns}
    for name in candidates:
        if name.lower() in lowered:
            return lowered[name.lower()]
    raise RuntimeError(f"Cannot find timestamp column in {list(frame.columns)}")


def _build_dense_city_tensor(frame, station_order, features):
    ts_col = _timestamp_column(frame)
    if "stationId" not in frame.columns:
        raise RuntimeError("AirFormer city data must contain stationId.")
    frame = frame.copy()
    frame["stationId"] = frame["stationId"].astype(str).str.strip()
    frame[ts_col] = pd.to_datetime(frame[ts_col])
    timestamps = np.array(sorted(frame[ts_col].dropna().unique()), dtype="datetime64[ns]")
    station_index = {station: i for i, station in enumerate(station_order)}
    time_index = {pd.Timestamp(ts).to_datetime64(): i for i, ts in enumerate(timestamps)}
    data = np.full((len(timestamps), len(station_order), len(features)), np.nan, dtype=np.float32)
    observation_mask = np.zeros((len(timestamps), len(station_order), len(features)), dtype=np.float32)
    for feature_id, feature in enumerate(features):
        if feature not in frame.columns:
            raise RuntimeError(f"Missing feature {feature!r} in city data.")
        sub = frame[[ts_col, "stationId", feature]].dropna(subset=[ts_col, "stationId"])
        for row in sub.itertuples(index=False):
            t = time_index.get(pd.Timestamp(row[0]).to_datetime64())
            n = station_index.get(str(row[1]).strip())
            if t is None or n is None:
                continue
            value = row[2]
            if pd.notna(value):
                data[t, n, feature_id] = float(value)
                observation_mask[t, n, feature_id] = 1.0
    for feature_id, feature in enumerate(features):
        if np.isnan(data[:, :, feature_id]).all():
            raise RuntimeError(f"Feature {features[feature_id]} is entirely missing.")
    return timestamps, data, observation_mask


def _categorical_features(frame, timestamps, station_order, continuous_data, weather_category_mode, calm_threshold, city_name, timestamp_semantics, weather_mapping_path=None):
    feature_index = {name: i for i, name in enumerate(RAW_FEATURE_NAMES)}
    wind = wind_direction_categories(
        continuous_data[..., feature_index["Wind_dir"]],
        continuous_data[..., feature_index["Wind_speed"]],
        calm_threshold=calm_threshold,
    )
    weather, weather_meta = weather_categories_from_frame(
        frame,
        shape=(len(timestamps), len(station_order)),
        mode=weather_category_mode,
        mapping_path=weather_mapping_path,
    )
    hour, weekday = local_time_categories(timestamps, city_name=city_name, timestamp_semantics=timestamp_semantics)
    hour = np.broadcast_to(hour[:, None], wind.shape).astype(np.int64)
    weekday = np.broadcast_to(weekday[:, None], wind.shape).astype(np.int64)
    categorical = np.stack([wind, weather, hour, weekday], axis=-1).astype(np.int64)
    return categorical, weather_meta


def build_city_artifacts(
    city_name,
    output_root=None,
    protocol=None,
    dartboard="50_200",
    weather_category_mode="constant_available_unknown",
    weather_mapping_path=None,
    timestamp_semantics="local",
    calm_wind_speed_threshold=0.5,
    force_rebuild=False,
):
    protocol = protocol or AirFormerProtocol()
    output_root = Path(output_root or Path(__file__).resolve().parents[1] / "cache" / "airformer_artifacts")
    city_dir = output_root / city_name
    city_dir.mkdir(parents=True, exist_ok=True)
    alignment = write_alignment_report(city_name, city_dir, protocol)
    station_order = alignment["station_order"]
    coordinates = alignment["coordinates"] if "coordinates" in alignment else np.load(city_dir / "station_coordinates.npy")
    data_file, station_file = find_city_files(protocol.data_root, city_name, protocol.features)
    frame = read_table(data_file)
    timestamps, continuous, observation_mask = _build_dense_city_tensor(frame, station_order, RAW_FEATURE_NAMES)
    local_timestamps, timezone_conversion_applied = normalize_city_timestamps(timestamps, city_name, timestamp_semantics)
    categorical, weather_meta = _categorical_features(
        frame,
        timestamps,
        station_order,
        continuous,
        weather_category_mode=weather_category_mode,
        weather_mapping_path=weather_mapping_path,
        calm_threshold=calm_wind_speed_threshold,
        city_name=city_name,
        timestamp_semantics=timestamp_semantics,
    )
    official_raw = build_official_view_tensor(continuous, categorical)
    validate_official_view_tensor(official_raw)
    partition = build_paper_dartboard_partition(coordinates, dartboard=dartboard)
    data_mask = np.ones((continuous.shape[0], continuous.shape[1]), dtype=np.float32)

    np.save(city_dir / "continuous_data.npy", continuous.astype(np.float32))
    np.save(city_dir / "continuous_observation_mask.npy", observation_mask.astype(np.float32))
    np.save(city_dir / "pollutant_target_mask.npy", observation_mask[..., :4].astype(np.float32))
    np.save(city_dir / "official_raw_input.npy", official_raw.astype(np.float32))
    np.save(city_dir / "data_mask.npy", data_mask)
    np.save(city_dir / "timestamps.npy", timestamps.astype("datetime64[ns]"))
    np.save(city_dir / "normalized_local_timestamps.npy", local_timestamps.to_numpy().astype("datetime64[ns]"))
    np.save(city_dir / "distance_matrix.npy", partition["distance_matrix"])
    np.save(city_dir / "bearing_matrix.npy", partition["bearing_matrix"])
    np.save(city_dir / "region_index.npy", partition["region_index"])
    np.save(city_dir / "assignment.npy", partition["assignment"])
    np.save(city_dir / "mask.npy", partition["mask"])
    np.save(city_dir / "wind_category.npy", categorical[..., 0])
    np.save(city_dir / "weather_category.npy", categorical[..., 1])
    np.save(city_dir / "hour_category.npy", categorical[..., 2])
    np.save(city_dir / "weekday_category.npy", categorical[..., 3])

    sums = partition["assignment"].sum(axis=1)
    nonempty = ~partition["mask"]
    validation = {
        "city": city_name,
        "num_nodes": int(continuous.shape[1]),
        "num_timestamps": int(continuous.shape[0]),
        "station_order_hash": station_order_hash(station_order),
        "coordinate_hash": coordinate_hash(coordinates),
        "dartboard": canonical_dartboard(dartboard),
        "num_regions": int(partition["assignment"].shape[-1]),
        "assignment_shape": list(partition["assignment"].shape),
        "mask_shape": list(partition["mask"].shape),
        "assignment_nonempty_region_sum_min": float(sums[nonempty].min()),
        "assignment_nonempty_region_sum_max": float(sums[nonempty].max()),
        "all_nodes_have_center_region": bool(np.all(partition["region_index"].diagonal() == 0)),
        "invalid_assignment_values": int(np.sum(~np.isfinite(partition["assignment"]))),
        "wind_category_min": int(categorical[..., 0].min()),
        "wind_category_max": int(categorical[..., 0].max()),
        "weather_category_min": int(categorical[..., 1].min()),
        "weather_category_max": int(categorical[..., 1].max()),
        "hour_min": int(categorical[..., 2].min()),
        "hour_max": int(categorical[..., 2].max()),
        "weekday_min": int(categorical[..., 3].min()),
        "weekday_max": int(categorical[..., 3].max()),
        "raw_official_input_dim": RAW_OFFICIAL_INPUT_DIM,
        "model_start_conv_input_dim": MODEL_START_CONV_INPUT_DIM,
        "valid": True,
        "original_missing_mask_preserved": True,
    }
    metadata = {
        "city": city_name,
        "status": STATUS_SUPPORTED,
        "display_name": "AirFormer-Adapted",
        "alignment_valid": True,
        "num_nodes": int(continuous.shape[1]),
        "num_timestamps": int(continuous.shape[0]),
        "air_embedding_contract": air_embedding_contract(),
        "continuous_feature_names": RAW_FEATURE_NAMES,
        "official_input_feature_names": OFFICIAL_INPUT_FEATURE_NAMES,
        "continuous_feature_count": len(RAW_FEATURE_NAMES),
        "raw_official_input_dim": RAW_OFFICIAL_INPUT_DIM,
        "categorical_raw_channel_count": CATEGORICAL_RAW_CHANNEL_COUNT,
        "categorical_embedding_dim": CATEGORICAL_EMBEDDING_DIM,
        "model_start_conv_input_dim": MODEL_START_CONV_INPUT_DIM,
        "partition_source": "paper_reimplementation",
        "partition_algorithm": PARTITION_ALGORITHM,
        "dartboard": canonical_dartboard(dartboard),
        "distance_formula": "haversine",
        "direction_sector_offset_degrees": 22.5,
        "wind_category_mode": "8_direction_plus_calm_variable_missing",
        "wind_category_count": 11,
        "calm_threshold_mps": calm_wind_speed_threshold,
        **weather_meta,
        "timestamp_semantics": timestamp_semantics,
        "cache_key": {
            "data_file": _file_fingerprint(data_file),
            "station_file": _file_fingerprint(station_file),
            "features": RAW_FEATURE_NAMES,
            "dartboard": canonical_dartboard(dartboard),
            "wind_category_mode": "8_direction_plus_calm_variable_missing",
            "weather_category_mode": weather_meta["weather_category_mode"],
            "weather_mapping_hash": None,
            "timestamp_semantics": timestamp_semantics,
            "timezone_conversion_applied": timezone_conversion_applied,
            "preprocess_code_version": PREPROCESS_CODE_VERSION,
        },
        "artifact_hashes": {
            "assignment": _sha_array(partition["assignment"]),
            "mask": _sha_array(partition["mask"].astype(np.uint8)),
            "region_index": _sha_array(partition["region_index"]),
            "station_order": station_order_hash(station_order),
        },
    }
    (city_dir / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (city_dir / "validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata
