import numpy as np
import pandas as pd


RAW_FEATURE_NAMES = [
    "PM2.5",
    "PM10",
    "O3",
    "NO2",
    "Pressure",
    "Temperature",
    "Humidity",
    "Wind_dir",
    "Wind_speed",
    "era5_tp_mm",
    "era5_rh",
    "era5_u10",
    "era5_v10",
]

CATEGORICAL_FEATURE_NAMES = [
    "wind_direction_category",
    "weather_category",
    "hour_of_day",
    "day_of_week",
]

OFFICIAL_INPUT_FEATURE_NAMES = (
    RAW_FEATURE_NAMES[:11]
    + CATEGORICAL_FEATURE_NAMES
    + RAW_FEATURE_NAMES[11:]
)

WEATHER_FIELD_CANDIDATES = {
    "weather",
    "weather_code",
    "condition",
    "weather_type",
    "天气",
    "天气现象",
    "现象",
    "ww",
    "wcode",
}


def air_embedding_contract():
    return {
        "slice": "inputs[..., 11:15]",
        "features": CATEGORICAL_FEATURE_NAMES,
        "ranges": {
            "wind_direction_category": [0, 10],
            "weather_category": [0, 17],
            "hour_of_day": [0, 23],
            "day_of_week": [0, 6],
        },
        "embedding_dims": {
            "wind_direction_category": 3,
            "weather_category": 4,
            "hour_of_day": 3,
            "day_of_week": 5,
        },
        "status": "supported_adapted_multisource_pretrain_finetune",
        "adaptation": "weather category uses transparent available-data adaptation when official mapping is unavailable.",
    }


def direction_sector_8(values):
    values = np.asarray(values, dtype=np.float32)
    return np.floor(((values + 22.5) % 360.0) / 45.0).astype(np.int64)


def wind_direction_categories(wind_dir, wind_speed, calm_threshold=0.5):
    wind_dir = np.asarray(wind_dir)
    wind_speed = np.asarray(wind_speed)
    categories = np.full(wind_dir.shape, 10, dtype=np.int64)
    finite_dir = np.isfinite(wind_dir.astype(np.float32, copy=False))
    finite_speed = np.isfinite(wind_speed.astype(np.float32, copy=False))
    calm = finite_speed & (wind_speed.astype(np.float32, copy=False) <= calm_threshold)
    directional = finite_dir & finite_speed & ~calm
    categories[directional] = direction_sector_8(wind_dir.astype(np.float32, copy=False)[directional])
    categories[calm] = 8
    return categories


def weather_categories_from_frame(frame, shape, mode="constant_available_unknown", mapping_path=None):
    if mode == "constant_available_unknown":
        return np.zeros(shape, dtype=np.int64), {
            "weather_category_mode": "constant_available_unknown",
            "weather_category_index": 0,
            "weather_information_available": False,
            "weather_category_count": 18,
            "note": "Category 0 is a shared unavailable-weather placeholder, not a sunny-weather label.",
        }
    if mode != "explicit_mapping":
        raise RuntimeError(f"Unsupported weather_category_mode: {mode}")
    if mapping_path is None:
        raise RuntimeError("explicit_mapping weather mode requires weather_mapping_path.")
    columns = {str(col).lower(): col for col in frame.columns}
    present = [columns[name.lower()] for name in WEATHER_FIELD_CANDIDATES if name.lower() in columns]
    if present:
        import json
        from pathlib import Path

        mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
        unknown_index = int(mapping.get("__unknown__", 0))
        values = frame[present[0]].astype(str).fillna("unknown")
        encoded = values.map(lambda value: int(mapping.get(value, unknown_index))).to_numpy(np.int64).reshape(shape)
        if encoded.min() < 0 or encoded.max() > 17:
            raise RuntimeError("Weather explicit mapping produced values outside [0, 17].")
        return encoded, {
            "weather_category_mode": "explicit_field_mapping",
            "weather_information_available": True,
            "weather_field": str(present[0]),
            "weather_mapping_path": str(mapping_path),
            "unknown_index": unknown_index,
        }
    raise RuntimeError("explicit_mapping requested, but no weather field was found.")


CITY_TIMEZONES = {
    "北京": "Asia/Shanghai",
    "宜宾": "Asia/Shanghai",
    "武汉": "Asia/Shanghai",
    "伦敦": "Europe/London",
}


def normalize_city_timestamps(timestamps, city_name, timestamp_semantics="local"):
    index = pd.DatetimeIndex(pd.to_datetime(timestamps))
    if timestamp_semantics == "local":
        return index, False
    if timestamp_semantics == "utc":
        timezone = CITY_TIMEZONES.get(city_name)
        if timezone is None:
            raise RuntimeError(f"No timezone configured for {city_name}")
        return index.tz_localize("UTC").tz_convert(timezone).tz_localize(None), True
    raise RuntimeError(f"Unsupported timestamp_semantics: {timestamp_semantics}")


def local_time_categories(timestamps, city_name=None, timestamp_semantics="local"):
    index, _ = normalize_city_timestamps(timestamps, city_name or "", timestamp_semantics)
    return index.hour.to_numpy(np.int64), index.dayofweek.to_numpy(np.int64)


def build_official_view_tensor(raw_tensor, categorical_features):
    raw_tensor = np.asarray(raw_tensor)
    categorical_features = np.asarray(categorical_features)
    if raw_tensor.shape[-1] != len(RAW_FEATURE_NAMES):
        raise ValueError(f"Expected {len(RAW_FEATURE_NAMES)} raw features, got {raw_tensor.shape[-1]}")
    if categorical_features.shape[-1] != len(CATEGORICAL_FEATURE_NAMES):
        raise ValueError("Expected four AirFormer categorical features.")
    official = np.concatenate(
        [raw_tensor[..., :11], categorical_features.astype(raw_tensor.dtype), raw_tensor[..., 11:]],
        axis=-1,
    )
    if official.shape[-1] != 17:
        raise AssertionError("AirFormer official raw-view tensor must have 17 channels.")
    return official.astype(np.float32)


def validate_official_view_tensor(official):
    official = np.asarray(official)
    if official.shape[-1] != 17:
        raise RuntimeError(f"Expected raw official input dim 17, got {official.shape[-1]}")
    ranges = [(11, 0, 10), (12, 0, 17), (13, 0, 23), (14, 0, 6)]
    for idx, low, high in ranges:
        values = official[..., idx]
        if values.min() < low or values.max() > high:
            raise RuntimeError(f"Categorical channel {idx} outside [{low}, {high}].")
    return True
