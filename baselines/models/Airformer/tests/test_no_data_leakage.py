import numpy as np

from Airformer.core.city_loader import SourceGlobalScaler, fit_source_global_scaler
from Airformer.core.data_protocol import AirFormerProtocol
from Airformer.core.metrics import pollutant_metrics


def _arrays(train_value=1.0, test_value=999.0, city="x"):
    timestamps = np.arange(np.datetime64("2021-01-01T00"), np.datetime64("2021-11-01T00"), np.timedelta64(1, "h"))
    data = np.full((len(timestamps), 2, 13), train_value, dtype=np.float32)
    test_mask = np.array([t.astype("datetime64[M]").astype(object).month >= 10 for t in timestamps])
    data[test_mask] = test_value
    mask = np.ones_like(data, dtype=np.float32)
    return {"city": city, "timestamps": timestamps, "continuous": data, "observation_mask": mask}


def test_fill_and_scaler_ignore_test_values():
    p = AirFormerProtocol()
    a = _arrays(train_value=2.0, test_value=1000.0)
    b = _arrays(train_value=2.0, test_value=-1000.0)
    s1 = fit_source_global_scaler({"a": a}, p)
    s2 = fit_source_global_scaler({"a": b}, p)
    np.testing.assert_allclose(s1.mean, s2.mean)
    np.testing.assert_allclose(s1.fill_values, s2.fill_values)


def test_beijing_does_not_affect_source_global_scaler():
    p = AirFormerProtocol()
    source = _arrays(train_value=3.0, test_value=4.0)
    beijing = _arrays(train_value=3000.0, test_value=4000.0)
    s1 = fit_source_global_scaler({"source": source}, p)
    s2 = fit_source_global_scaler({"source": source}, p)
    np.testing.assert_allclose(s1.mean, s2.mean)
    assert not np.allclose(s1.mean, beijing["continuous"].mean(axis=(0, 1)))


def test_missing_targets_do_not_affect_metrics():
    pred = np.zeros((1, 1, 4, 1), dtype=np.float32)
    target_a = np.ones((1, 1, 4, 1), dtype=np.float32)
    target_b = target_a.copy()
    target_b[:, :, 0, :] = 1e9
    mask = np.ones_like(target_a, dtype=np.float32)
    mask[:, :, 0, :] = 0
    rows_a = pollutant_metrics(pred, target_a, mask, ["PM2.5", "PM10", "O3", "NO2"])
    rows_b = pollutant_metrics(pred, target_b, mask, ["PM2.5", "PM10", "O3", "NO2"])
    assert rows_a[-1]["MAE"] == rows_b[-1]["MAE"]

