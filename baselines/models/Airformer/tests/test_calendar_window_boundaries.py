import numpy as np

from Airformer.core.city_loader import window_start_indices


def test_cross_month_windows_are_excluded():
    ts = np.arange(np.datetime64("2021-08-31T12"), np.datetime64("2021-09-02T12"), np.timedelta64(1, "h"))
    train, train_stats = window_start_indices(ts, lag=12, pre_len=12, months=range(1, 9))
    val, val_stats = window_start_indices(ts, lag=12, pre_len=12, months=[9])
    assert len(train) == 0
    assert len(val) > 0
    for start in val:
        months = [v.astype("datetime64[M]").astype(object).month for v in ts[start:start + 24]]
        assert set(months) == {9}
    assert train_stats["num_windows_removed_split_crossing"] > 0


def test_time_gap_windows_are_excluded():
    ts = np.arange(np.datetime64("2021-09-01T00"), np.datetime64("2021-09-03T00"), np.timedelta64(1, "h"))
    ts = np.delete(ts, 10)
    starts, stats = window_start_indices(ts, lag=12, pre_len=12, months=[9])
    assert stats["num_windows_removed_time_gap"] > 0
    for start in starts:
        diffs = np.diff(ts[start:start + 24].astype("datetime64[h]"))
        assert np.all(diffs == np.timedelta64(1, "h"))

