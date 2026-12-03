from __future__ import annotations

from TransGTR_adapted.data.multisource_round_robin import CityBalancedRoundRobin


def test_round_robin_order() -> None:
    loaders = {"a": [1], "b": [2], "c": [3]}
    rows = list(CityBalancedRoundRobin(loaders, rounds=1))
    assert [row.city for row in rows] == ["a", "b", "c"]

