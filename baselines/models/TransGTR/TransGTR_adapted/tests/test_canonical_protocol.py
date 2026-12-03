from __future__ import annotations

from TransGTR_adapted.data.canonical_city_dataset import load_canonical_transgtr_data


def test_window_counts() -> None:
    payload = load_canonical_transgtr_data(batch_size=1)
    protocol = payload["protocol"]
    expected_source_train = {protocol.source_cities[0]: 5785, protocol.source_cities[1]: 5785, protocol.source_cities[2]: 5784}
    for city, expected in expected_source_train.items():
        assert len(payload["datasets"][(city, "train")]) == expected
    assert len(payload["datasets"][(protocol.target_city, "test")]) == 2161

