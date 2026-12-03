from Airformer.core.data_protocol import AirFormerProtocol
from Airformer.preprocess.station_alignment import validate_city_station_alignment


def test_four_city_station_alignment_is_exact():
    protocol = AirFormerProtocol()
    for city in protocol.source_cities + (protocol.target_city,):
        report = validate_city_station_alignment(city, protocol)
        assert report["num_nodes"] == len(report["station_order"])
        assert report["coordinate_hash"]
        assert report["station_order_hash"]

