import numpy as np

from Airformer.preprocess.build_local_partition import (
    assignment_and_mask_from_region_index,
    build_region_index,
    direction_sector,
    haversine_distance_km,
    validate_partition,
)


def test_direction_sector_geometry():
    bearings = np.array([0, 45, 90, 135, 180, 225, 270, 315], dtype=np.float32)
    np.testing.assert_array_equal(direction_sector(bearings), np.arange(8))


def test_dartboard_boundaries_and_assignment():
    distance = np.array(
        [
            [0, 50, 50.01, 200, 200.01, 500, 500.01],
            [50, 0, 10, 60, 210, 400, 600],
            [50.01, 10, 0, 70, 220, 410, 600],
            [200, 60, 70, 0, 230, 420, 600],
            [200.01, 210, 220, 230, 0, 430, 600],
            [500, 400, 410, 420, 430, 0, 600],
            [500.01, 600, 600, 600, 600, 600, 0],
        ],
        dtype=np.float32,
    )
    bearing = np.zeros_like(distance)
    region_index = build_region_index(distance, bearing, dartboard="50_200_500")
    assert region_index[0, 1] == 1
    assert region_index[0, 2] == 9
    assert region_index[0, 3] == 9
    assert region_index[0, 4] == 17
    assert region_index[0, 5] == 17
    assert region_index[0, 6] == -1
    assignment, mask = assignment_and_mask_from_region_index(region_index, dartboard="50_200_500")
    report = validate_partition(assignment, mask, region_index, dartboard="50_200_500")
    assert report["valid"] is True
    assert np.allclose(assignment[0, 0, 0], 1.0)
    sums = assignment.sum(axis=1)
    np.testing.assert_allclose(sums[~mask], 1.0, atol=1e-6)
    np.testing.assert_allclose(sums[mask], 0.0, atol=1e-6)


def test_haversine_is_symmetric_and_zero_diagonal():
    lon = np.array([[0.0], [1.0]])
    lat = np.array([[0.0], [1.0]])
    d01 = haversine_distance_km(lon[0], lat[0], lon[1], lat[1])
    d10 = haversine_distance_km(lon[1], lat[1], lon[0], lat[0])
    np.testing.assert_allclose(d01, d10, rtol=1e-6)
    np.testing.assert_allclose(haversine_distance_km(lon[0], lat[0], lon[0], lat[0]), 0.0)

