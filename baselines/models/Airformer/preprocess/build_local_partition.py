import numpy as np


EARTH_RADIUS_KM = 6371.0088

DARTBOARD_CONFIGS = {
    "50": (50.0,),
    "50_200": (50.0, 200.0),
    "50-200": (50.0, 200.0),
    "50_200_500": (50.0, 200.0, 500.0),
    "50-200-500": (50.0, 200.0, 500.0),
}

PARTITION_ALGORITHM = "paper_reimplementation_centered_8_sector"


def canonical_dartboard(name):
    name = str(name)
    if name == "50-200":
        return "50_200"
    if name == "50-200-500":
        return "50_200_500"
    if name not in DARTBOARD_CONFIGS:
        raise ValueError(f"Unsupported AirFormer-Adapted dartboard: {name}")
    return name


def haversine_distance_km(lon1, lat1, lon2, lat2):
    lon1 = np.deg2rad(lon1)
    lat1 = np.deg2rad(lat1)
    lon2 = np.deg2rad(lon2)
    lat2 = np.deg2rad(lat2)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def bearing_degrees(lon1, lat1, lon2, lat2):
    lon1 = np.deg2rad(lon1)
    lat1 = np.deg2rad(lat1)
    lon2 = np.deg2rad(lon2)
    lat2 = np.deg2rad(lat2)
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.rad2deg(np.arctan2(x, y)) + 360.0) % 360.0


def direction_sector(bearing):
    return np.floor(((np.asarray(bearing) + 22.5) % 360.0) / 45.0).astype(np.int64)


def pairwise_distance_and_bearing(coordinates):
    coords = np.asarray(coordinates, dtype=np.float64)
    lon = coords[:, 0]
    lat = coords[:, 1]
    lon1 = lon[:, None]
    lat1 = lat[:, None]
    lon2 = lon[None, :]
    lat2 = lat[None, :]
    distance = haversine_distance_km(lon1, lat1, lon2, lat2)
    bearing = bearing_degrees(lon1, lat1, lon2, lat2)
    np.fill_diagonal(distance, 0.0)
    np.fill_diagonal(bearing, 0.0)
    if not np.allclose(distance, distance.T, atol=1e-5):
        raise RuntimeError("Haversine distance matrix is not symmetric.")
    if not np.isfinite(distance).all() or not np.isfinite(bearing).all():
        raise RuntimeError("Distance or bearing matrix contains NaN/Inf.")
    if np.any(distance < -1e-8):
        raise RuntimeError("Distance matrix contains negative values.")
    return distance.astype(np.float32), bearing.astype(np.float32)


def build_region_index(distance_matrix, bearing_matrix, dartboard="50_200"):
    radii = DARTBOARD_CONFIGS[canonical_dartboard(dartboard)]
    distance = np.asarray(distance_matrix)
    bearing = np.asarray(bearing_matrix)
    if distance.shape != bearing.shape or distance.shape[0] != distance.shape[1]:
        raise ValueError("distance_matrix and bearing_matrix must both be [N, N].")
    num_nodes = distance.shape[0]
    region_index = np.full((num_nodes, num_nodes), -1, dtype=np.int64)
    for center in range(num_nodes):
        region_index[center, center] = 0
        for neighbor in range(num_nodes):
            if center == neighbor:
                continue
            d = float(distance[center, neighbor])
            ring = None
            lower = 0.0
            for ring_id, upper in enumerate(radii):
                if d > lower and d <= upper:
                    ring = ring_id
                    break
                lower = upper
            if ring is None:
                continue
            sector = int(direction_sector(bearing[center, neighbor]))
            region_index[center, neighbor] = 1 + ring * 8 + sector
    return region_index


def assignment_and_mask_from_region_index(region_index, dartboard="50_200"):
    region_index = np.asarray(region_index, dtype=np.int64)
    if region_index.ndim != 2 or region_index.shape[0] != region_index.shape[1]:
        raise ValueError("region_index must be [N, N].")
    num_nodes = region_index.shape[0]
    num_regions = 1 + 8 * len(DARTBOARD_CONFIGS[canonical_dartboard(dartboard)])
    assignment = np.zeros((num_nodes, num_nodes, num_regions), dtype=np.float32)
    mask = np.ones((num_nodes, num_regions), dtype=bool)
    for center in range(num_nodes):
        for region in range(num_regions):
            members = np.flatnonzero(region_index[center] == region)
            if members.size:
                assignment[center, members, region] = 1.0 / float(members.size)
                mask[center, region] = False
    return assignment, mask


def build_paper_dartboard_partition(coordinates, dartboard="50_200"):
    distance, bearing = pairwise_distance_and_bearing(coordinates)
    region_index = build_region_index(distance, bearing, dartboard=dartboard)
    assignment, mask = assignment_and_mask_from_region_index(region_index, dartboard=dartboard)
    report = validate_partition(assignment, mask, region_index, dartboard=dartboard)
    return {
        "distance_matrix": distance,
        "bearing_matrix": bearing,
        "region_index": region_index,
        "assignment": assignment,
        "mask": mask,
        "validation": report,
    }


def validate_partition(assignment, mask, region_index, dartboard="50_200"):
    assignment = np.asarray(assignment)
    mask = np.asarray(mask).astype(bool)
    region_index = np.asarray(region_index)
    num_nodes = region_index.shape[0]
    num_regions = 1 + 8 * len(DARTBOARD_CONFIGS[canonical_dartboard(dartboard)])
    if assignment.shape != (num_nodes, num_nodes, num_regions):
        raise RuntimeError(f"Bad assignment shape: {assignment.shape}")
    if mask.shape != (num_nodes, num_regions):
        raise RuntimeError(f"Bad mask shape: {mask.shape}")
    if not np.isfinite(assignment).all():
        raise RuntimeError("assignment contains NaN/Inf.")
    if np.any(assignment < -1e-8):
        raise RuntimeError("assignment contains negative values.")
    sums = assignment.sum(axis=1)
    nonempty = ~mask
    if not np.allclose(sums[nonempty], 1.0, atol=1e-6):
        raise RuntimeError("Non-empty assignment regions do not sum to 1.")
    if not np.allclose(sums[mask], 0.0, atol=1e-6):
        raise RuntimeError("Empty assignment regions are not all zero.")
    if not np.all(region_index.diagonal() == 0):
        raise RuntimeError("Center nodes are not assigned to center region.")
    if not np.allclose(assignment[np.arange(num_nodes), np.arange(num_nodes), 0], 1.0):
        raise RuntimeError("Center region weights must be 1 for each center node.")
    return {
        "dartboard": canonical_dartboard(dartboard),
        "partition_algorithm": PARTITION_ALGORITHM,
        "num_nodes": int(num_nodes),
        "num_regions": int(num_regions),
        "assignment_shape": list(assignment.shape),
        "mask_shape": list(mask.shape),
        "assignment_nonempty_region_sum_min": float(sums[nonempty].min()) if np.any(nonempty) else 0.0,
        "assignment_nonempty_region_sum_max": float(sums[nonempty].max()) if np.any(nonempty) else 0.0,
        "all_nodes_have_center_region": True,
        "invalid_assignment_values": int(np.sum(~np.isfinite(assignment))),
        "valid": True,
    }

