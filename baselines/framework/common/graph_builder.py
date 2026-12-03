from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_matrix(coords: np.ndarray) -> np.ndarray:
    lon = np.deg2rad(coords[:, 0])
    lat = np.deg2rad(coords[:, 1])
    dlon = lon[:, None] - lon[None, :]
    dlat = lat[:, None] - lat[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    d = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    np.fill_diagonal(d, 0.0)
    return d.astype(np.float32)


def gaussian_knn_adjacency(coords: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    n = coords.shape[0]
    dist = haversine_matrix(coords)
    if n <= 1:
        return np.eye(n, dtype=np.float32), dist
    k_eff = min(k, n - 1)
    nonzero = dist[dist > 0]
    sigma = float(np.median(nonzero)) if nonzero.size else 1.0
    sigma = max(sigma, 1e-6)
    weights = np.exp(-(dist ** 2) / (2 * sigma ** 2)).astype(np.float32)
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        nbrs = np.argsort(dist[i])[1:k_eff + 1]
        adj[i, nbrs] = weights[i, nbrs]
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 1.0)
    return adj, dist


def normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    degree = adj.sum(axis=1)
    inv_sqrt = np.power(np.maximum(degree, 1e-6), -0.5)
    return (inv_sqrt[:, None] * adj * inv_sqrt[None, :]).astype(np.float32)


def edge_index_from_adj(adj: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(adj > 0)
    return np.stack([rows, cols], axis=0).astype(np.int64)

