from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data_protocol import CROSSCITY_ROOT, CrossCityProtocol
from .graph_builder import gaussian_knn_adjacency, normalize_adjacency, edge_index_from_adj
from .city_loader import station_order_hash


def build_graph_artifacts(city_arrays: dict, protocol: CrossCityProtocol) -> dict:
    city = city_arrays["city"]
    out_dir = CROSSCITY_ROOT / "cache" / "graph_artifacts" / city
    out_dir.mkdir(parents=True, exist_ok=True)
    adj, dist = gaussian_knn_adjacency(city_arrays["coordinates"], protocol.graph_k)
    norm = normalize_adjacency(adj)
    edge_index = edge_index_from_adj(adj)
    np.save(out_dir / "adjacency.npy", adj)
    np.save(out_dir / "normalized_adjacency.npy", norm)
    np.save(out_dir / "distance_matrix.npy", dist)
    np.save(out_dir / "edge_index.npy", edge_index)
    (out_dir / "station_order.json").write_text(json.dumps(city_arrays["station_order"], ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "city": city,
        "graph_mode": protocol.graph_mode,
        "graph_k": min(protocol.graph_k, len(city_arrays["station_order"]) - 1),
        "num_nodes": len(city_arrays["station_order"]),
        "station_order_hash": station_order_hash(city_arrays["station_order"]),
        "adjacency_shape": list(adj.shape),
        "edge_index_shape": list(edge_index.shape),
    }
    (out_dir / "graph_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    city_arrays = dict(city_arrays)
    city_arrays.update({"adjacency": adj, "normalized_adjacency": norm, "edge_index": edge_index, "graph_dir": out_dir})
    return city_arrays

