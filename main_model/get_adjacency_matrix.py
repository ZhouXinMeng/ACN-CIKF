import math

import numpy as np
import pandas as pd


EARTH_RADIUS_KM = 6371.0088


def _read_table(path):
    path = str(path)
    lower = path.lower()
    if lower.endswith('.csv'):
        try:
            with open(path, 'rb') as f:
                return pd.read_csv(f, encoding='utf-8-sig')
        except UnicodeDecodeError:
            with open(path, 'rb') as f:
                return pd.read_csv(f, encoding='gbk')
    if lower.endswith(('.xlsx', '.xls')):
        with open(path, 'rb') as f:
            return pd.read_excel(f)
    raise ValueError(f"Unsupported station file format: {path}")


def _first_present_column(df, candidates, table_name):
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"{table_name} missing required columns. Tried {candidates}; got {list(df.columns)}")

def get_bearing(lat1, long1, lat2, long2):
    dLon = (long2 - long1)
    x = math.cos(math.radians(lat2)) * math.sin(math.radians(dLon))
    y = math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) - math.sin(math.radians(lat1)) * math.cos(
        math.radians(lat2)) * math.cos(math.radians(dLon))
    brng = np.arctan2(x, y)  # 计算初始方位角，以弧度值表示
    brng = math.degrees(brng)  # 转化为度
    brng = (brng + 360) % 360  # 确保结果在0-360度范围内
    return brng


def haversine_matrix(lat, lon, radius_km=EARTH_RADIUS_KM):
    """Pairwise great-circle distances (km) between station coordinates.

    Vectorized form of the Haversine formula reported in the paper (Eq.5),
    with R = 6371.0088 km.
    """
    lat = np.radians(np.asarray(lat, dtype=np.float64).ravel())
    lon = np.radians(np.asarray(lon, dtype=np.float64).ravel())
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    return 2.0 * float(radius_km) * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_knn_adjacency(dist_km, k=3):
    """Symmetric k-nearest-neighbour graph with inverse-distance weights.

    Implements the paper's Eqs.(6)-(8):
      Eq.(6) each station selects its k nearest stations (TopK of -d_ij);
      Eq.(7) the selection is symmetrized (i->j or j->i yields an edge);
      Eq.(8) edge weights are 1 / d_ij, and self-loops are left out here
             (they are added later together with the row normalization).

    Returns
    -------
    adj_mx : (N, N) float array of edge weights (1 / distance), 0 elsewhere.
    adj_dist : (N, N) float array keeping the distance only on existing edges.
    """
    dist_km = np.asarray(dist_km, dtype=np.float64)
    num_nodes = int(dist_km.shape[0])
    if num_nodes < 2:
        zeros = np.zeros_like(dist_km)
        return zeros, zeros

    k = max(1, min(int(k), num_nodes - 1))
    # rank[j] = order of station j from nearest to farthest for each station i
    ranked = np.argsort(dist_km, axis=1, kind='stable')
    selected = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for i in range(num_nodes):
        neighbours = [int(j) for j in ranked[i] if int(j) != i][:k]
        selected[i, neighbours] = 1.0

    # Eq.(7): keep the edge if either station selects the other.
    selected = np.maximum(selected, selected.T)
    selected[dist_km <= 0.0] = 0.0  # duplicated coordinates: no self/zero-length edge
    np.fill_diagonal(selected, 0.0)

    adj_dist = np.where(selected > 0.0, dist_km, 0.0)
    adj_mx = np.zeros_like(adj_dist)
    np.divide(1.0, adj_dist, out=adj_mx, where=adj_dist > 0.0)
    return adj_mx, adj_dist


def build_threshold_adjacency(dist_km, dist_threshold=60.0):
    """Legacy distance-threshold graph (kept for reproducing earlier runs)."""
    dist_km = np.asarray(dist_km, dtype=np.float64)
    selected = (dist_km <= float(dist_threshold)) & (dist_km > 0.0)
    np.fill_diagonal(selected, False)
    adj_dist = np.where(selected, dist_km, 0.0)
    adj_mx = np.zeros_like(adj_dist)
    np.divide(1.0, adj_dist, out=adj_mx, where=adj_dist > 0.0)
    return adj_mx, adj_dist


def get_adjacency_matrix(station_file_path, adj_file_path=None, dist_threshold=60,
                         graph_mode='knn', knn_k=3):
    """
    Loads or computes the adjacency matrix and graph attributes for a given set of stations.

    Args:
        station_file_path (str): Path to the station information file (CSV or XLSX).
        adj_file_path (str, optional): Path to a pre-computed adjacency matrix (XLSX).
                                       If None, the matrix is computed from station coordinates.
        dist_threshold (int, optional): Distance threshold in kilometers, only used when
                                        graph_mode='threshold'.
        graph_mode (str, optional): Graph construction rule.
            - 'knn' (default): connect every station to its knn_k nearest stations,
              symmetrize, and weight by inverse distance. Matches Eqs.(6)-(8) of the paper.
            - 'threshold': legacy rule, connect all stations within dist_threshold km.
        knn_k (int, optional): Number of nearest neighbours, default 3.

    Returns:
        tuple: Contains adj_mx (numpy array), edge_index (numpy array),
               edge_attr (numpy array), node_pos (numpy array).
    """
    # --- 1. Load Station Info ---
    try:
        station_df = _read_table(station_file_path)
    except Exception as e:
        raise IOError(f"Could not read station file {station_file_path}: {e}")

    num_sensors = len(station_df)
    lat_col = _first_present_column(station_df, ['\u7eac\u5ea6', 'latitude', 'lat'], station_file_path)
    lon_col = _first_present_column(station_df, ['\u7ecf\u5ea6', 'longitude', 'lon'], station_file_path)

    # Initialize node positions from the station data
    node_pos = np.zeros((num_sensors, 2))
    for i in range(num_sensors):
        node_pos[i, 0] = station_df.loc[i, lat_col]
        node_pos[i, 1] = station_df.loc[i, lon_col]

    # --- 2. Load or Compute Adjacency and Distance Matrices ---
    if adj_file_path:
        print(f"Loading pre-computed adjacency matrix from: {adj_file_path}")
        try:
            # Load the binary adjacency matrix
            binary_adj_mx = pd.read_excel(adj_file_path, header=None).values
            if binary_adj_mx.shape[0] != num_sensors or binary_adj_mx.shape[1] != num_sensors:
                raise ValueError(
                    f"Adjacency matrix shape {binary_adj_mx.shape} does not match number of stations {num_sensors}")

            # Based on the binary matrix, compute the actual distance and weighted distance matrices
            dist = np.zeros((num_sensors, num_sensors))  # distance matrix
            dist_mx = np.zeros((num_sensors, num_sensors))  # weighted distance matrix (1/dist)
            for i in range(num_sensors):
                for j in range(num_sensors):
                    if binary_adj_mx[i, j] > 0:  # If an edge exists in the pre-computed matrix
                        coords1 = station_df.loc[i, lat_col], station_df.loc[i, lon_col]
                        coords2 = station_df.loc[j, lat_col], station_df.loc[j, lon_col]
                        distance = haversine_matrix(
                            np.array([coords1[0], coords2[0]]),
                            np.array([coords1[1], coords2[1]]),
                        )[0, 1]
                        if distance > 0:
                            dist_mx[i, j] = 1 / distance
                        dist[i, j] = distance

            adj_mx = dist_mx.copy()
            adj_dist = dist.copy()

        except Exception as e:
            raise IOError(f"Could not read or process adjacency matrix file {adj_file_path}: {e}")
    else:
        dist = haversine_matrix(node_pos[:, 0], node_pos[:, 1])
        mode = str(graph_mode).strip().lower()
        if mode in {'knn', 'k-nn', 'knn3', '3nn', 'nearest'}:
            print(f"Computing {int(knn_k)}-NN adjacency matrix based on Haversine distance")
            adj_mx, adj_dist = build_knn_adjacency(dist, k=knn_k)
        elif mode == 'threshold':
            print(f"Computing adjacency matrix based on distance threshold: {dist_threshold} km")
            adj_mx, adj_dist = build_threshold_adjacency(dist, dist_threshold)
        else:
            raise ValueError(
                f"Unknown graph_mode='{graph_mode}'. Expected 'knn' or 'threshold'."
            )

    # --- 3. Compute Graph Attributes (Edge Index, Edge Attr) ---
    # This part is common for both cases and is taken directly from the original code.
    import torch
    from torch_geometric.utils import dense_to_sparse

    edge_index, dist_diff = dense_to_sparse(torch.tensor(adj_mx))
    _, dist_adv = dense_to_sparse(torch.tensor(adj_dist))
    edge_index, dist_adv, dist_diff = edge_index.numpy(), dist_adv.numpy(), dist_diff.numpy()

    dist_diff_arr = []
    dist_adv_arr = []
    direc_arr = []

    for i in range(edge_index.shape[1]):
        src, dest = edge_index[0, i], edge_index[1, i]
        src_lat, src_lon = station_df.loc[src, lat_col], station_df.loc[src, lon_col]
        dest_lat, dest_lon = station_df.loc[dest, lat_col], station_df.loc[dest, lon_col]

        dist_diff_km = dist_diff[i,]
        dist_adv_km = dist_adv[i,]
        bearing = get_bearing(src_lat, src_lon, dest_lat, dest_lon)

        dist_diff_arr.append(dist_diff_km)
        dist_adv_arr.append(dist_adv_km)
        direc_arr.append(bearing)

    dist_diff_arr = np.stack(dist_diff_arr)
    dist_adv_arr = np.stack(dist_adv_arr)
    direc_arr = np.stack(direc_arr)
    edge_attr = np.stack([dist_diff_arr, dist_adv_arr, direc_arr], axis=-1)

    return adj_mx, edge_index, edge_attr, node_pos
