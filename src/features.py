"""
頂点特徴量抽出モジュール

各頂点について、GNN に入力するための特徴量を計算する。
Phase B で「この頂点はガードに選ばれるべきか」を予測するために使用。

特徴量一覧 (16次元):
  0. interior_angle        : 内角（正規化）
  1. is_reflex             : reflex頂点か（内角 > π）
  2. normalized_x          : 正規化された x 座標
  3. normalized_y          : 正規化された y 座標
  4. dist_to_centroid      : 重心までの距離（正規化）
  5. visibility_degree     : 可視性グラフでの次数
  6. visibility_ratio      : 全頂点中何割が見えるか
  7. local_curvature       : 局所的な曲率（前後の辺の角度変化）
  8. edge_length_prev      : 前の辺の長さ（正規化）
  9. edge_length_next      : 次の辺の長さ（正規化）
  10. is_convex_hull       : 凸包の頂点か
  11. min_vis_distance     : 見える頂点への最短距離（正規化）
  12. max_vis_distance     : 見える頂点への最長距離（正規化）
  13. neighbor_reflex_count: 可視な reflex 頂点の数
  14. area_coverage_ratio  : 面積カバレッジ率
  15. boundary_coverage    : 境界カバレッジ率
"""

import numpy as np
from shapely.geometry import Polygon, MultiPoint
import networkx as nx


def compute_interior_angles(coords: list[tuple]) -> np.ndarray:
    n = len(coords)
    pts = np.array(coords)
    angles = np.zeros(n)
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        if cross < 0:
            angle = 2 * np.pi - angle
        angles[i] = angle
    return angles


def extract_vertex_features(
    poly: Polygon,
    vis_graph: nx.Graph,
    area_vis_sets: dict | None = None,
    n_area_samples: int = 200,
) -> np.ndarray:
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    pts = np.array(coords)

    centroid = np.array([poly.centroid.x, poly.centroid.y])
    bbox = poly.bounds
    bbox_diag = ((bbox[2] - bbox[0])**2 + (bbox[3] - bbox[1])**2)**0.5
    if bbox_diag < 1e-12:
        bbox_diag = 1.0

    convex_hull = MultiPoint(coords).convex_hull
    hull_coords_set = set()
    if convex_hull.geom_type == "Polygon":
        hull_coords_set = {
            (round(c[0], 8), round(c[1], 8))
            for c in convex_hull.exterior.coords
        }

    angles = compute_interior_angles(coords)

    edge_lengths = np.zeros(n)
    for i in range(n):
        edge_lengths[i] = np.linalg.norm(pts[(i + 1) % n] - pts[i])
    edge_len_max = edge_lengths.max() if edge_lengths.max() > 0 else 1.0

    vis_degrees = np.zeros(n)
    min_vis_dist = np.full(n, np.inf)
    max_vis_dist = np.zeros(n)
    for i in range(n):
        neighbors = list(vis_graph.neighbors(i))
        vis_degrees[i] = len(neighbors)
        for j in neighbors:
            d = np.linalg.norm(pts[i] - pts[j])
            min_vis_dist[i] = min(min_vis_dist[i], d)
            max_vis_dist[i] = max(max_vis_dist[i], d)
    min_vis_dist[min_vis_dist == np.inf] = 0

    features = np.zeros((n, 16), dtype=np.float32)

    for i in range(n):
        features[i, 0] = angles[i] / (2 * np.pi)
        features[i, 1] = 1.0 if angles[i] > np.pi else 0.0
        features[i, 2] = (pts[i, 0] - bbox[0]) / (bbox[2] - bbox[0] + 1e-12)
        features[i, 3] = (pts[i, 1] - bbox[1]) / (bbox[3] - bbox[1] + 1e-12)
        features[i, 4] = np.linalg.norm(pts[i] - centroid) / bbox_diag
        features[i, 5] = vis_degrees[i] / (n - 1) if n > 1 else 0
        features[i, 6] = vis_degrees[i] / (n - 1) if n > 1 else 0

        v_prev = pts[i] - pts[(i - 1) % n]
        v_next = pts[(i + 1) % n] - pts[i]
        angle_prev = np.arctan2(v_prev[1], v_prev[0])
        angle_next = np.arctan2(v_next[1], v_next[0])
        curvature = angle_next - angle_prev
        curvature = (curvature + np.pi) % (2 * np.pi) - np.pi
        features[i, 7] = curvature / np.pi

        features[i, 8] = edge_lengths[(i - 1) % n] / edge_len_max
        features[i, 9] = edge_lengths[i] / edge_len_max

        coord_rounded = (round(pts[i, 0], 8), round(pts[i, 1], 8))
        features[i, 10] = 1.0 if coord_rounded in hull_coords_set else 0.0

        features[i, 11] = min_vis_dist[i] / bbox_diag
        features[i, 12] = max_vis_dist[i] / bbox_diag

        reflex_count = 0
        for j in vis_graph.neighbors(i):
            if angles[j] > np.pi:
                reflex_count += 1
        features[i, 13] = reflex_count / (n - 1) if n > 1 else 0

        # 面積・境界カバレッジ
        if area_vis_sets is not None:
            features[i, 14] = len(area_vis_sets.get(i, set())) / n_area_samples
        features[i, 15] = vis_degrees[i] / n if n > 0 else 0

    return features


FEATURE_NAMES = [
    "interior_angle", "is_reflex", "normalized_x", "normalized_y",
    "dist_to_centroid", "visibility_degree", "visibility_ratio",
    "local_curvature", "edge_length_prev", "edge_length_next",
    "is_convex_hull", "min_vis_distance", "max_vis_distance",
    "neighbor_reflex_count", "area_coverage_ratio", "boundary_coverage",
]


def extract_guard_labels(n_vertices: int, optimal_guards: list[int]) -> np.ndarray:
    labels = np.zeros(n_vertices, dtype=np.float32)
    for g in optimal_guards:
        labels[g] = 1.0
    return labels
