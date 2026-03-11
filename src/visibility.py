"""
可視性グラフ構築モジュール

2頂点間の可視性をライン交差テストで判定し、
可視性グラフ（隣接行列）を構築する。
"""

import numpy as np
import networkx as nx
from shapely.geometry import Polygon, LineString, Point


def _segments_intersect_proper(p1, p2, p3, p4, eps=1e-10):
    """線分 (p1,p2) と (p3,p4) が真に交差するか判定"""
    d1 = (p4[0] - p3[0]) * (p1[1] - p3[1]) - (p4[1] - p3[1]) * (p1[0] - p3[0])
    d2 = (p4[0] - p3[0]) * (p2[1] - p3[1]) - (p4[1] - p3[1]) * (p2[0] - p3[0])
    d3 = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
    d4 = (p2[0] - p1[0]) * (p4[1] - p1[1]) - (p2[1] - p1[1]) * (p4[0] - p1[0])
    if d1 * d2 < -eps and d3 * d4 < -eps:
        return True
    return False


def _is_visible(coords, i, j, poly):
    """頂点 i と j が互いに見えるか判定"""
    n = len(coords)
    if i == j:
        return True
    if abs(i - j) == 1 or abs(i - j) == n - 1:
        return True

    p_i = coords[i]
    p_j = coords[j]
    mid = ((p_i[0] + p_j[0]) / 2, (p_i[1] + p_j[1]) / 2)
    if not poly.contains(Point(mid)) and not poly.boundary.distance(Point(mid)) < 1e-8:
        return False

    for k in range(n):
        k_next = (k + 1) % n
        if k in (i, j) or k_next in (i, j):
            continue
        if _segments_intersect_proper(p_i, p_j, coords[k], coords[k_next]):
            return False
    return True


def build_visibility_graph(poly: Polygon) -> nx.Graph:
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if _is_visible(coords, i, j, poly):
                G.add_edge(i, j)
    return G


def compute_visibility_matrix(poly: Polygon) -> np.ndarray:
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    vis = np.zeros((n, n), dtype=np.int8)
    np.fill_diagonal(vis, 1)
    for i in range(n):
        for j in range(i + 1, n):
            if _is_visible(coords, i, j, poly):
                vis[i, j] = 1
                vis[j, i] = 1
    return vis


def compute_visibility_sets(poly: Polygon) -> dict[int, set[int]]:
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    vis_sets = {i: {i} for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if _is_visible(coords, i, j, poly):
                vis_sets[i].add(j)
                vis_sets[j].add(i)
    return vis_sets


def compute_area_visibility(
    poly: Polygon,
    vis_matrix: np.ndarray,
    n_samples: int = 200,
    seed: int = 42,
) -> dict:
    """面積ベース可視性: ポリゴン内部のサンプル点に対する可視性を計算"""
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    rng = np.random.default_rng(seed)
    minx, miny, maxx, maxy = poly.bounds

    samples = []
    while len(samples) < n_samples:
        pts = rng.uniform(
            [minx, miny], [maxx, maxy],
            size=(n_samples * 3, 2)
        )
        for p in pts:
            if poly.contains(Point(p)):
                samples.append(p)
                if len(samples) >= n_samples:
                    break
    samples = np.array(samples[:n_samples])

    # 各頂点がどのサンプル点を見えるか
    area_vis_sets = {}
    for i in range(n):
        visible = set()
        for s_idx, sp in enumerate(samples):
            line = LineString([coords[i], sp])
            if poly.contains(line) or poly.boundary.distance(Point(sp)) < 1e-8:
                visible.add(s_idx)
            else:
                mid = ((coords[i][0] + sp[0]) / 2, (coords[i][1] + sp[1]) / 2)
                if poly.contains(Point(mid)):
                    blocked = False
                    for k in range(n):
                        k_next = (k + 1) % n
                        if _segments_intersect_proper(
                            coords[i], tuple(sp),
                            coords[k], coords[k_next]
                        ):
                            blocked = True
                            break
                    if not blocked:
                        visible.add(s_idx)
        area_vis_sets[i] = visible

    return {
        "samples": samples,
        "area_vis_sets": area_vis_sets,
        "n_samples": n_samples,
    }
