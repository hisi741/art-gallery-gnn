"""
多角形生成モジュール

3種類のランダム多角形を生成する:
  - polar: 極座標ベースのランダム多角形
  - comb: 櫛形多角形（worst-case用）
  - rectilinear: 直交多角形
"""

import numpy as np
from shapely.geometry import Polygon
from shapely.validation import make_valid


def generate_polar_polygon(
    n_vertices: int = 20,
    radius_mean: float = 10.0,
    radius_std: float = 3.0,
    min_radius: float = 1.0,
    seed: int | None = None,
) -> Polygon:
    rng = np.random.default_rng(seed)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n_vertices))
    radii = rng.normal(radius_mean, radius_std, n_vertices)
    radii = np.clip(radii, min_radius, radius_mean * 3)
    coords = [(r * np.cos(a), r * np.sin(a)) for r, a in zip(radii, angles)]
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = make_valid(poly)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: p.area)
    if poly.exterior.is_ccw is False:
        poly = Polygon(list(poly.exterior.coords)[::-1])
    return poly


def generate_comb_polygon(
    n_teeth: int = 5,
    tooth_width: float = 1.0,
    tooth_height: float = 8.0,
    base_height: float = 2.0,
) -> Polygon:
    coords = [(0, 0)]
    for i in range(n_teeth):
        x_start = i * tooth_width * 2
        coords.append((x_start, 0))
        coords.append((x_start, tooth_height))
        coords.append((x_start + tooth_width, tooth_height))
        coords.append((x_start + tooth_width, 0))
    total_width = n_teeth * tooth_width * 2
    coords.append((total_width, 0))
    coords.append((total_width, -base_height))
    coords.append((0, -base_height))
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = make_valid(poly)
    if poly.exterior.is_ccw is False:
        poly = Polygon(list(poly.exterior.coords)[::-1])
    return poly


def generate_random_rectilinear_polygon(
    n_rooms: int = 5,
    room_size: float = 5.0,
    seed: int | None = None,
) -> Polygon:
    rng = np.random.default_rng(seed)
    from shapely.ops import unary_union
    from shapely.geometry import box

    boxes = []
    x, y = 0.0, 0.0
    for _ in range(n_rooms):
        w = rng.uniform(room_size * 0.5, room_size * 1.5)
        h = rng.uniform(room_size * 0.5, room_size * 1.5)
        boxes.append(box(x, y, x + w, y + h))
        direction = rng.choice(["right", "up", "down"])
        if direction == "right":
            x += w * rng.uniform(0.3, 0.7)
        elif direction == "up":
            y += h * rng.uniform(0.3, 0.7)
        else:
            y -= h * rng.uniform(0.3, 0.7)

    union = unary_union(boxes)
    if union.geom_type == "MultiPolygon":
        union = max(union.geoms, key=lambda p: p.area)
    poly = Polygon(union.exterior.coords)
    if poly.exterior.is_ccw is False:
        poly = Polygon(list(poly.exterior.coords)[::-1])
    return poly


def get_polygon_info(poly: Polygon) -> dict:
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    pts = np.array(coords)
    n_reflex = 0
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        if cross < 0:
            n_reflex += 1
    return {
        "n_vertices": n,
        "n_reflex": n_reflex,
        "area": poly.area,
        "chvatal_bound": n // 3,
    }
