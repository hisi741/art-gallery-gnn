"""
Art Gallery Problem - データセット生成パイプライン

自作ランダム多角形を生成し、可視性グラフ・特徴量・最適ガードを計算して保存する。
Unicamp ベンチマークを使う場合は convert_unicamp.py を使用。

使い方:
  python generate_dataset.py --num_polygons 1000 --min_vertices 10 --max_vertices 40
"""

import argparse
import os
import sys
import time
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))

from src.polygon_generator import (
    generate_polar_polygon, generate_comb_polygon,
    generate_random_rectilinear_polygon, get_polygon_info,
)
from src.visibility import (
    build_visibility_graph, compute_visibility_sets,
    compute_visibility_matrix, compute_area_visibility,
)
from src.guard_solver import (
    greedy_guard_placement, ip_guard_placement,
    ip_guard_placement_area, evaluate_guard_set,
)
from src.features import extract_vertex_features, extract_guard_labels, FEATURE_NAMES
from src.dataset_io import save_instance, save_dataset_metadata


def generate_diverse_polygon(idx, min_v=10, max_v=40, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n_vertices = rng.integers(min_v, max_v + 1)
    r = rng.random()

    if r < 0.60:
        radius_std = rng.uniform(2.0, 5.0)
        poly = generate_polar_polygon(
            n_vertices=n_vertices, radius_mean=10.0, radius_std=radius_std,
            seed=int(rng.integers(0, 2**31)),
        )
        method = "polar"
    elif r < 0.75:
        n_teeth = max(2, n_vertices // 4)
        poly = generate_comb_polygon(
            n_teeth=n_teeth, tooth_width=rng.uniform(0.8, 1.5),
            tooth_height=rng.uniform(5.0, 12.0),
        )
        method = "comb"
    elif r < 0.90:
        n_rooms = max(3, n_vertices // 4)
        poly = generate_random_rectilinear_polygon(
            n_rooms=n_rooms, room_size=rng.uniform(3.0, 8.0),
            seed=int(rng.integers(0, 2**31)),
        )
        method = "rectilinear"
    else:
        radius_std = rng.uniform(5.0, 8.0)
        poly = generate_polar_polygon(
            n_vertices=n_vertices, radius_mean=10.0, radius_std=radius_std,
            min_radius=0.5, seed=int(rng.integers(0, 2**31)),
        )
        method = "polar_deep"
    return poly, method


def process_one_instance(poly, method, ip_time_limit=30.0, n_area_samples=200):
    try:
        info = get_polygon_info(poly)
        n = info["n_vertices"]
        if n < 4 or info["area"] < 1e-6:
            return None

        vis_graph = build_visibility_graph(poly)
        vis_sets = compute_visibility_sets(poly)
        vis_matrix = compute_visibility_matrix(poly)
        area_data = compute_area_visibility(poly, vis_matrix, n_samples=n_area_samples)

        greedy_guards = greedy_guard_placement(vis_sets)
        greedy_eval = evaluate_guard_set(greedy_guards, vis_sets)
        if not greedy_eval["fully_covered"]:
            return None

        ip_guards = ip_guard_placement_area(
            area_data["area_vis_sets"], area_data["n_samples"],
            time_limit=ip_time_limit,
        )
        if ip_guards is None:
            ip_guards = greedy_guards

        features = extract_vertex_features(
            poly, vis_graph,
            area_vis_sets=area_data["area_vis_sets"],
            n_area_samples=n_area_samples,
        )
        labels_ip = extract_guard_labels(n, ip_guards)
        labels_greedy = extract_guard_labels(n, greedy_guards)
        coords = np.array(list(poly.exterior.coords)[:-1], dtype=np.float32)

        return {
            "coords": coords, "features": features, "vis_matrix": vis_matrix,
            "guard_labels_ip": labels_ip, "guard_labels_greedy": labels_greedy,
            "metadata": {
                "n_vertices": n, "n_reflex": info["n_reflex"],
                "area": float(info["area"]), "chvatal_bound": info["chvatal_bound"],
                "n_guards_ip": len(ip_guards), "n_guards_greedy": len(greedy_guards),
                "n_vis_edges": vis_graph.number_of_edges(), "method": method,
            },
        }
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Art Gallery Problem - Dataset Generator")
    parser.add_argument("--num_polygons", type=int, default=100)
    parser.add_argument("--min_vertices", type=int, default=8)
    parser.add_argument("--max_vertices", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="data/dataset_v1")
    parser.add_argument("--ip_time_limit", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Generating {args.num_polygons} polygons [{args.min_vertices}, {args.max_vertices}] → {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    saved, attempted = 0, 0
    stats = {"n_vertices_list": [], "n_guards_ip_list": [], "n_guards_greedy_list": [], "method_counts": {}}
    pbar = tqdm(total=args.num_polygons, desc="Generating")

    while saved < args.num_polygons:
        attempted += 1
        poly, method = generate_diverse_polygon(attempted, args.min_vertices, args.max_vertices, rng)
        result = process_one_instance(poly, method, ip_time_limit=args.ip_time_limit)
        if result is None:
            continue

        save_instance(
            args.output_dir, saved, result["coords"], result["features"],
            result["vis_matrix"], result["guard_labels_ip"], result["guard_labels_greedy"],
            result["metadata"],
        )
        meta = result["metadata"]
        stats["n_vertices_list"].append(meta["n_vertices"])
        stats["n_guards_ip_list"].append(meta["n_guards_ip"])
        stats["n_guards_greedy_list"].append(meta["n_guards_greedy"])
        stats["method_counts"][method] = stats["method_counts"].get(method, 0) + 1
        saved += 1
        pbar.update(1)
    pbar.close()

    nv = np.array(stats["n_vertices_list"])
    ng = np.array(stats["n_guards_ip_list"])
    summary = {
        "num_instances": saved, "feature_names": FEATURE_NAMES, "num_features": len(FEATURE_NAMES),
        "vertices": {"min": int(nv.min()), "max": int(nv.max()), "mean": round(float(nv.mean()), 1)},
        "guards_ip": {"min": int(ng.min()), "max": int(ng.max()), "mean": round(float(ng.mean()), 2)},
        "method_counts": stats["method_counts"], "args": vars(args),
    }
    save_dataset_metadata(args.output_dir, summary)
    print(f"Done: {saved} instances, vertices={nv.min()}-{nv.max()}, guards={ng.min()}-{ng.max()}")


if __name__ == "__main__":
    main()
