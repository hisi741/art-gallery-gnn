"""
Unicamp Art Gallery Benchmark → npz 変換スクリプト

Unicamp データセットのフォーマット:
  1行のテキストファイル:
    N  x1_num/x1_den y1_num/y1_den  x2_num/x2_den y2_num/y2_den  ...

  座標は有理数 (int/int) で表現される。
  穴ありの場合: 境界の後に穴の数と各穴の頂点列が続く。

使い方:
  # 1. Unicamp サイトからインスタンスをダウンロード・展開
  #    https://www.ic.unicamp.br/~cid/Problem-instances/Art-Gallery/AGPVG/index.html
  #
  # 2. 変換実行
  python convert_unicamp.py \\
      --input_dir data/unicamp_raw/simplerand/ \\
      --output_dir data/unicamp_simple/ \\
      --polygon_class simple \\
      --ip_time_limit 120

  # 複数クラスをまとめて変換
  for cls in simplerand orthorand rvk spike; do
      python convert_unicamp.py \\
          --input_dir "data/unicamp_raw/$cls/" \\
          --output_dir "data/unicamp_$cls/" \\
          --polygon_class "$cls" \\
          --ip_time_limit 120 \\
          --max_vertices 500
  done

対応するポリゴンクラス:
  - simplerand   : Random simple polygons
  - orthorand    : Random orthogonal polygons
  - rvk          : Random von Koch polygons
  - spike        : Spike polygons (TU Braunschweig)
  - cvk          : Complete von Koch polygons
"""

import argparse
import os
import sys
import re
import time
import json
import traceback
import numpy as np
from pathlib import Path
from fractions import Fraction

sys.path.insert(0, os.path.dirname(__file__))

from shapely.geometry import Polygon

from src.visibility import (
    build_visibility_graph,
    compute_visibility_matrix,
    compute_visibility_sets,
    compute_area_visibility,
)
from src.guard_solver import (
    greedy_guard_placement,
    ip_guard_placement,
    ip_guard_placement_area,
    evaluate_guard_set,
)
from src.features import extract_vertex_features, extract_guard_labels, FEATURE_NAMES
from src.dataset_io import save_instance, save_dataset_metadata


def parse_unicamp_file(filepath: str) -> list[list[tuple[float, float]]]:
    """
    Unicamp フォーマットのファイルを解析する。

    Returns:
        list of rings: [boundary, hole1, hole2, ...]
        各 ring は [(x, y), ...] の座標リスト
    """
    with open(filepath, "r") as f:
        content = f.read().strip()

    # トークン分割
    tokens = content.split()
    pos = 0

    def next_int():
        nonlocal pos
        val = int(tokens[pos])
        pos += 1
        return val

    def next_fraction():
        nonlocal pos
        s = tokens[pos]
        pos += 1
        if "/" in s:
            parts = s.split("/")
            return float(Fraction(int(parts[0]), int(parts[1])))
        else:
            return float(s)

    rings = []

    # 境界
    n_boundary = next_int()
    boundary = []
    for _ in range(n_boundary):
        x = next_fraction()
        y = next_fraction()
        boundary.append((x, y))
    rings.append(boundary)

    # 穴（あれば）
    if pos < len(tokens):
        try:
            n_holes = next_int()
            for _ in range(n_holes):
                n_hole = next_int()
                hole = []
                for _ in range(n_hole):
                    x = next_fraction()
                    y = next_fraction()
                    hole.append((x, y))
                rings.append(hole)
        except (IndexError, ValueError):
            pass  # 穴なし

    return rings


def process_unicamp_instance(
    filepath: str,
    polygon_class: str,
    ip_time_limit: float = 120.0,
    n_area_samples: int = 200,
    max_vertices: int = 1000,
    min_vertices: int = 4,
) -> dict | None:
    """1つの Unicamp ファイルを処理して npz 用データを返す"""
    try:
        rings = parse_unicamp_file(filepath)
        boundary = rings[0]
        n = len(boundary)

        if n < min_vertices:
            print(f"    Skip {filepath}: too few vertices ({n} < {min_vertices})")
            return None
        if n > max_vertices:
            print(f"    Skip {filepath}: too many vertices ({n} > {max_vertices})")
            return None

        # 穴ありポリゴンは今のところスキップ（vertex guard 用）
        if len(rings) > 1:
            print(f"    Skip {filepath}: has holes ({len(rings)-1})")
            return None

        # Shapely Polygon を構築
        poly = Polygon(boundary)
        if not poly.is_valid:
            from shapely.validation import make_valid
            poly = make_valid(poly)
            if poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda p: p.area)

        if poly.area < 1e-10:
            print(f"    Skip {filepath}: zero area")
            return None

        # 反時計回りに統一
        if not poly.exterior.is_ccw:
            poly = Polygon(list(poly.exterior.coords)[::-1])

        coords = list(poly.exterior.coords)[:-1]
        n = len(coords)

        print(f"    Processing {Path(filepath).name}: {n} vertices ... ", end="", flush=True)
        t0 = time.time()

        # 可視性グラフ
        vis_graph = build_visibility_graph(poly)
        vis_sets = compute_visibility_sets(poly)
        vis_matrix = compute_visibility_matrix(poly)
        t_vis = time.time() - t0

        # 面積ベース可視性
        area_data = compute_area_visibility(poly, vis_matrix, n_samples=n_area_samples)

        # ガード配置: Greedy
        greedy_guards = greedy_guard_placement(vis_sets)
        greedy_eval = evaluate_guard_set(greedy_guards, vis_sets)
        if not greedy_eval["fully_covered"]:
            print(f"SKIP (greedy failed)")
            return None

        # ガード配置: IP (vertex coverage)
        ip_guards = ip_guard_placement(vis_sets, time_limit=ip_time_limit)
        if ip_guards is None:
            ip_guards = greedy_guards

        # ガード配置: IP (area coverage)
        ip_area_guards = ip_guard_placement_area(
            area_data["area_vis_sets"], area_data["n_samples"],
            time_limit=ip_time_limit,
        )
        if ip_area_guards is None:
            ip_area_guards = ip_guards

        # 特徴量抽出
        features = extract_vertex_features(
            poly, vis_graph,
            area_vis_sets=area_data["area_vis_sets"],
            n_area_samples=n_area_samples,
        )

        # ラベル
        labels_ip = extract_guard_labels(n, ip_area_guards)
        labels_greedy = extract_guard_labels(n, greedy_guards)

        coords_arr = np.array(coords, dtype=np.float32)
        t_total = time.time() - t0

        print(f"done ({t_total:.1f}s, vis={t_vis:.1f}s, "
              f"g_ip={len(ip_area_guards)}, g_greedy={len(greedy_guards)})")

        return {
            "coords": coords_arr,
            "features": features,
            "vis_matrix": vis_matrix,
            "guard_labels_ip": labels_ip,
            "guard_labels_greedy": labels_greedy,
            "metadata": {
                "n_vertices": n,
                "polygon_class": polygon_class,
                "source_file": Path(filepath).name,
                "n_guards_ip_area": len(ip_area_guards),
                "n_guards_ip_vertex": len(ip_guards),
                "n_guards_greedy": len(greedy_guards),
                "n_vis_edges": vis_graph.number_of_edges(),
                "area": float(poly.area),
                "guards_ip_area": ip_area_guards,
                "guards_ip_vertex": ip_guards,
                "guards_greedy": greedy_guards,
            },
        }

    except Exception as e:
        print(f"    ERROR {filepath}: {e}")
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Unicamp Art Gallery Benchmark → npz 変換"
    )
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="Unicamp インスタンスファイルのディレクトリ",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="変換後の npz ファイルの出力先",
    )
    parser.add_argument(
        "--polygon_class", type=str, default="simple",
        help="ポリゴンクラス名 (simple, ortho, rvk, spike, cvk)",
    )
    parser.add_argument(
        "--ip_time_limit", type=float, default=120.0,
        help="IP ソルバの制限時間（秒）",
    )
    parser.add_argument(
        "--max_vertices", type=int, default=500,
        help="変換する最大頂点数",
    )
    parser.add_argument(
        "--min_vertices", type=int, default=4,
        help="変換する最小頂点数",
    )
    parser.add_argument(
        "--n_area_samples", type=int, default=200,
        help="面積カバレッジ用サンプル数",
    )
    parser.add_argument(
        "--max_instances", type=int, default=None,
        help="変換するインスタンス数の上限",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  Unicamp Art Gallery Benchmark Converter")
    print("=" * 70)
    print(f"  Input:    {args.input_dir}")
    print(f"  Output:   {args.output_dir}")
    print(f"  Class:    {args.polygon_class}")
    print(f"  Max V:    {args.max_vertices}")
    print(f"  Min V:    {args.min_vertices}")
    print(f"  IP limit: {args.ip_time_limit}s")
    print("=" * 70)

    # 入力ファイルの検出
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {input_dir}")
        sys.exit(1)

    # Unicamp ファイルの拡張子は様々（.pol, .instance, 拡張子なし等）
    files = sorted([
        f for f in input_dir.iterdir()
        if f.is_file() and not f.name.startswith(".")
        and f.suffix not in {".csv", ".md", ".txt", ".tar", ".gz", ".tgz"}
    ])

    if not files:
        print(f"ERROR: No instance files found in {input_dir}")
        print(f"  (Looking for files without .csv/.md/.txt/.tar/.gz extensions)")
        sys.exit(1)

    if args.max_instances:
        files = files[:args.max_instances]

    print(f"\n  Found {len(files)} instance files\n")

    os.makedirs(args.output_dir, exist_ok=True)
    t_start = time.time()
    saved = 0
    skipped = 0

    stats = {
        "n_vertices_list": [],
        "n_guards_ip_list": [],
        "n_guards_greedy_list": [],
    }

    for filepath in files:
        result = process_unicamp_instance(
            str(filepath),
            polygon_class=args.polygon_class,
            ip_time_limit=args.ip_time_limit,
            n_area_samples=args.n_area_samples,
            max_vertices=args.max_vertices,
            min_vertices=args.min_vertices,
        )

        if result is None:
            skipped += 1
            continue

        save_instance(
            save_dir=args.output_dir,
            instance_id=saved,
            coords=result["coords"],
            features=result["features"],
            vis_matrix=result["vis_matrix"],
            guard_labels_ip=result["guard_labels_ip"],
            guard_labels_greedy=result["guard_labels_greedy"],
            metadata=result["metadata"],
        )

        meta = result["metadata"]
        stats["n_vertices_list"].append(meta["n_vertices"])
        stats["n_guards_ip_list"].append(meta["n_guards_ip_area"])
        stats["n_guards_greedy_list"].append(meta["n_guards_greedy"])
        saved += 1

    t_total = time.time() - t_start

    # サマリー
    if saved > 0:
        nv = np.array(stats["n_vertices_list"])
        ng_ip = np.array(stats["n_guards_ip_list"])
        ng_gr = np.array(stats["n_guards_greedy_list"])

        summary = {
            "source": "unicamp",
            "polygon_class": args.polygon_class,
            "num_instances": saved,
            "num_skipped": skipped,
            "total_time_sec": round(t_total, 2),
            "feature_names": FEATURE_NAMES,
            "num_features": len(FEATURE_NAMES),
            "vertices": {
                "min": int(nv.min()), "max": int(nv.max()),
                "mean": round(float(nv.mean()), 1),
            },
            "guards_ip": {
                "min": int(ng_ip.min()), "max": int(ng_ip.max()),
                "mean": round(float(ng_ip.mean()), 2),
            },
            "guards_greedy": {
                "min": int(ng_gr.min()), "max": int(ng_gr.max()),
                "mean": round(float(ng_gr.mean()), 2),
            },
        }
        save_dataset_metadata(args.output_dir, summary)

        print(f"\n{'='*70}")
        print(f"  CONVERSION COMPLETE")
        print(f"{'='*70}")
        print(f"  Saved:    {saved} instances")
        print(f"  Skipped:  {skipped}")
        print(f"  Time:     {t_total:.1f}s ({t_total/max(saved,1):.1f}s/instance)")
        print(f"  Output:   {args.output_dir}/")
        print(f"\n  Vertices: {nv.min()}-{nv.max()} (mean={nv.mean():.1f})")
        print(f"  Guards:   {ng_ip.min()}-{ng_ip.max()} (mean={ng_ip.mean():.2f})")
        print(f"{'='*70}")
    else:
        print(f"\n  No instances converted (all skipped).")


if __name__ == "__main__":
    main()
