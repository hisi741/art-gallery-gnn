#!/usr/bin/env python3
"""
置換コスト r(g) の実測計算

定理7 の検証:
  m*_C ≤ m* + (r-1)|M| + SC(V_gap^{(≥2)}, K)

各インスタンスで:
  (1) 各 g ∈ OPT の独占被覆域 U_g を計算
  (2) SC(U_g, K) を IP で解く → r(g)
  (3) V_gap を直接計算し、定理の上界と比較

使い方:
  python compute_replacement_cost.py \
      --data_dir data/agplib_simplerand \
      --model_path checkpoints/v8_A/best_model.pt \
      --multiplier 3
"""

import argparse
import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))


def compute_exclusive_domains(vis_matrix, opt_guards):
    """各OPTガードの独占被覆域 U_g を計算"""
    n = vis_matrix.shape[0]
    rho = np.zeros(n, dtype=int)
    guard_of = {}  # ρ(v)=1 の頂点 → そのガード

    for g in opt_guards:
        for v in range(n):
            if vis_matrix[g, v]:
                rho[v] += 1

    for v in range(n):
        if rho[v] == 1:
            for g in opt_guards:
                if vis_matrix[g, v]:
                    guard_of[v] = g
                    break

    U = defaultdict(list)
    for v, g in guard_of.items():
        U[g].append(v)

    return U, rho


def solve_set_cover_ip(universe, candidates, vis_matrix, time_limit=10.0):
    """universe を candidates の可視性で被覆する最小集合被覆"""
    if not universe:
        return 0, []

    try:
        from pulp import (LpProblem, LpMinimize, LpVariable, LpBinary,
                          lpSum, PULP_CBC_CMD)
    except ImportError:
        return -1, []

    prob = LpProblem("sc", LpMinimize)
    x = {c: LpVariable(f"x_{c}", cat=LpBinary) for c in candidates}
    prob += lpSum(x[c] for c in candidates)

    infeasible = False
    for v in universe:
        covering = [c for c in candidates if vis_matrix[c, v]]
        if not covering:
            return float('inf'), []
        prob += lpSum(x[c] for c in covering) >= 1

    prob.solve(PULP_CBC_CMD(msg=0, timeLimit=time_limit))

    if prob.status == 1:
        selected = [c for c in candidates if x[c].varValue and x[c].varValue > 0.5]
        return len(selected), selected
    return float('inf'), []


def analyze_instance(vis_matrix, opt_guards, candidates, multiplier=3):
    """1インスタンスの完全な置換コスト分析"""
    n = vis_matrix.shape[0]
    m_star = len(opt_guards)
    opt_set = set(opt_guards)
    cand_set = set(candidates[:multiplier * m_star] if len(candidates) > multiplier * m_star
                   else candidates)

    H = opt_set & cand_set
    M = opt_set - cand_set
    K = cand_set - opt_set

    R = len(H) / max(m_star, 1)
    eta = len(M) / max(m_star, 1)

    # 独占被覆域
    U, rho = compute_exclusive_domains(vis_matrix, opt_guards)

    # π_j プロファイル
    pi = defaultdict(int)
    for v in range(n):
        pi[rho[v]] += 1
    pi = {j: count / n for j, count in pi.items()}

    # V_gap の計算
    covered_by_H = set()
    for g in H:
        for v in range(n):
            if vis_matrix[g, v]:
                covered_by_H.add(v)

    V_gap_1 = []  # ρ=1 のミスガードの独占被覆域
    V_gap_2 = []  # ρ≥2 で全ガードがミス

    for v in range(n):
        if v in covered_by_H:
            continue
        if rho[v] == 0:
            continue  # OPT でも被覆されない
        if rho[v] == 1:
            V_gap_1.append(v)
        else:
            # ρ≥2 で全ガードが M に属するか確認
            guards_of_v = [g for g in opt_guards if vis_matrix[g, v]]
            if all(g in M for g in guards_of_v):
                V_gap_2.append(v)

    # 各ミスガードの置換コスト
    replacement_costs = {}
    K_list = list(K)
    for g in M:
        U_g = U.get(g, [])
        if not U_g:
            replacement_costs[g] = {"U_g_size": 0, "r_K": 0, "r_V": 0}
            continue

        r_K, _ = solve_set_cover_ip(U_g, K_list, vis_matrix)
        non_g = [v for v in range(n) if v != g]
        r_V, _ = solve_set_cover_ip(U_g, non_g, vis_matrix)

        replacement_costs[g] = {
            "U_g_size": len(U_g),
            "r_K": r_K,     # K で置換するコスト
            "r_V": r_V,     # V\{g} で置換するコスト（下界参考値）
        }

    # SC(V_gap, K) の計算
    V_gap = V_gap_1 + V_gap_2
    sc_gap = float('inf')
    if V_gap and K_list:
        sc_gap, _ = solve_set_cover_ip(V_gap, K_list, vis_matrix)

    sc_gap_1 = float('inf')
    if V_gap_1 and K_list:
        sc_gap_1, _ = solve_set_cover_ip(V_gap_1, K_list, vis_matrix)

    sc_gap_2 = 0
    if V_gap_2 and K_list:
        sc_gap_2, _ = solve_set_cover_ip(V_gap_2, K_list, vis_matrix)

    # 定理7 の上界
    r_max = max((rc["r_K"] for rc in replacement_costs.values()
                 if rc["r_K"] != float('inf')), default=0)
    r_avg = np.mean([rc["r_K"] for rc in replacement_costs.values()
                     if rc["r_K"] != float('inf') and rc["r_K"] > 0]) if replacement_costs else 0
    sum_r = sum(rc["r_K"] for rc in replacement_costs.values()
                if rc["r_K"] != float('inf'))

    thm7_bound = m_star + (r_max - 1) * len(M) + (sc_gap_2 if sc_gap_2 != float('inf') else len(V_gap_2))
    actual_bound = len(H) + (sc_gap if sc_gap != float('inf') else len(V_gap))

    return {
        "n": n,
        "m_star": m_star,
        "R": round(R, 3),
        "eta": round(eta, 3),
        "|H|": len(H),
        "|M|": len(M),
        "|K|": len(K),
        "pi": {str(k): round(v, 4) for k, v in sorted(pi.items())},
        "|V_gap|": len(V_gap),
        "|V_gap^1|": len(V_gap_1),
        "|V_gap^2|": len(V_gap_2),
        "SC(V_gap, K)": sc_gap,
        "SC(V_gap^1, K)": sc_gap_1,
        "SC(V_gap^2, K)": sc_gap_2,
        "r_max": r_max,
        "r_avg": round(r_avg, 2) if r_avg else 0,
        "sum_r": sum_r,
        "thm7_bound": thm7_bound,
        "m*_C_upper": actual_bound,
        "replacement_details": {str(g): rc for g, rc in replacement_costs.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dirs", nargs="+", required=True)
    parser.add_argument("--class_names", nargs="+", default=None)
    parser.add_argument("--model_path", default="checkpoints/v8_A/best_model.pt")
    parser.add_argument("--multiplier", type=int, default=3)
    parser.add_argument("--max_instances", type=int, default=30)
    parser.add_argument("--output", default="results/replacement_costs.json")
    args = parser.parse_args()

    if args.class_names is None:
        args.class_names = [Path(d).name for d in args.data_dirs]

    # GNN モデルの読み込み（候補生成用）
    try:
        import torch
        from src.dataset_pyg import load_dataset_simple, split_dataset
        from src.model import create_model
        model_loaded = True
    except:
        model_loaded = False
        print("  Warning: Could not load GNN model, using random candidates")

    results = {}

    for data_dir, cls_name in zip(args.data_dirs, args.class_names):
        print(f"\n{'='*60}")
        print(f"  {cls_name}: {data_dir}")
        print(f"{'='*60}")

        instances = sorted(Path(data_dir).glob("instance_*.npz"))[:args.max_instances]
        if not instances:
            print("  No instances found")
            continue

        cls_results = []
        for inst_path in instances:
            data = np.load(str(inst_path), allow_pickle=True)
            vis_matrix = data["vis_matrix"]
            labels = data["guard_labels_ip"]
            n = vis_matrix.shape[0]

            opt_guards = np.where(labels > 0.5)[0].tolist()
            if len(opt_guards) == 0:
                continue

            # 候補の生成（GNN or random）
            if model_loaded:
                try:
                    features = data["features"]
                    # 簡易的にGNNスコアの代わりに特徴量ベースのスコアを使用
                    # （本来はGNNで推論すべきだが、ここでは検証用）
                    scores = features[:, -1]  # area_coverage_ratio を仮スコアとして
                    candidates = np.argsort(-scores).tolist()
                except:
                    candidates = np.random.permutation(n).tolist()
            else:
                candidates = np.random.permutation(n).tolist()

            t0 = time.time()
            result = analyze_instance(vis_matrix, opt_guards, candidates, args.multiplier)
            elapsed = time.time() - t0

            cls_results.append(result)

            if len(cls_results) <= 5 or len(cls_results) % 10 == 0:
                print(f"  Instance {len(cls_results)}: n={result['n']}, m*={result['m_star']}, "
                      f"R={result['R']}, |V_gap|={result['|V_gap|']}, "
                      f"r_max={result['r_max']}, r_avg={result['r_avg']}, "
                      f"SC={result['SC(V_gap, K)']}, time={elapsed:.1f}s")

        if not cls_results:
            continue

        # 集計
        summary = {
            "n_instances": len(cls_results),
            "n_avg": np.mean([r["n"] for r in cls_results]),
            "m_star_avg": np.mean([r["m_star"] for r in cls_results]),
            "R_avg": np.mean([r["R"] for r in cls_results]),
            "eta_avg": np.mean([r["eta"] for r in cls_results]),
            "V_gap_avg": np.mean([r["|V_gap|"] for r in cls_results]),
            "V_gap1_avg": np.mean([r["|V_gap^1|"] for r in cls_results]),
            "V_gap2_avg": np.mean([r["|V_gap^2|"] for r in cls_results]),
            "r_max_avg": np.mean([r["r_max"] for r in cls_results]),
            "r_avg_avg": np.mean([r["r_avg"] for r in cls_results]),
            "SC_avg": np.mean([r["SC(V_gap, K)"] for r in cls_results
                               if r["SC(V_gap, K)"] != float('inf')]),
            "instances": cls_results,
        }

        results[cls_name] = summary

        print(f"\n  Summary for {cls_name}:")
        print(f"    R_avg = {summary['R_avg']:.3f}")
        print(f"    |V_gap| avg = {summary['V_gap_avg']:.1f} "
              f"(^1: {summary['V_gap1_avg']:.1f}, ^≥2: {summary['V_gap2_avg']:.1f})")
        print(f"    r_max avg = {summary['r_max_avg']:.2f}")
        print(f"    r_avg avg = {summary['r_avg_avg']:.2f}")
        print(f"    SC(V_gap,K) avg = {summary['SC_avg']:.2f}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {args.output}")


if __name__ == "__main__":
    main()
