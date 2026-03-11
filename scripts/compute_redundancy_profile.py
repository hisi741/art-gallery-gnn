#!/usr/bin/env python3
"""
被覆冗長度プロファイル π_j の計算

各インスタンスの OPT から ρ(v) = |{g ∈ OPT : v ∈ Vis(g)}| を計算し、
π_j = |{v : ρ(v) = j}| / n を集計する。

定理C2 の検証に使用:
  |V_gap| ≤ n · Σ π_j · η^j

使い方:
  python compute_redundancy_profile.py --data_dir data/agplib_simplerand
  python compute_redundancy_profile.py --data_dirs data/agplib_simplerand data/agplib_orthorand data/agplib_rvk --class_names simplerand orthorand rvk
"""

import argparse
import os
import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict


def compute_redundancy(vis_matrix, opt_guards):
    """各頂点の被覆冗長度 ρ(v) を計算"""
    n = vis_matrix.shape[0]
    rho = np.zeros(n, dtype=int)
    for g in opt_guards:
        visible = np.where(vis_matrix[g] > 0)[0]
        rho[visible] += 1
    return rho


def compute_pi_profile(rho):
    """冗長度プロファイル π_j を計算"""
    n = len(rho)
    max_rho = int(rho.max())
    pi = {}
    for j in range(0, max_rho + 1):
        count = np.sum(rho == j)
        if count > 0:
            pi[j] = count / n
    return pi


def predict_v_gap(pi, eta, n):
    """定理C2 による |V_gap| の上界予測"""
    v_gap = 0
    for j, pj in pi.items():
        if j >= 1:
            v_gap += pj * (eta ** j)
    return n * v_gap


def compute_actual_v_gap(vis_matrix, opt_guards, hit_guards):
    """実際の |V_gap| を計算（H = hit_guards が被覆しない頂点数）"""
    n = vis_matrix.shape[0]
    covered = np.zeros(n, dtype=bool)
    for g in hit_guards:
        visible = np.where(vis_matrix[g] > 0)[0]
        covered[visible] = True
    return np.sum(~covered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dirs", nargs="+", required=True)
    parser.add_argument("--class_names", nargs="+", default=None)
    parser.add_argument("--model_path", default="checkpoints/v8_A/best_model.pt")
    parser.add_argument("--output", default="results/redundancy_profile.json")
    parser.add_argument("--max_instances", type=int, default=100)
    args = parser.parse_args()

    if args.class_names is None:
        args.class_names = [Path(d).name for d in args.data_dirs]

    results = {}

    for data_dir, cls_name in zip(args.data_dirs, args.class_names):
        print(f"\n{'='*60}")
        print(f"  {cls_name}: {data_dir}")
        print(f"{'='*60}")

        instances = sorted(Path(data_dir).glob("instance_*.npz"))[:args.max_instances]
        if not instances:
            print(f"  No instances found")
            continue

        all_rho_avg = []
        all_pi = defaultdict(list)
        all_n = []
        all_m_star = []
        all_delta = []

        for inst_path in instances:
            data = np.load(str(inst_path), allow_pickle=True)
            vis_matrix = data["vis_matrix"]
            labels_ip = data["guard_labels_ip"]
            n = vis_matrix.shape[0]

            opt_guards = np.where(labels_ip > 0.5)[0].tolist()
            m_star = len(opt_guards)

            if m_star == 0:
                continue

            # ρ(v) 計算
            rho = compute_redundancy(vis_matrix, opt_guards)
            pi = compute_pi_profile(rho)
            rho_avg = rho.mean()

            # 可視性不均一度
            degrees = vis_matrix.sum(axis=1)
            delta = degrees.max() / max(degrees.min(), 1)

            all_rho_avg.append(rho_avg)
            all_n.append(n)
            all_m_star.append(m_star)
            all_delta.append(delta)

            for j, pj in pi.items():
                all_pi[j].append(pj)

        if not all_rho_avg:
            continue

        # クラス平均の集計
        avg_pi = {}
        for j in sorted(all_pi.keys()):
            # 存在しないインスタンスでは π_j = 0 として平均
            vals = all_pi[j] + [0] * (len(all_rho_avg) - len(all_pi[j]))
            avg_pi[j] = float(np.mean(vals))

        cls_result = {
            "n_instances": len(all_rho_avg),
            "n_avg": float(np.mean(all_n)),
            "m_star_avg": float(np.mean(all_m_star)),
            "gamma_avg": float(np.mean(all_m_star) / np.mean(all_n)),
            "rho_avg": float(np.mean(all_rho_avg)),
            "delta_avg": float(np.mean(all_delta)),
            "pi_profile": avg_pi,
        }

        # 理論予測 vs 実測の準備
        eta_values = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
        predictions = {}
        for eta in eta_values:
            v_gap_pred = predict_v_gap(avg_pi, eta, np.mean(all_n))
            predictions[f"eta={eta:.2f}"] = {
                "V_gap_upper_bound": round(v_gap_pred, 1),
                "approx_ratio_upper": round(1 + v_gap_pred / (np.mean(all_m_star) * np.mean(all_n) / np.mean(all_n)), 4),
            }
        cls_result["theoretical_predictions"] = predictions

        results[cls_name] = cls_result

        # 表示
        print(f"\n  Instances: {cls_result['n_instances']}")
        print(f"  n_avg: {cls_result['n_avg']:.0f}")
        print(f"  m*_avg: {cls_result['m_star_avg']:.1f}")
        print(f"  γ_avg: {cls_result['gamma_avg']:.4f}")
        print(f"  ρ_avg: {cls_result['rho_avg']:.2f}")
        print(f"  Δ_avg: {cls_result['delta_avg']:.1f}")
        print(f"\n  被覆冗長度プロファイル π_j:")
        for j in sorted(avg_pi.keys()):
            if avg_pi[j] > 0.001:
                bar = "█" * int(avg_pi[j] * 50)
                print(f"    π_{j}: {avg_pi[j]:.3f}  {bar}")

        print(f"\n  理論予測 (定理C2):")
        print(f"    η      | V_gap上界 | 近似比上界")
        print(f"    -------|----------|----------")
        for eta in eta_values:
            p = predictions[f"eta={eta:.2f}"]
            print(f"    {eta:.2f}   | {p['V_gap_upper_bound']:>7.1f}  | {p['approx_ratio_upper']:.4f}")

    # 保存
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: {args.output}")


if __name__ == "__main__":
    main()
