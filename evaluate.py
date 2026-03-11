"""
Art Gallery Problem - GNN → 候補絞り込み → IP パイプライン

Phase B の集大成: Direction A
  1. GNN が全頂点をスコアリング (O(nE) forward pass)
  2. 上位 k 候補に絞り込み (k = multiplier × OPT推定)
  3. k 候補のみで IP を解く (k << n なので高速)
  4. 全カバーできなければフォールバック

利点:
  - 精度: IP なので候補が正しければ最適解
  - 速度: n 頂点の IP → k 頂点の IP に縮小
  - GNN の貢献: 探索空間を 1/5〜1/10 に削減

使い方:
  python pipeline.py --data_dir data/dataset_5k --model_path checkpoints/v5_gat_5k/best_model.pt
  python pipeline.py --data_dir data/dataset_v1 --model_path checkpoints/v5_gat_1k/best_model.pt --multipliers 2,3,5,8
"""

import argparse
import os
import sys
import time
import json
import numpy as np

import torch
from pulp import LpProblem, LpMinimize, LpVariable, LpBinary, lpSum, PULP_CBC_CMD

sys.path.insert(0, os.path.dirname(__file__))

from src.dataset_pyg import load_dataset_simple, split_dataset
from src.model import create_model, greedy_post_process, greedy_post_process_adaptive


# ============================================================
#  IP ソルバー (制限付き候補)
# ============================================================

def solve_ip_restricted(coverage_sets, universe, time_limit=10.0):
    """
    候補集合のみで IP を解く。

    Parameters
    ----------
    coverage_sets : dict {candidate_vertex: set(covered_vertices)}
    universe : set of all vertices that must be covered
    time_limit : float

    Returns
    -------
    guards : list of selected guard vertices
    status : str ('Optimal', 'Feasible', 'Infeasible')
    """
    candidates = list(coverage_sets.keys())
    if not candidates:
        return [], "Infeasible"

    prob = LpProblem("restricted_guard", LpMinimize)
    x = {v: LpVariable(f"x_{v}", cat=LpBinary) for v in candidates}
    prob += lpSum(x[v] for v in candidates)

    for u in universe:
        covering = [v for v in candidates if u in coverage_sets[v]]
        if covering:
            prob += lpSum(x[v] for v in covering) >= 1
        # u がどの候補にもカバーされない → 後でフォールバック

    prob.solve(PULP_CBC_CMD(msg=0, timeLimit=time_limit))

    status = prob.status
    status_str = {1: "Optimal", 0: "NotSolved", -1: "Infeasible", -2: "Unbounded"}.get(status, "Unknown")

    if status == 1 or status == 0:  # Optimal or feasible
        guards = [v for v in candidates if x[v].varValue and x[v].varValue > 0.5]
        return guards, status_str
    return [], status_str


def solve_ip_full(vis_matrix, time_limit=30.0):
    """フル IP (ベースライン比較用)"""
    n = vis_matrix.shape[0]
    coverage = {}
    universe = set(range(n))
    for v in range(n):
        coverage[v] = set(np.where(vis_matrix[v] == 1)[0])
    guards, status = solve_ip_restricted(coverage, universe, time_limit)
    return guards, status


# ============================================================
#  GNN → Filter → IP パイプライン
# ============================================================

def gnn_filter_ip(
    data, model, vis_matrix, multiplier=3, ip_time_limit=10.0, device="cpu"
):
    """
    GNN 候補絞り込み + IP パイプライン

    Returns
    -------
    dict with:
      guards: list of guard vertex indices
      n_candidates: number of candidates passed to IP
      recall_at_k: fraction of true guards in candidate set
      status: IP solver status
      time_gnn: GNN inference time
      time_ip: IP solve time
    """
    n = data.n_vertices

    # 1. GNN スコアリング
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        data_dev = data.to(device)
        logits = model(data_dev)
        scores = torch.sigmoid(logits).cpu().numpy()
    time_gnn = time.time() - t0

    # 2. OPT 推定 (Greedy で)
    greedy_guards = greedy_post_process(scores, vis_matrix)
    opt_estimate = max(len(greedy_guards), 1)

    # 3. 候補数 k
    k = min(int(multiplier * opt_estimate), n)
    k = max(k, opt_estimate + 2)  # 最低でも greedy + 2

    # 4. 上位 k 候補を選択
    top_k = np.argsort(-scores)[:k]
    candidate_set = set(top_k.tolist())

    # 5. カバレッジチェック + フォールバック
    universe = set(range(n))
    total_covered = set()
    for v in candidate_set:
        total_covered |= set(np.where(vis_matrix[v] == 1)[0])

    # カバーできない頂点があれば候補を追加
    uncovered = universe - total_covered
    extra_added = 0
    while uncovered:
        # 未カバー頂点を最も多くカバーする頂点を追加
        best_v, best_count = -1, 0
        for v in range(n):
            if v in candidate_set:
                continue
            count = len(set(np.where(vis_matrix[v] == 1)[0]) & uncovered)
            if count > best_count:
                best_count = count
                best_v = v
        if best_v < 0:
            break
        candidate_set.add(best_v)
        uncovered -= set(np.where(vis_matrix[best_v] == 1)[0])
        extra_added += 1

    # 6. 制限 IP
    coverage_sets = {}
    for v in candidate_set:
        coverage_sets[v] = set(np.where(vis_matrix[v] == 1)[0])

    t1 = time.time()
    guards, status = solve_ip_restricted(coverage_sets, universe, ip_time_limit)
    time_ip = time.time() - t1

    # Recall@k: 真のガード（ラベル）が候補に含まれる割合
    true_guards = set(np.where(data.y.cpu().numpy() == 1)[0])
    if len(true_guards) > 0:
        recall_at_k = len(true_guards & set(top_k.tolist())) / len(true_guards)
    else:
        recall_at_k = 1.0

    return {
        "guards": guards,
        "n_guards": len(guards),
        "n_candidates": len(candidate_set),
        "n_extra": extra_added,
        "recall_at_k": recall_at_k,
        "status": status,
        "time_gnn": time_gnn,
        "time_ip": time_ip,
        "time_total": time_gnn + time_ip,
    }


# ============================================================
#  各手法のラッパー
# ============================================================

def run_degree_greedy(vis_matrix):
    """Degree Greedy (可視性次数順)"""
    t0 = time.time()
    degrees = vis_matrix.sum(axis=1).astype(float)
    guards = greedy_post_process(degrees / max(degrees.max(), 1), vis_matrix)
    return {"guards": guards, "n_guards": len(guards), "time": time.time() - t0}


def run_max_coverage_greedy(vis_matrix):
    """Max-coverage Greedy (各ステップで最大カバー)"""
    t0 = time.time()
    n = vis_matrix.shape[0]
    uncovered = set(range(n))
    guards = []
    while uncovered:
        best_v, best_count = -1, 0
        for v in range(n):
            count = len(set(np.where(vis_matrix[v] == 1)[0]) & uncovered)
            if count > best_count:
                best_count = count
                best_v = v
        if best_v < 0:
            break
        guards.append(best_v)
        uncovered -= set(np.where(vis_matrix[best_v] == 1)[0])
    return {"guards": guards, "n_guards": len(guards), "time": time.time() - t0}


def run_full_ip(vis_matrix, time_limit=30.0):
    """Full IP (全頂点対象)"""
    t0 = time.time()
    guards, status = solve_ip_full(vis_matrix, time_limit)
    return {"guards": guards, "n_guards": len(guards), "time": time.time() - t0, "status": status}


def run_gnn_adaptive(data, model, vis_matrix, alpha=0.1, device="cpu"):
    """GNN + Adaptive Greedy (v5)"""
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        logits = model(data.to(device))
        probs = torch.sigmoid(logits).cpu().numpy()
    guards = greedy_post_process_adaptive(probs, vis_matrix, alpha=alpha)
    return {"guards": guards, "n_guards": len(guards), "time": time.time() - t0}


# ============================================================
#  Recall@k 分析
# ============================================================

def analyze_recall_at_k(model, data_list, device="cpu"):
    """
    各 multiplier での Recall@k を分析。
    「GNN が上位何位までに真のガードを入れられるか」を測定。
    """
    results = {}

    for mult in [2, 3, 4, 5, 8, 10]:
        recalls = []
        for data in data_list:
            model.eval()
            with torch.no_grad():
                logits = model(data.to(device))
                scores = torch.sigmoid(logits).cpu().numpy()

            n = data.n_vertices
            true_guards = set(np.where(data.y.numpy() == 1)[0])
            if len(true_guards) == 0:
                recalls.append(1.0)
                continue

            # Greedy で OPT 推定
            vis = get_vis_matrix(data)
            greedy_g = greedy_post_process(scores, vis)
            k = min(int(mult * len(greedy_g)), n)
            top_k = set(np.argsort(-scores)[:k].tolist())

            recalls.append(len(true_guards & top_k) / len(true_guards))

        results[mult] = {
            "mean_recall": float(np.mean(recalls)),
            "min_recall": float(np.min(recalls)),
            "pct_perfect": float(np.mean([1 if r >= 1.0 else 0 for r in recalls])),
        }

    return results


def get_vis_matrix(data):
    n = data.n_vertices
    vis = np.zeros((n, n), dtype=np.int8)
    ei = data.edge_index.cpu().numpy()
    vis[ei[0], ei[1]] = 1
    np.fill_diagonal(vis, 1)
    return vis


# ============================================================
#  メイン
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="GNN→Filter→IP Pipeline")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True,
                        help="best_model.pt のパス")
    parser.add_argument("--config_path", type=str, default=None,
                        help="config.json のパス (model_path と同ディレクトリなら自動検出)")
    parser.add_argument("--multipliers", type=str, default="2,3,5",
                        help="候補数の倍率 (カンマ区切り)")
    parser.add_argument("--max_instances", type=int, default=200,
                        help="評価するインスタンス数 (フル IP が遅いので)")
    parser.add_argument("--no_split", action="store_true",
                        help="データを分割せず全件を評価用に使う（評価専用データセット用）")
    parser.add_argument("--ip_time_limit", type=float, default=10.0)
    parser.add_argument("--full_ip_time_limit", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    multipliers = [float(m) for m in args.multipliers.split(",")]

    # ---- モデル読み込み ----
    ckpt = torch.load(args.model_path, weights_only=False, map_location=device)

    config_path = args.config_path
    if config_path is None:
        config_path = os.path.join(os.path.dirname(args.model_path), "config.json")

    with open(config_path) as f:
        config = json.load(f)

    model = create_model({
        "in_channels": config.get("in_channels", 16),
        "hidden_channels": config.get("hidden", 64),
        "num_layers": config.get("num_layers", 4),
        "conv_type": config.get("conv_type", "gat"),
        "dropout": config.get("dropout", 0.3),
        "heads": config.get("heads", 4),
        "jk_mode": config.get("jk_mode", "cat"),
    }).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    best_alpha = ckpt.get("alpha", 0.1)
    print(f"  Model loaded: {config.get('conv_type','gat').upper()}, alpha={best_alpha}")

    # ---- データ読み込み ----
    data_list = load_dataset_simple(args.data_dir, label_type=config.get("label_type", "ip"))

    # ablation
    if config.get("ablate_coverage", False):
        for d in data_list:
            if d.x.shape[1] >= 16:
                d.x[:, 14] = 0.0
                d.x[:, 15] = 0.0
        print("  Applied coverage ablation")

    _, _, test_data = split_dataset(data_list, seed=config.get("seed", 42))
    if args.no_split:
        test_data = data_list[:args.max_instances]
    else:
        test_data = test_data[:args.max_instances]
    print(f"  Test instances: {len(test_data)}")

    # ---- Recall@k 分析 ----
    print(f"\n  Recall@k Analysis:")
    print(f"  {'Mult':>5} | {'Mean':>6} | {'Min':>6} | {'100%':>6}")
    print(f"  {'-'*30}")
    recall_results = analyze_recall_at_k(model, test_data, device)
    for mult, r in sorted(recall_results.items()):
        print(f"  {mult:5.0f} | {r['mean_recall']:6.3f} | {r['min_recall']:6.3f} | {r['pct_perfect']*100:5.1f}%")

    # ---- 全手法評価 ----
    print(f"\n  Running pipeline evaluation ({len(test_data)} instances)...")

    all_results = {
        "full_ip": [],
        "max_cov_greedy": [],
        "degree_greedy": [],
        "gnn_adaptive": [],
    }
    for m in multipliers:
        all_results[f"gnn_ip_x{m:.0f}"] = []

    for i, data in enumerate(test_data):
        vis = get_vis_matrix(data)
        label_opt = int(data.y.sum().item())  # エリアカバレッジ最適値（参考）

        # Full IP (頂点カバレッジ) → これを基準にする
        r = run_full_ip(vis, args.full_ip_time_limit)
        vertex_opt = r["n_guards"]  # 頂点カバレッジの最適値
        r["opt"] = vertex_opt
        r["label_opt"] = label_opt
        all_results["full_ip"].append(r)

        # 全手法は vertex_opt を基準に比較
        # Max-coverage Greedy
        r = run_max_coverage_greedy(vis)
        r["opt"] = vertex_opt
        all_results["max_cov_greedy"].append(r)

        # Degree Greedy
        r = run_degree_greedy(vis)
        r["opt"] = vertex_opt
        all_results["degree_greedy"].append(r)

        # GNN + Adaptive Greedy
        r = run_gnn_adaptive(data, model, vis, alpha=best_alpha, device=device)
        r["opt"] = vertex_opt
        all_results["gnn_adaptive"].append(r)

        # GNN → Filter → IP (各 multiplier)
        for m in multipliers:
            r = gnn_filter_ip(data, model, vis, multiplier=m,
                              ip_time_limit=args.ip_time_limit, device=device)
            r["opt"] = vertex_opt
            all_results[f"gnn_ip_x{m:.0f}"].append(r)

        if (i + 1) % 50 == 0 or (i + 1) == len(test_data):
            print(f"    {i+1}/{len(test_data)} done")

    # ---- 集計 ----
    print(f"\n{'='*75}")
    print(f"  RESULTS COMPARISON ({len(test_data)} instances)")
    print(f"{'='*75}")
    print(f"  {'Method':<24} {'Approx':>7} {'Med':>7} {'Opt%':>6} {'Time/inst':>10} {'Note':>12}")
    print(f"  {'-'*68}")

    for name, results in all_results.items():
        approx = [r["n_guards"] / max(r["opt"], 1) for r in results]
        times = [r.get("time", r.get("time_total", 0)) for r in results]

        mean_approx = np.mean(approx)
        med_approx = np.median(approx)
        opt_pct = np.mean([1 if a <= 1.01 else 0 for a in approx])
        mean_time = np.mean(times) * 1000  # ms

        note = ""
        if "gnn_ip" in name:
            mean_cand = np.mean([r["n_candidates"] for r in results])
            mean_recall = np.mean([r["recall_at_k"] for r in results])
            note = f"k={mean_cand:.0f} R={mean_recall:.2f}"

        print(
            f"  {name:<24} {mean_approx:>7.3f} {med_approx:>7.3f} "
            f"{opt_pct*100:>5.0f}% {mean_time:>9.1f}ms {note:>12}"
        )

    # ---- 詳細統計 (GNN+IP) ----
    for m in multipliers:
        key = f"gnn_ip_x{m:.0f}"
        results = all_results[key]
        recalls = [r["recall_at_k"] for r in results]
        extras = [r["n_extra"] for r in results]
        print(f"\n  {key} details:")
        print(f"    Recall@k:  mean={np.mean(recalls):.3f}, min={np.min(recalls):.3f}, "
              f"100%={np.mean([1 if r>=1 else 0 for r in recalls])*100:.0f}%")
        print(f"    Extra candidates: mean={np.mean(extras):.1f}, max={np.max(extras)}")

        # 精度で Full IP と一致する割合
        same_as_ip = 0
        for r, rip in zip(results, all_results["full_ip"]):
            if r["n_guards"] == rip["n_guards"]:
                same_as_ip += 1
        print(f"    Matches Full IP: {same_as_ip}/{len(results)} ({same_as_ip/len(results)*100:.0f}%)")

    # Full IP の速度
    ip_times = [r["time"] for r in all_results["full_ip"]]
    ip_guards = [r["n_guards"] for r in all_results["full_ip"]]
    label_opts = [r.get("label_opt", r["opt"]) for r in all_results["full_ip"]]
    n_verts = [d.n_vertices for d in test_data]
    print(f"\n  Instance stats: vertices mean={np.mean(n_verts):.0f}, "
          f"range=[{np.min(n_verts)}, {np.max(n_verts)}]")
    print(f"  Full IP:   guards mean={np.mean(ip_guards):.1f}, "
          f"time mean={np.mean(ip_times)*1000:.1f}ms, max={np.max(ip_times)*1000:.1f}ms")
    print(f"  Label OPT: guards mean={np.mean(label_opts):.1f} (area-coverage, reference only)")

    # 速度比較表
    print(f"\n  Speed comparison vs Full IP:")
    for m in multipliers:
        key = f"gnn_ip_x{m:.0f}"
        gnn_times = [r.get("time_total", 0) for r in all_results[key]]
        speedup = np.mean(ip_times) / max(np.mean(gnn_times), 1e-6)
        print(f"    {key}: {np.mean(gnn_times)*1000:.1f}ms ({speedup:.1f}x vs Full IP)")

    # 保存
    save_dir = os.path.dirname(args.model_path)
    summary = {
        "n_instances": len(test_data),
        "methods": {},
    }
    for name, results in all_results.items():
        approx = [r["n_guards"] / max(r["opt"], 1) for r in results]
        summary["methods"][name] = {
            "mean_approx": float(np.mean(approx)),
            "median_approx": float(np.median(approx)),
            "optimal_pct": float(np.mean([1 if a <= 1.01 else 0 for a in approx])),
        }

    with open(os.path.join(save_dir, "pipeline_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {save_dir}/pipeline_results.json")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()
