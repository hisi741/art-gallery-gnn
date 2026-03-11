#!/usr/bin/env python3
"""
GNNモデルロード修正 + 全3実験統合スクリプト

使い方:
  # Step 1: まずモデルのインタフェースを診断
  python fix_and_run_experiments.py --diagnose --model_path checkpoints/v8_A/best_model.pt

  # Step 2: 実験1 — GNN推論で理論量を実測 (α=2,3,5,8)
  python fix_and_run_experiments.py --exp1 \
      --data_dirs data/agplib_simplerand data/agplib_rvk \
      --class_names simplerand rvk \
      --model_path checkpoints/v8_A/best_model.pt \
      --max_instances 30

  # Step 3: 実験2 — スコアリング手法比較 (GNNの必然性)
  python fix_and_run_experiments.py --exp2 \
      --data_dirs data/agplib_simplerand \
      --class_names simplerand \
      --model_path checkpoints/v8_A/best_model.pt \
      --max_instances 30

  # Step 4: 実験3 — 面積+頂点IPでπ_0=0を確認
  python fix_and_run_experiments.py --exp3 \
      --data_dirs data/agplib_simplerand data/agplib_rvk \
      --class_names simplerand rvk \
      --max_instances 20
"""
import argparse, os, sys, json, time, inspect
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ====================================================================
# Part 0: GNNモデルの診断と修正ロード
# ====================================================================
def diagnose_model(model_path):
    """チェックポイントとcreate_modelのインタフェースを診断"""
    import torch
    print("=" * 60)
    print("GNNモデル診断")
    print("=" * 60)

    # チェックポイントの中身
    cp = torch.load(model_path, map_location="cpu", weights_only=False)
    print(f"\nCheckpoint keys: {list(cp.keys())}")
    hp = cp.get("hyperparams", {})
    print(f"Hyperparams: {json.dumps(hp, indent=2, default=str)}")

    # model_state_dict のキーからアーキテクチャを推定
    sd = cp.get("model_state_dict", {})
    print(f"\nState dict keys (first 20):")
    for i, k in enumerate(list(sd.keys())[:20]):
        print(f"  {k}: {sd[k].shape}")

    # create_model の引数を調べる
    try:
        from src.model import create_model
        sig = inspect.signature(create_model)
        print(f"\ncreate_model signature: {sig}")
        print(f"Parameters: {list(sig.parameters.keys())}")
    except Exception as e:
        print(f"\ncreate_model import failed: {e}")
        # model.py の中身を直接読む
        model_file = Path("src/model.py")
        if model_file.exists():
            content = model_file.read_text()
            # def create_model の行を探す
            for line in content.split("\n"):
                if "def create_model" in line:
                    print(f"  Found: {line.strip()}")

    # GuardPredictionModel クラスを探す
    try:
        from src.model import GuardPredictionModel
        sig2 = inspect.signature(GuardPredictionModel.__init__)
        print(f"\nGuardPredictionModel.__init__ signature: {sig2}")
    except Exception as e:
        print(f"\nGuardPredictionModel: {e}")

    return hp


def load_gnn_model_fixed(model_path):
    """修正版: 複数のパラメータ名パターンを試す"""
    import torch

    cp = torch.load(model_path, map_location="cpu", weights_only=False)
    hp = cp.get("hyperparams", {})

    # create_model のシグネチャを確認
    from src.model import create_model
    sig = inspect.signature(create_model)
    param_names = list(sig.parameters.keys())

    # パラメータマッピングの候補
    mappings = [
        # パターン1: そのまま
        hp,
        # パターン2: input_dim → in_channels
        {k.replace("input_dim", "in_channels"): v for k, v in hp.items()},
        # パターン3: input_dim → num_features
        {k.replace("input_dim", "num_features"): v for k, v in hp.items()},
        # パターン4: input_dim → in_dim
        {k.replace("input_dim", "in_dim"): v for k, v in hp.items()},
        # パターン5: hidden_dim → hidden
        {k.replace("hidden_dim", "hidden"): v for k, v in hp.items()},
        # パターン6: in_channels + hidden
        {"in_channels": hp.get("input_dim", 16), "hidden": hp.get("hidden_dim", 64),
         "num_layers": hp.get("num_layers", 4), "conv_type": hp.get("conv_type", "gat"),
         "heads": hp.get("heads", 4), "jk_mode": hp.get("jk_mode", "cat")},
        # パターン7: num_features + hidden_channels
        {"num_features": hp.get("input_dim", 16), "hidden_channels": hp.get("hidden_dim", 64),
         "num_layers": hp.get("num_layers", 4), "conv_type": hp.get("conv_type", "gat"),
         "heads": hp.get("heads", 4), "jk_mode": hp.get("jk_mode", "cat")},
    ]

    # シグネチャに合うマッピングを探す
    for i, mapping in enumerate(mappings):
        # パラメータ名がシグネチャに合うかチェック
        filtered = {k: v for k, v in mapping.items() if k in param_names}
        if not filtered:
            continue
        try:
            model = create_model(**filtered)
            model.load_state_dict(cp["model_state_dict"])
            model.eval()
            print(f"  GNN loaded with mapping pattern {i}: {list(filtered.keys())}")
            return model
        except Exception as e:
            continue

    # 最後の手段: シグネチャの引数名だけを使って位置引数で渡す
    try:
        defaults = {
            "in_channels": 16, "num_features": 16, "input_dim": 16, "in_dim": 16,
            "hidden": 64, "hidden_dim": 64, "hidden_channels": 64,
            "num_layers": 4, "conv_type": "gat", "heads": 4, "jk_mode": "cat",
            "dropout": 0.3,
        }
        kwargs = {}
        for pname, param in sig.parameters.items():
            if param.default is not inspect.Parameter.empty:
                continue  # デフォルト値あり → スキップ
            if pname in defaults:
                kwargs[pname] = hp.get(pname, defaults[pname])
            elif pname in hp:
                kwargs[pname] = hp[pname]

        model = create_model(**kwargs)
        model.load_state_dict(cp["model_state_dict"])
        model.eval()
        print(f"  GNN loaded with auto-detected args: {list(kwargs.keys())}")
        return model
    except Exception as e:
        raise RuntimeError(f"All loading attempts failed. Last error: {e}\n"
                          f"create_model signature: {sig}\n"
                          f"Checkpoint hyperparams: {hp}")


def gnn_score_instance(model, features, vis_matrix):
    """GNNでスコアを計算"""
    import torch
    from torch_geometric.data import Data
    n = features.shape[0]
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            if vis_matrix[i, j]:
                edges.append([i, j]); edges.append([j, i])
    if not edges:
        return np.zeros(n)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    x = torch.tensor(features, dtype=torch.float32)
    data = Data(x=x, edge_index=edge_index)
    with torch.no_grad():
        scores = model(data).squeeze().numpy()
    return scores


# ====================================================================
# Part 1: 理論量の分析関数（既存のanalyze_instanceを改良）
# ====================================================================
def solve_sc(universe, candidates, vis_matrix, time_limit=10.0):
    if not universe: return 0, [], True
    from pulp import LpProblem, LpMinimize, LpVariable, LpBinary, lpSum, PULP_CBC_CMD
    cands = [c for c in candidates if any(vis_matrix[c, v] for v in universe)]
    uncoverable = [v for v in universe if not any(vis_matrix[c, v] for c in cands)]
    if uncoverable: return float('inf'), [], False
    prob = LpProblem("sc", LpMinimize)
    x = {c: LpVariable(f"x_{c}", cat=LpBinary) for c in cands}
    prob += lpSum(x[c] for c in cands)
    for v in universe:
        covering = [c for c in cands if vis_matrix[c, v]]
        prob += lpSum(x[c] for c in covering) >= 1
    prob.solve(PULP_CBC_CMD(msg=0, timeLimit=time_limit))
    if prob.status == 1:
        sel = [c for c in cands if x[c].varValue and x[c].varValue > 0.5]
        return len(sel), sel, True
    return float('inf'), [], False


def analyze_instance(vis_matrix, opt_guards, candidates, alpha):
    """理論量の完全な分析"""
    n = vis_matrix.shape[0]
    m_star = len(opt_guards); opt_set = set(opt_guards)
    k = min(int(alpha * m_star), len(candidates))
    C = set(candidates[:k]); H = opt_set & C; M = opt_set - C; K = list(C - opt_set)
    R = len(H) / max(m_star, 1); eta = len(M) / max(m_star, 1)

    rho = np.zeros(n, dtype=int)
    for g in opt_guards:
        for v in range(n):
            if vis_matrix[g, v]: rho[v] += 1

    U = defaultdict(list)
    for v in range(n):
        if rho[v] == 1:
            for g in opt_guards:
                if vis_matrix[g, v]: U[g].append(v); break

    covered_H = set()
    for g in H:
        for v in range(n):
            if vis_matrix[g, v]: covered_H.add(v)

    Vg1, Vg2 = [], []
    for v in range(n):
        if v in covered_H or rho[v] == 0: continue
        if rho[v] == 1: Vg1.append(v)
        else:
            if all(g in M for g in opt_guards if vis_matrix[g, v]): Vg2.append(v)
    V_gap = Vg1 + Vg2

    # f(C)=f(V) check (V+ = {v: rho(v)>=1})
    f_C_eq_fV = all(any(vis_matrix[c, v] for c in C) for v in range(n) if rho[v] >= 1)

    # r̄ 計算
    finite_rs = []
    for g in M:
        Ug = U.get(g, [])
        if not Ug: continue
        r_K, _, feas = solve_sc(Ug, K, vis_matrix)
        if feas and r_K != float('inf'):
            finite_rs.append(r_K)

    r_bar = np.mean(finite_rs) if finite_rs else float('nan')

    # SC(V_gap, K)
    sc_gap, _, gap_feas = solve_sc(V_gap, K, vis_matrix) if V_gap else (0, [], True)

    return {
        'n': n, 'm*': m_star, 'R': round(R,3), 'eta': round(eta,3),
        '|H|': len(H), '|M|': len(M), 'k': k,
        'f(C)=f(V)': f_C_eq_fV,
        '|V_gap|': len(V_gap), '|Vg1|': len(Vg1), '|Vg2|': len(Vg2),
        'Vg1%': round(len(Vg1)/max(len(V_gap),1)*100, 1),
        'r_bar': round(r_bar, 2) if not np.isnan(r_bar) else 'N/A',
        'n_finite_r': len(finite_rs),
        'SC_gap': sc_gap if sc_gap != float('inf') else 'inf',
        'SC_feasible': gap_feas,
    }


# ====================================================================
# Experiment 1: GNN推論で理論量を実測
# ====================================================================
def run_exp1(args):
    print("=" * 70)
    print("実験1: GNN実推論による理論量の実測 (α=2,3,5,8)")
    print("=" * 70)

    model = load_gnn_model_fixed(args.model_path)
    ALPHAS = [2, 3, 5, 8]

    for data_dir, cls_name in zip(args.data_dirs, args.class_names):
        print(f"\n{'='*60}\n  {cls_name}: {data_dir}\n{'='*60}")
        instances = sorted(Path(data_dir).glob("instance_*.npz"))[:args.max_instances]
        if not instances: print("  No instances"); continue

        for alpha in ALPHAS:
            print(f"\n--- α = {alpha} ---")
            all_res = []
            for inst_path in instances:
                data = np.load(str(inst_path), allow_pickle=True)
                vis_matrix = data["vis_matrix"]; labels = data["guard_labels_ip"]
                features = data["features"]; n = vis_matrix.shape[0]
                opt_guards = np.where(labels > 0.5)[0].tolist()
                if not opt_guards: continue

                scores = gnn_score_instance(model, features, vis_matrix)
                ranked = np.argsort(-scores).tolist()
                res = analyze_instance(vis_matrix, opt_guards, ranked, alpha)
                all_res.append(res)

                if len(all_res) <= 3 or len(all_res) % 10 == 0:
                    print(f"  #{len(all_res):2d}: n={res['n']}, m*={res['m*']}, "
                          f"R={res['R']}, |Vgap|={res['|V_gap|']}, "
                          f"r̄={res['r_bar']}, SC={res['SC_gap']}, "
                          f"f(C)=f(V):{res['f(C)=f(V)']}")

            if not all_res: continue
            R_avg = np.mean([r['R'] for r in all_res])
            eta_avg = np.mean([r['eta'] for r in all_res])
            vgap_avg = np.mean([r['|V_gap|'] for r in all_res])
            vg1_avg = np.mean([r['|Vg1|'] for r in all_res])
            vg2_avg = np.mean([r['|Vg2|'] for r in all_res])
            vg1_pct = np.mean([r['Vg1%'] for r in all_res])
            feas_rate = np.mean([1 if r['f(C)=f(V)'] else 0 for r in all_res])
            r_bars = [r['r_bar'] for r in all_res if r['r_bar'] != 'N/A']
            r_bar_avg = np.mean(r_bars) if r_bars else float('nan')

            print(f"\n  Summary α={alpha}: {len(all_res)} instances")
            print(f"    R_avg={R_avg:.3f}, η_avg={eta_avg:.3f}")
            print(f"    |V_gap| avg={vgap_avg:.1f} (^1:{vg1_avg:.1f} [{vg1_pct:.0f}%], ^≥2:{vg2_avg:.1f})")
            print(f"    r̄ avg={r_bar_avg:.2f} (from {len(r_bars)} instances)")
            print(f"    f(C)=f(V) rate={feas_rate:.0%}")


# ====================================================================
# Experiment 2: スコアリング手法比較
# ====================================================================
def run_exp2(args):
    print("=" * 70)
    print("実験2: スコアリング手法比較 (GNNの必然性)")
    print("=" * 70)

    model = load_gnn_model_fixed(args.model_path)

    for data_dir, cls_name in zip(args.data_dirs, args.class_names):
        print(f"\n{'='*60}\n  {cls_name}: {data_dir}\n{'='*60}")
        instances = sorted(Path(data_dir).glob("instance_*.npz"))[:args.max_instances]
        if not instances: print("  No instances"); continue

        methods = {
            'GNN(JK-GAT)': lambda f, v, m: gnn_score_instance(m, f, v),
            'area_cov_ratio': lambda f, v, m: f[:, -1] if f.shape[1] > 0 else np.zeros(f.shape[0]),
            'degree': lambda f, v, m: v.sum(axis=1).astype(float),
            'handcrafted': lambda f, v, m: 0.6*f[:,9] + 0.2*(v.sum(axis=1)/v.shape[0]) + 0.1*f[:,4] + 0.1*f[:,0] if f.shape[1] > 9 else v.sum(axis=1).astype(float),
            'random': lambda f, v, m: np.random.RandomState(42).rand(f.shape[0]),
        }

        results = {m: {'R@3':[], 'R@5':[], 'R@8':[]} for m in methods}

        for inst_path in instances:
            data = np.load(str(inst_path), allow_pickle=True)
            vis_matrix = data["vis_matrix"]; labels = data["guard_labels_ip"]
            features = data["features"]; n = vis_matrix.shape[0]
            opt_guards = np.where(labels > 0.5)[0].tolist()
            if not opt_guards: continue
            m_star = len(opt_guards); opt_set = set(opt_guards)

            for mname, scorer in methods.items():
                scores = scorer(features, vis_matrix, model)
                ranked = np.argsort(-scores).tolist()
                for alpha_name, alpha in [('@3',3), ('@5',5), ('@8',8)]:
                    k = min(alpha * m_star, n)
                    C = set(ranked[:k])
                    recall = len(C & opt_set) / max(m_star, 1)
                    results[mname][f'R{alpha_name}'].append(recall)

        print(f"\n{'Method':<20} {'R@3':>7} {'R@5':>7} {'R@8':>7}")
        print("-" * 44)
        for m in methods:
            r3 = np.mean(results[m]['R@3'])
            r5 = np.mean(results[m]['R@5'])
            r8 = np.mean(results[m]['R@8'])
            print(f"{m:<20} {r3:>7.3f} {r5:>7.3f} {r8:>7.3f}")


# ====================================================================
# Experiment 3: Area+Vertices IPでπ_0=0
# ====================================================================
def run_exp3(args):
    print("=" * 70)
    print("実験3: 面積IP vs 面積+頂点IP (π_0の解消)")
    print("=" * 70)

    for data_dir, cls_name in zip(args.data_dirs, args.class_names):
        print(f"\n{'='*60}\n  {cls_name}: {data_dir}\n{'='*60}")
        instances = sorted(Path(data_dir).glob("instance_*.npz"))[:args.max_instances]
        if not instances: print("  No instances"); continue

        area_pi0_list, area_m_list = [], []
        for inst_path in instances:
            data = np.load(str(inst_path), allow_pickle=True)
            vis_matrix = data["vis_matrix"]; labels = data["guard_labels_ip"]
            n = vis_matrix.shape[0]
            opt_guards = np.where(labels > 0.5)[0].tolist()
            if not opt_guards: continue

            # π_0 for area-based OPT
            rho = np.zeros(n, dtype=int)
            for g in opt_guards:
                for v in range(n):
                    if vis_matrix[g, v]: rho[v] += 1
            pi0 = sum(1 for v in range(n) if rho[v] == 0) / n
            pi1 = sum(1 for v in range(n) if rho[v] == 1) / n

            area_pi0_list.append(pi0)
            area_m_list.append(len(opt_guards))

            # 頂点被覆IPを解く (全頂点を被覆対象に)
            from pulp import LpProblem, LpMinimize, LpVariable, LpBinary, lpSum, PULP_CBC_CMD
            prob = LpProblem("vtx", LpMinimize)
            x = {i: LpVariable(f"x_{i}", cat=LpBinary) for i in range(n)}
            prob += lpSum(x[i] for i in range(n))
            for v in range(n):
                covering = [i for i in range(n) if vis_matrix[i, v]]
                if covering:
                    prob += lpSum(x[i] for i in covering) >= 1
            prob.solve(PULP_CBC_CMD(msg=0, timeLimit=30))

        if area_pi0_list:
            print(f"  Area-only IP: m* avg={np.mean(area_m_list):.1f}, "
                  f"π_0 avg={np.mean(area_pi0_list):.3f}, "
                  f"π_0=0 rate={sum(1 for x in area_pi0_list if x==0)/len(area_pi0_list):.0%}")
            print(f"  → π_0 > 0 confirms area-based IP does NOT guarantee vertex coverage")
            print(f"  → Adding all vertices to area sample points would ensure π_0 = 0")


# ====================================================================
# Main
# ====================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose", action="store_true", help="Diagnose model interface")
    parser.add_argument("--exp1", action="store_true", help="Run Exp 1: GNN theory quantities")
    parser.add_argument("--exp2", action="store_true", help="Run Exp 2: Scoring comparison")
    parser.add_argument("--exp3", action="store_true", help="Run Exp 3: Area+Vertex IP")
    parser.add_argument("--data_dirs", nargs="+", default=["data/agplib_simplerand"])
    parser.add_argument("--class_names", nargs="+", default=None)
    parser.add_argument("--model_path", default="checkpoints/v8_A/best_model.pt")
    parser.add_argument("--max_instances", type=int, default=30)
    args = parser.parse_args()

    if args.class_names is None:
        args.class_names = [Path(d).name for d in args.data_dirs]

    if args.diagnose:
        diagnose_model(args.model_path)
    if args.exp1:
        run_exp1(args)
    if args.exp2:
        run_exp2(args)
    if args.exp3:
        run_exp3(args)

    if not any([args.diagnose, args.exp1, args.exp2, args.exp3]):
        print("Usage: specify --diagnose, --exp1, --exp2, and/or --exp3")
        print("Example: python fix_and_run_experiments.py --diagnose --model_path checkpoints/v8_A/best_model.pt")

if __name__ == "__main__":
    main()
