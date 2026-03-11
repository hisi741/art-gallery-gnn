"""
Art Gallery Problem - Phase B: GNN 学習 (v8: Improved Training)

v7 → v8 の変更:
  - Warmup + Cosine LR: 線形ウォームアップ後にコサイン減衰
  - Class-balanced sampling: guard ratio でインスタンスを層別化、均等サンプリング
  - 改善モデル選択: R@3_mean + approx の複合スコア
  - Mini-batch gradient accumulation: 安定した勾配更新
  - Stratified split: クラス情報を保持した分割
  - Per-instance adaptive focal alpha: guard ratio に応じた α 調整
  - Longer patience + slower initial LR
"""

import argparse
import os
import sys
import json
import time
import math
import numpy as np
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))

from src.dataset_pyg import load_dataset_simple, load_single_instance
from src.model import create_model, greedy_post_process, greedy_post_process_adaptive
from pathlib import Path


# ============================================================
#  損失関数
# ============================================================

class AdaptiveFocalLoss(nn.Module):
    """Per-instance adaptive focal loss: guard ratio に応じて alpha を調整"""
    def __init__(self, base_alpha=0.75, gamma=2.0, min_alpha=0.6, max_alpha=0.95):
        super().__init__()
        self.base_alpha = base_alpha
        self.gamma = gamma
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha

    def forward(self, logits, targets):
        # Instance-level guard ratio → alpha
        guard_ratio = targets.mean().item()
        if guard_ratio < 0.03:  # rvk-like (< 3% guards)
            alpha = self.max_alpha  # 強くガードを重視
        elif guard_ratio > 0.15:  # 高 guard ratio
            alpha = self.min_alpha
        else:
            alpha = self.base_alpha

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.where(targets == 1, torch.sigmoid(logits), 1 - torch.sigmoid(logits))
        alpha_t = torch.where(targets == 1, alpha, 1 - alpha)
        return (alpha_t * (1 - pt) ** self.gamma * bce).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.where(targets == 1, torch.sigmoid(logits), 1 - torch.sigmoid(logits))
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        return (alpha_t * (1 - pt) ** self.gamma * bce).mean()


def pairwise_ranking_loss(logits, labels, margin=1.0):
    guard_mask = labels == 1
    non_guard_mask = labels == 0
    if guard_mask.sum() == 0 or non_guard_mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    g_scores = logits[guard_mask]
    ng_scores = logits[non_guard_mask]
    # Efficient sampling for large graphs: sample at most 128 pairs
    n_g = min(g_scores.size(0), 64)
    n_ng = min(ng_scores.size(0), 64)
    if g_scores.size(0) > n_g:
        idx = torch.randperm(g_scores.size(0), device=logits.device)[:n_g]
        g_scores = g_scores[idx]
    if ng_scores.size(0) > n_ng:
        idx = torch.randperm(ng_scores.size(0), device=logits.device)[:n_ng]
        ng_scores = ng_scores[idx]
    diff = g_scores.unsqueeze(1) - ng_scores.unsqueeze(0)
    return F.softplus(margin - diff).mean()


def topk_recall_loss(logits, labels, multiplier=3.0, temperature=1.0):
    guard_mask = labels == 1
    n_guards = guard_mask.sum()
    if n_guards == 0:
        return torch.tensor(0.0, device=logits.device)
    k = max(int(multiplier * n_guards.item()), n_guards.item() + 1)
    k = min(k, len(logits))
    scaled = logits / temperature
    topk_vals, _ = torch.topk(scaled, k)
    threshold = topk_vals[-1]
    guard_scores = scaled[guard_mask]
    loss = F.softplus(threshold - guard_scores).mean()
    return loss


def listwise_loss(logits, labels, temperature=1.0):
    if labels.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    target_dist = labels / labels.sum()
    log_probs = F.log_softmax(logits / temperature, dim=0)
    loss = -(target_dist * log_probs).sum()
    return loss


# ============================================================
#  Learning Rate Schedule: Linear Warmup + Cosine Decay
# ============================================================

class WarmupCosineScheduler:
    """Linear warmup for warmup_epochs, then cosine decay to eta_min."""
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, eta_min=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.eta_min = eta_min
        self._step = 0

    def step(self):
        self._step += 1
        if self._step <= self.warmup_epochs:
            # Linear warmup
            lr = self.base_lr * self._step / max(self.warmup_epochs, 1)
        else:
            # Cosine decay
            progress = (self._step - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr

    def get_lr(self):
        if self._step <= self.warmup_epochs:
            return self.base_lr * self._step / max(self.warmup_epochs, 1)
        progress = (self._step - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * progress))


# ============================================================
#  Class-Balanced Sampling
# ============================================================

def compute_instance_weights(data_list, n_bins=5):
    """Guard ratio に基づいてインスタンス重みを計算（逆頻度重み付け）"""
    guard_ratios = []
    for d in data_list:
        gr = d.y.sum().item() / d.n_vertices
        guard_ratios.append(gr)
    guard_ratios = np.array(guard_ratios)

    # Bin by guard ratio
    bins = np.linspace(0, guard_ratios.max() + 1e-6, n_bins + 1)
    bin_idx = np.digitize(guard_ratios, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # Inverse frequency weights
    bin_counts = np.bincount(bin_idx, minlength=n_bins).astype(float)
    bin_counts = np.maximum(bin_counts, 1)
    weights = 1.0 / bin_counts[bin_idx]
    weights = weights / weights.sum() * len(data_list)  # normalize

    return weights


def sample_balanced_epoch(data_list, weights, rng):
    """重み付きサンプリングで1エポック分のインスタンス列を生成"""
    probs = weights / weights.sum()
    indices = rng.choice(len(data_list), size=len(data_list), replace=True, p=probs)
    return [data_list[i] for i in indices]


# ============================================================
#  Stratified Split (preserving class distribution)
# ============================================================

def stratified_split(data_list, class_labels=None, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    クラスラベル（またはguard ratio bin）で層別化した分割。
    class_labels: list of str (e.g., 'simplerand', 'rvk') or None (auto-bin by guard ratio)
    """
    rng = np.random.default_rng(seed)

    if class_labels is None:
        # Auto-bin by guard ratio
        ratios = [d.y.sum().item() / max(d.n_vertices, 1) for d in data_list]
        thresholds = [0.03, 0.08]  # sparse / medium / dense
        class_labels = []
        for r in ratios:
            if r < thresholds[0]:
                class_labels.append('sparse')
            elif r < thresholds[1]:
                class_labels.append('medium')
            else:
                class_labels.append('dense')

    # Group by class
    groups = defaultdict(list)
    for i, cl in enumerate(class_labels):
        groups[cl].append(i)

    train_idx, val_idx, test_idx = [], [], []
    for cl, indices in groups.items():
        indices = np.array(indices)
        rng.shuffle(indices)
        n = len(indices)
        n_tr = max(int(n * train_ratio), 1)
        n_va = max(int(n * val_ratio), 1)
        if n_tr + n_va >= n:
            n_va = max(n - n_tr - 1, 0)

        train_idx.extend(indices[:n_tr])
        val_idx.extend(indices[n_tr:n_tr + n_va])
        test_idx.extend(indices[n_tr + n_va:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return (
        [data_list[i] for i in train_idx],
        [data_list[i] for i in val_idx],
        [data_list[i] for i in test_idx],
    )


# ============================================================
#  Multi-directory dataset loading (with class labels)
# ============================================================

def load_multi_class_dataset(data_dirs, class_names=None, label_type="ip"):
    """
    複数ディレクトリからデータをロード。各インスタンスにクラス名を付与。
    Returns: data_list, class_labels
    """
    if class_names is None:
        class_names = [f"class_{i}" for i in range(len(data_dirs))]

    all_data = []
    all_labels = []

    for ddir, cname in zip(data_dirs, class_names):
        paths = sorted(Path(ddir).glob("instance_*.npz"))
        loaded = 0
        for p in paths:
            try:
                data = load_single_instance(str(p), label_type)
                data.class_name = cname
                all_data.append(data)
                all_labels.append(cname)
                loaded += 1
            except Exception as e:
                pass
        print(f"  Loaded {loaded} instances from {ddir} (class={cname})")

    print(f"  Total: {len(all_data)} instances")
    return all_data, all_labels


# ============================================================
#  メトリクス
# ============================================================

def compute_metrics(logits, targets, threshold=0.5):
    preds = (torch.sigmoid(logits) >= threshold).float()
    tp = ((preds == 1) & (targets == 1)).sum().item()
    fp = ((preds == 1) & (targets == 0)).sum().item()
    fn = ((preds == 0) & (targets == 1)).sum().item()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {"precision": prec, "recall": rec, "f1": f1}


def find_best_threshold(logits, targets):
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.1, 0.9, 0.05):
        m = compute_metrics(logits, targets, t)
        if m["f1"] > best_f1:
            best_f1, best_t = m["f1"], t
    return best_t, best_f1


def get_vis_matrix(data):
    n = data.n_vertices
    vis = np.zeros((n, n), dtype=np.int8)
    ei = data.edge_index.cpu().numpy()
    vis[ei[0], ei[1]] = 1
    np.fill_diagonal(vis, 1)
    return vis


def compute_recall_at_k(model, data_list, device, multiplier=3.0):
    model.eval()
    recalls = []
    for data in data_list:
        with torch.no_grad():
            logits = model(data.to(device))
            scores = torch.sigmoid(logits).cpu().numpy()
        true_guards = set(np.where(data.y.numpy() == 1)[0])
        if len(true_guards) == 0:
            recalls.append(1.0)
            continue
        vis = get_vis_matrix(data)
        greedy_g = greedy_post_process(scores, vis)
        k = min(int(multiplier * len(greedy_g)), data.n_vertices)
        top_k = set(np.argsort(-scores)[:k].tolist())
        recalls.append(len(true_guards & top_k) / len(true_guards))
    return {
        "mean": float(np.mean(recalls)),
        "pct_perfect": float(np.mean([1 if r >= 1.0 else 0 for r in recalls])),
    }


@torch.no_grad()
def evaluate_batch(model, data_list, device, threshold=0.5, alpha=0.1):
    model.eval()
    all_logits, all_targets = [], []
    approx_adaptive = []
    for data in data_list:
        data = data.to(device)
        logits = model(data)
        all_logits.append(logits.cpu())
        all_targets.append(data.y.cpu())
        vis = get_vis_matrix(data)
        probs = torch.sigmoid(logits).cpu().numpy()
        opt = max(int(data.y.sum().item()), 1)
        g = greedy_post_process_adaptive(probs, vis, alpha=alpha)
        approx_adaptive.append(len(g) / opt)
    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    metrics = compute_metrics(all_logits, all_targets, threshold)
    metrics["approx"] = float(np.mean(approx_adaptive))
    metrics["opt_pct"] = float(np.mean([1 if r <= 1.01 else 0 for r in approx_adaptive]))
    return metrics, all_logits, all_targets


def sweep_alpha(model, data_list, device, threshold=0.5):
    best_alpha, best_approx = 0.1, 999
    for alpha in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        m, _, _ = evaluate_batch(model, data_list, device, threshold, alpha)
        if m["approx"] < best_approx:
            best_approx = m["approx"]
            best_alpha = alpha
    return best_alpha, best_approx


# ============================================================
#  ベースライン
# ============================================================

def compute_baselines(data_list):
    results = {}
    for name, score_fn in [
        ("random_greedy", lambda d: np.random.default_rng(42).random(d.n_vertices)),
        ("degree_greedy", lambda d: get_vis_matrix(d).sum(axis=1).astype(float)),
    ]:
        ratios = []
        for data in data_list:
            vis = get_vis_matrix(data)
            scores = score_fn(data)
            g = greedy_post_process(scores / max(scores.max(), 1), vis)
            ratios.append(len(g) / max(int(data.y.sum().item()), 1))
        results[name] = {
            "approx": float(np.mean(ratios)),
            "opt_pct": float(np.mean([1 if r <= 1.01 else 0 for r in ratios]))
        }

    ratios = []
    for data in data_list:
        vis = get_vis_matrix(data)
        g = greedy_post_process_adaptive(np.ones(data.n_vertices), vis, alpha=0.0)
        ratios.append(len(g) / max(int(data.y.sum().item()), 1))
    results["max_cov_greedy"] = {
        "approx": float(np.mean(ratios)),
        "opt_pct": float(np.mean([1 if r <= 1.01 else 0 for r in ratios]))
    }
    return results


# ============================================================
#  Composite Model Selection Score
# ============================================================

def compute_selection_score(r3_mean, r5_mean, approx, r3_pf):
    """
    複合スコアで最良モデルを選択。
    R@3 mean (0.4), R@5 mean (0.2), approx (0.3, 低い方が良い), R@3 perfect (0.1)

    高い方が良い。
    """
    approx_score = max(0, 2.0 - approx)  # approx=1.0→1.0, approx=2.0→0.0
    return 0.4 * r3_mean + 0.2 * r5_mean + 0.3 * approx_score + 0.1 * r3_pf


# ============================================================
#  メイン
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Art Gallery GNN v8 (Improved)")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Single data directory")
    parser.add_argument("--data_dirs", type=str, nargs="+", default=None,
                        help="Multiple data directories (class-balanced)")
    parser.add_argument("--class_names", type=str, nargs="+", default=None,
                        help="Class names for each data_dir")
    parser.add_argument("--save_dir", type=str, default="checkpoints/v8")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--warmup_epochs", type=int, default=15,
                        help="Linear warmup epochs")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Peak learning rate (after warmup)")
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--conv_type", type=str, default="gat",
                        choices=["gcn", "gat", "sage", "mlp"])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--jk_mode", type=str, default="cat",
                        choices=["cat", "max", "last"])
    parser.add_argument("--lambda_rank", type=float, default=1.0)
    parser.add_argument("--lambda_cov", type=float, default=0.5)
    parser.add_argument("--lambda_topk", type=float, default=0.5)
    parser.add_argument("--lambda_list", type=float, default=0.3)
    parser.add_argument("--topk_mult", type=float, default=3.0)
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stopping patience (longer for warmup)")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--balanced_sampling", action="store_true", default=True,
                        help="Class-balanced instance sampling")
    parser.add_argument("--no_balanced_sampling", dest="balanced_sampling", action="store_false")
    parser.add_argument("--adaptive_focal", action="store_true", default=True,
                        help="Per-instance adaptive focal alpha")
    parser.add_argument("--no_adaptive_focal", dest="adaptive_focal", action="store_false")
    parser.add_argument("--label_type", type=str, default="ip")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = vars(args)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("  Art Gallery Problem - Phase B (v8: Improved Training)")
    print("=" * 70)

    # ---- データロード ----
    if config["data_dirs"]:
        data_list, class_labels = load_multi_class_dataset(
            config["data_dirs"], config["class_names"], config["label_type"]
        )
    elif config["data_dir"]:
        data_list = load_dataset_simple(config["data_dir"], label_type=config["label_type"])
        class_labels = None
    else:
        raise ValueError("Specify --data_dir or --data_dirs")

    total_v = sum(d.y.shape[0] for d in data_list)
    total_g = sum(d.y.sum().item() for d in data_list)

    print(f"  Model:  {config['conv_type'].upper()} (h={config['hidden']}, L={config['num_layers']}, JK={config['jk_mode']})")
    print(f"  Loss:   AdaptiveFocal + {config['lambda_rank']}*Rank + {config['lambda_cov']}*Cov"
          f" + {config['lambda_topk']}*TopK + {config['lambda_list']}*List")
    print(f"  LR:     warmup({config['warmup_epochs']}ep) → {config['lr']} → cosine")
    print(f"  Balanced: {config['balanced_sampling']} | GradAccum: {config['grad_accum']}")
    print(f"  Guard ratio: {total_g/total_v:.1%} | Features: {data_list[0].x.shape[1]}d")
    print("=" * 70)

    # ---- Stratified Split ----
    train_data, val_data, test_data = stratified_split(
        data_list, class_labels, seed=config["seed"]
    )
    print(f"  Split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

    # Guard ratio statistics per split
    for split_name, split_data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        grs = [d.y.sum().item() / d.n_vertices for d in split_data]
        print(f"    {split_name}: guard_ratio min={min(grs):.3f} mean={np.mean(grs):.3f} max={max(grs):.3f}")

    baselines = compute_baselines(test_data)
    for name, bl in baselines.items():
        print(f"    {name:20s}: approx={bl['approx']:.3f} opt={bl['opt_pct']*100:.0f}%")

    # ---- モデル ----
    model = create_model({
        "in_channels": data_list[0].x.shape[1],
        "hidden_channels": config["hidden"],
        "num_layers": config["num_layers"],
        "conv_type": config["conv_type"],
        "dropout": config["dropout"],
        "heads": config["heads"],
        "jk_mode": config.get("jk_mode", "cat"),
    }).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # ---- Loss & Optimizer ----
    if config["adaptive_focal"]:
        focal = AdaptiveFocalLoss()
        print("  Using AdaptiveFocalLoss (per-instance alpha)")
    else:
        focal = FocalLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=config["warmup_epochs"],
        total_epochs=config["epochs"],
        base_lr=config["lr"],
        eta_min=config["lr"] * 0.01
    )

    # ---- Class-balanced weights ----
    if config["balanced_sampling"]:
        train_weights = compute_instance_weights(train_data)
        print(f"  Balanced weights: min={train_weights.min():.2f} max={train_weights.max():.2f}")
    rng = np.random.default_rng(config["seed"])

    save_dir = config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # ---- モデル選択基準: Composite Score ----
    best_score = -1
    best_epoch = 0
    patience_counter = 0
    history = []
    threshold = 0.5
    alpha = 0.1

    print(f"\n{'Ep':>4} | {'LR':>8} | {'Total':>6} | {'Focal':>6} | {'Rank':>6} | {'TopK':>6} | "
          f"{'F1':>5} | {'Apx':>5} | {'R@3':>5} | {'R@5':>5} | R@3_pf | {'Score':>5}")
    print("-" * 100)

    t_start = time.time()
    grad_accum = config["grad_accum"]

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        ep_losses = {"focal": 0, "rank": 0, "cov": 0, "topk": 0, "list": 0, "total": 0}

        # Balanced or sequential sampling
        if config["balanced_sampling"]:
            epoch_data = sample_balanced_epoch(train_data, train_weights, rng)
        else:
            epoch_data = list(train_data)
            rng.shuffle(epoch_data)

        optimizer.zero_grad()
        for i, data in enumerate(epoch_data):
            data = data.to(device)

            use_cov = config["lambda_cov"] > 0 and config["conv_type"] != "mlp"
            if use_cov:
                logits, cov_pred = model(data, return_coverage=True)
            else:
                logits = model(data)

            l_focal = focal(logits, data.y)
            l_rank = pairwise_ranking_loss(logits, data.y)
            l_topk = topk_recall_loss(logits, data.y, multiplier=config["topk_mult"])
            l_list = listwise_loss(logits, data.y)

            loss = (l_focal
                    + config["lambda_rank"] * l_rank
                    + config["lambda_topk"] * l_topk
                    + config["lambda_list"] * l_list)

            if use_cov and hasattr(data, 'cov_target'):
                l_cov = F.mse_loss(cov_pred, data.cov_target.to(device))
                loss = loss + config["lambda_cov"] * l_cov
                ep_losses["cov"] += l_cov.item()

            # Gradient accumulation
            loss = loss / grad_accum
            loss.backward()

            if (i + 1) % grad_accum == 0 or (i + 1) == len(epoch_data):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            ep_losses["focal"] += l_focal.item()
            ep_losses["rank"] += l_rank.item()
            ep_losses["topk"] += l_topk.item()
            ep_losses["list"] += l_list.item()
            ep_losses["total"] += loss.item() * grad_accum

        n_train = max(len(epoch_data), 1)
        for k in ep_losses:
            ep_losses[k] /= n_train

        current_lr = scheduler.get_lr()
        scheduler.step()

        # ---- Validate ----
        val_m, val_logits, val_targets = evaluate_batch(model, val_data, device, threshold, alpha)
        r3 = compute_recall_at_k(model, val_data, device, multiplier=3.0)
        r5 = compute_recall_at_k(model, val_data, device, multiplier=5.0)

        if epoch % 10 == 0 or epoch == 1:
            threshold, _ = find_best_threshold(val_logits, val_targets)
        if epoch % 20 == 0:
            alpha, _ = sweep_alpha(model, val_data, device, threshold)

        # Composite selection score
        score = compute_selection_score(r3["mean"], r5["mean"], val_m["approx"], r3["pct_perfect"])

        history.append({
            "epoch": epoch, **{f"loss_{k}": v for k, v in ep_losses.items()},
            "val_f1": val_m["f1"], "val_approx": val_m["approx"],
            "recall_3_mean": r3["mean"], "recall_3_pf": r3["pct_perfect"],
            "recall_5_mean": r5["mean"], "recall_5_pf": r5["pct_perfect"],
            "threshold": threshold, "alpha": alpha, "lr": current_lr,
            "selection_score": score,
        })

        # ---- Best model: composite score (warmup 期間は選択しない) ----
        if epoch > config["warmup_epochs"] and score > best_score:
            best_score = score
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "threshold": threshold, "alpha": alpha,
                "epoch": epoch, "config": config,
                "selection_score": score,
            }, os.path.join(save_dir, "best_model.pt"))
        elif epoch > config["warmup_epochs"]:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1 or epoch == config["epochs"]:
            print(
                f"{epoch:4d} | {current_lr:.1e} | {ep_losses['total']:6.4f} | {ep_losses['focal']:6.4f} | "
                f"{ep_losses['rank']:6.4f} | {ep_losses['topk']:6.4f} | "
                f"{val_m['f1']:5.3f} | {val_m['approx']:5.2f} | "
                f"{r3['mean']:5.3f} | {r5['mean']:5.3f} | {r3['pct_perfect']*100:4.0f}% | {score:5.3f}"
            )

        if patience_counter >= config["patience"]:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - t_start

    # ---- テスト ----
    ckpt_path = os.path.join(save_dir, "best_model.pt")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        print("  WARNING: No best model saved (training too short?), using last state")
        best_epoch = epoch
        torch.save({
            "model_state_dict": model.state_dict(),
            "threshold": threshold, "alpha": alpha,
            "epoch": epoch, "config": config,
        }, ckpt_path)
        ckpt = {"threshold": threshold, "alpha": alpha}

    test_m, _, _ = evaluate_batch(model, test_data, device, ckpt["threshold"], ckpt["alpha"])
    tr3 = compute_recall_at_k(model, test_data, device, 3.0)
    tr5 = compute_recall_at_k(model, test_data, device, 5.0)
    tr8 = compute_recall_at_k(model, test_data, device, 8.0)

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    be = history[best_epoch - 1] if best_epoch > 0 else history[-1]
    print(f"\n{'='*70}")
    print(f"  COMPLETE ({elapsed:.0f}s, epoch {epoch})")
    print(f"{'='*70}")
    print(f"  Best epoch: {best_epoch} (score={best_score:.4f})")
    print(f"  Val:   F1={be['val_f1']:.3f}  Approx={be['val_approx']:.3f}")
    print(f"         R@3={be['recall_3_mean']:.3f} ({be['recall_3_pf']*100:.0f}% perfect)")
    print(f"         R@5={be['recall_5_mean']:.3f} ({be['recall_5_pf']*100:.0f}% perfect)")
    print(f"\n  Test:  F1={test_m['f1']:.3f}  Approx={test_m['approx']:.3f}")
    print(f"         R@3={tr3['mean']:.3f} ({tr3['pct_perfect']*100:.0f}% perfect)")
    print(f"         R@5={tr5['mean']:.3f} ({tr5['pct_perfect']*100:.0f}% perfect)")
    print(f"         R@8={tr8['mean']:.3f} ({tr8['pct_perfect']*100:.0f}% perfect)")
    print(f"\n  Baselines:")
    for name, bl in baselines.items():
        print(f"    {name:20s}: approx={bl['approx']:.3f}")
    print(f"\n  Saved: {save_dir}/")
    print(f"{'='*70}")

    # ---- 学習曲線 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ep = [h["epoch"] for h in history]
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        axes[0,0].plot(ep, [h["loss_focal"] for h in history], label="Focal")
        axes[0,0].plot(ep, [h["loss_rank"] for h in history], label="Ranking")
        axes[0,0].plot(ep, [h["loss_topk"] for h in history], label="Top-k")
        axes[0,0].set_title("Loss Components"); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)

        axes[0,1].plot(ep, [h["recall_3_mean"] for h in history], label="R@3 mean")
        axes[0,1].plot(ep, [h["recall_5_mean"] for h in history], label="R@5 mean")
        axes[0,1].plot(ep, [h["recall_3_pf"]*100 for h in history], label="R@3 perfect%", ls="--")
        axes[0,1].axvline(best_epoch, color="gray", ls="--", alpha=0.5)
        axes[0,1].set_title("Recall@k"); axes[0,1].legend(); axes[0,1].grid(True, alpha=0.3)

        axes[0,2].plot(ep, [h["lr"] for h in history])
        axes[0,2].axvline(config["warmup_epochs"], color="red", ls=":", alpha=0.5, label="warmup end")
        axes[0,2].set_title("Learning Rate"); axes[0,2].legend(); axes[0,2].grid(True, alpha=0.3)

        axes[1,0].plot(ep, [h["val_approx"] for h in history], label="Adaptive Greedy")
        axes[1,0].axhline(1.0, color="red", ls="--", alpha=0.3)
        for name, bl in baselines.items():
            axes[1,0].axhline(bl["approx"], ls=":", alpha=0.4, label=name)
        axes[1,0].set_title("Approx Ratio"); axes[1,0].legend(fontsize=7); axes[1,0].grid(True, alpha=0.3)

        axes[1,1].plot(ep, [h["val_f1"] for h in history])
        axes[1,1].axvline(best_epoch, color="gray", ls="--", alpha=0.5)
        axes[1,1].set_title("Val F1"); axes[1,1].grid(True, alpha=0.3)

        axes[1,2].plot(ep, [h["selection_score"] for h in history], label="Composite")
        axes[1,2].axvline(best_epoch, color="gray", ls="--", alpha=0.5, label=f"best={best_epoch}")
        axes[1,2].set_title("Selection Score"); axes[1,2].legend(); axes[1,2].grid(True, alpha=0.3)

        for ax in axes.flat:
            ax.set_xlabel("Epoch")
        plt.suptitle(f"v8: {config['conv_type'].upper()} JK={config['jk_mode']} | Warmup+Cosine | Balanced", fontsize=14)
        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Curves: {save_dir}/training_curves.png")
    except Exception as e:
        print(f"  (Plot skipped: {e})")


if __name__ == "__main__":
    main()
