"""
PyTorch Geometric データセットローダ

.npz ファイルを PyG Data オブジェクトに変換する。
"""

import numpy as np
import torch
from torch_geometric.data import Data
from pathlib import Path


def load_single_instance(path: str, label_type: str = "ip") -> Data:
    d = np.load(path, allow_pickle=True)
    x = torch.tensor(d["features"], dtype=torch.float)
    y = torch.tensor(d[f"guard_labels_{label_type}"], dtype=torch.float)
    coords = d["coords"]

    vis = d["vis_matrix"]
    rows, cols = np.where(vis == 1)
    mask = rows != cols
    rows, cols = rows[mask], cols[mask]
    edge_index = torch.tensor(np.stack([rows, cols]), dtype=torch.long)

    dists = np.sqrt(
        (coords[rows, 0] - coords[cols, 0]) ** 2
        + (coords[rows, 1] - coords[cols, 1]) ** 2
    )
    max_dist = dists.max() if len(dists) > 0 and dists.max() > 0 else 1.0
    edge_attr = torch.tensor(dists / max_dist, dtype=torch.float).unsqueeze(-1)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.n_vertices = x.size(0)

    if x.shape[1] >= 15:
        data.cov_target = x[:, 14].clone()
    else:
        data.cov_target = torch.zeros(x.size(0))

    return data


def load_dataset_simple(data_dir: str, label_type: str = "ip") -> list:
    paths = sorted(Path(data_dir).glob("instance_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No instances in {data_dir}")
    data_list = []
    for p in paths:
        try:
            data_list.append(load_single_instance(str(p), label_type))
        except Exception as e:
            print(f"  Skipped {p.name}: {e}")
    print(f"  Loaded {len(data_list)} instances from {data_dir}")
    return data_list


def split_dataset(data_list, train_ratio=0.7, val_ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    n = len(data_list)
    idx = rng.permutation(n)
    n_tr = int(n * train_ratio)
    n_va = int(n * val_ratio)
    return (
        [data_list[i] for i in idx[:n_tr]],
        [data_list[i] for i in idx[n_tr:n_tr + n_va]],
        [data_list[i] for i in idx[n_tr + n_va:]],
    )
