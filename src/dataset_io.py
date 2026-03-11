"""
データセット入出力モジュール

各多角形インスタンスを以下の形式で保存する:

instance_{id}.npz:
  - coords:             (n, 2)     頂点座標
  - features:           (n, 16)    頂点特徴量
  - vis_matrix:         (n, n)     可視性行列
  - guard_labels_ip:    (n,)       IP最適ガードラベル
  - guard_labels_greedy:(n,)       Greedyガードラベル
"""

import json
import os
import numpy as np
from pathlib import Path


def save_instance(
    save_dir: str,
    instance_id: int,
    coords: np.ndarray,
    features: np.ndarray,
    vis_matrix: np.ndarray,
    guard_labels_ip: np.ndarray,
    guard_labels_greedy: np.ndarray,
    metadata: dict | None = None,
):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"instance_{instance_id:06d}.npz")
    save_dict = {
        "coords": coords.astype(np.float32),
        "features": features.astype(np.float32),
        "vis_matrix": vis_matrix.astype(np.int8),
        "guard_labels_ip": guard_labels_ip.astype(np.float32),
        "guard_labels_greedy": guard_labels_greedy.astype(np.float32),
    }
    if metadata:
        save_dict["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **save_dict)


def load_instance(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    result = {
        "coords": data["coords"],
        "features": data["features"],
        "vis_matrix": data["vis_matrix"],
        "guard_labels_ip": data["guard_labels_ip"],
        "guard_labels_greedy": data["guard_labels_greedy"],
    }
    if "metadata_json" in data:
        result["metadata"] = json.loads(str(data["metadata_json"]))
    return result


def save_dataset_metadata(save_dir: str, metadata: dict):
    path = os.path.join(save_dir, "metadata.json")
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)


def load_dataset_metadata(save_dir: str) -> dict:
    path = os.path.join(save_dir, "metadata.json")
    with open(path) as f:
        return json.load(f)


def list_instances(save_dir: str) -> list[str]:
    files = sorted(Path(save_dir).glob("instance_*.npz"))
    return [str(f) for f in files]
