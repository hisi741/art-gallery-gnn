# Art Gallery Problem × Graph Neural Network

**GNN-Guided Candidate Selection for the Art Gallery Problem**

A GNN→IP pipeline that uses a Graph Neural Network (JK-GAT) to identify promising guard candidates, then solves a reduced Integer Program for near-optimal guard placement.

## Key Results

| Method | Approx. Ratio (simplerand) | Optimal Rate |
|--------|---------------------------|-------------|
| GNN→IP ×3 | **1.005** | 83% |
| GNN→IP ×5 | **1.001** | 98% |
| GNN→IP ×8 | **1.000** | 100% |
| Random→IP ×3 | 1.169 | 5% |
| Degree Greedy | 1.590 | 2% |

Evaluated on the [AGPLIB](http://www.ic.unicamp.br/~cid/Problem-instances/Art-Gallery/) benchmark (AGP2009a).

## Architecture

**JK-GAT** (Jumping Knowledge Graph Attention Network):
- 4-layer GATConv with 4 attention heads each
- Jumping Knowledge (concatenation) to prevent over-smoothing
- GraphNorm for stability on varying graph sizes
- Input skip connection: [JK output ∥ raw features] → MLP head
- 100,098 trainable parameters

**Multi-Objective Loss**:
- Focal Loss (class imbalance, α=0.75, γ=2.0)
- Pairwise Ranking Loss (guard > non-guard margin)
- Top-k Recall Loss (push guards into top-k candidates)
- ListNet Loss (softmax cross-entropy for ranking)

**Pipeline** (4 steps):
1. GNN scores all vertices
2. Select top-k candidates (k = α × m*, α ∈ {3,5,8})
3. Solve Set Cover IP restricted to candidates
4. Greedy fallback for any uncovered vertices

## Installation

```bash
git clone https://github.com/<user>/art-gallery-gnn.git
cd art-gallery-gnn

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

For PyTorch Geometric, follow [official instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) matching your CUDA version.

## Quick Start

### 1. Prepare Data

Download and convert AGPLIB benchmark instances:

```bash
python scripts/convert_unicamp.py \
    --input_dir raw_agplib/simplerand/ \
    --output_dir data/agplib_simplerand \
    --n_samples 200
```

Or generate synthetic polygons:

```bash
python scripts/generate_dataset.py \
    --output_dir data/synthetic \
    --n_instances 200 \
    --n_vertices 100
```

### 2. Train

```bash
python train.py \
    --data_dir data/agplib_simplerand \
    --save_dir checkpoints/run_01 \
    --epochs 200 --patience 50
```

### 3. Evaluate

```bash
python evaluate.py \
    --data_dir data/agplib_simplerand \
    --model_path checkpoints/run_01/best_model.pt \
    --multipliers 3,5,8
```

### 4. Theory Analysis

```bash
# Measure redundancy profile π_j
python scripts/compute_redundancy_profile.py \
    --data_dirs data/agplib_simplerand data/agplib_rvk \
    --max_instances 100

# Measure replacement cost with GNN inference
python scripts/fix_and_run_experiments.py --exp1 \
    --data_dirs data/agplib_simplerand data/agplib_rvk \
    --class_names simplerand rvk \
    --model_path checkpoints/run_01/best_model.pt

# Scoring method comparison (GNN vs baselines)
python scripts/fix_and_run_experiments.py --exp2 \
    --data_dirs data/agplib_simplerand \
    --model_path checkpoints/run_01/best_model.pt
```

## Repository Structure

```
art-gallery-gnn/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── default.json          # Default hyperparameters
├── src/                       # Core library
│   ├── __init__.py
│   ├── model.py               # JK-GAT model + MLP baseline
│   ├── dataset_pyg.py         # PyG data loader (.npz → Data)
│   ├── dataset_io.py          # Save/load .npz instances
│   ├── features.py            # 16-dim vertex feature extraction
│   ├── visibility.py          # Visibility graph construction
│   ├── guard_solver.py        # IP + greedy guard solvers
│   └── polygon_generator.py   # Synthetic polygon generation
├── train.py                   # Training (v8: warmup + cosine + multi-objective)
├── evaluate.py                # GNN→IP pipeline evaluation
└── scripts/                   # Utilities & experiments
    ├── convert_unicamp.py     # AGPLIB benchmark converter
    ├── generate_dataset.py    # Synthetic dataset generation
    ├── compute_redundancy_profile.py  # Theory: π_j profile
    ├── compute_replacement_cost.py    # Theory: replacement cost r̄
    └── fix_and_run_experiments.py     # Additional experiments (3 types)
```

## Vertex Features (16 dimensions)

| # | Feature | Description |
|---|---------|-------------|
| 0 | interior_angle | Normalized interior angle |
| 1 | is_reflex | 1 if reflex vertex (angle > π) |
| 2 | normalized_x | Normalized x coordinate |
| 3 | normalized_y | Normalized y coordinate |
| 4 | dist_to_centroid | Distance to polygon centroid |
| 5 | visibility_degree | Degree in visibility graph |
| 6 | visibility_ratio | Fraction of visible vertices |
| 7 | local_curvature | Curvature from adjacent edges |
| 8 | edge_length_prev | Previous edge length |
| 9 | edge_length_next | Next edge length |
| 10 | is_convex_hull | 1 if on convex hull |
| 11 | min_vis_distance | Min distance to visible vertex |
| 12 | max_vis_distance | Max distance to visible vertex |
| 13 | neighbor_reflex_count | Number of visible reflex vertices |
| 14 | area_coverage_ratio | Area coverage by this guard |
| 15 | boundary_coverage | Boundary coverage ratio |

## Training Tips

- **simplerand-only training** (Strategy A) works best — multi-class training
  with rvk degrades performance due to extreme class imbalance (γ=1.2%)
- **patience=50** with warmup prevents the epoch-3-peak problem
- **Recall@3** is the key metric — it directly predicts pipeline quality
- The **ablate_coverage** flag can zero out features 14-15 for ablation study

## Theoretical Framework

The paper develops a **replacement-cost decomposition** (Theorem 4) analyzing
how candidate restriction affects the optimal guard count:

    m*_C ≤ |H| + SC(V_gap, K)

where H = OPT ∩ C (hit guards), V_gap = vertices needing replacement,
and SC(V_gap, K) = set cover cost using alternative candidates.

Key theoretical quantities measured experimentally:
- **π_j** (redundancy profile): fraction of vertices covered by exactly j guards
- **r̄** (mean replacement cost): average guards needed to replace one missed guard
- **n·π₁/m*** (difficulty metric): simplerand=6.9 (easy) vs rvk=25.8 (hard)

## Benchmark Results (AGPLIB)

### simplerand (n≈100, m*≈10.8)

| α | R@α (Recall) | f(C)=f(V) rate | Approx. Ratio | Optimal Rate |
|---|-------------|----------------|---------------|-------------|
| 3 | 0.711 | 90% | 1.005 | 83% |
| 5 | 0.889 | 97% | 1.001 | 98% |
| 8 | 0.977 | 100% | 1.000 | 100% |

### rvk (n≈100, m*≈2.2)

| α | R@α (Recall) | f(C)=f(V) rate | Approx. Ratio | Optimal Rate |
|---|-------------|----------------|---------------|-------------|
| 3 | 0.222 | 7% | 1.075 | 51% |
| 5 | 0.322 | 43% | 1.020 | 73% |
| 8 | 0.478 | 83% | 1.000 | 100% |

### Scoring Method Comparison

| Method | R@3 | R@5 | R@8 |
|--------|-----|-----|-----|
| **GNN (JK-GAT)** | **0.711** | **0.889** | **0.977** |
| area_cov_ratio | 0.485 | 0.698 | 0.919 |
| degree | 0.485 | 0.698 | 0.919 |
| random | 0.338 | 0.569 | 0.865 |

## References

- AGPLIB benchmark: Couto, de Rezende, de Souza (2009)
- VC-dimension ≤ 14: Gilbers & Klein (2014)
- Brönnimann-Goodrich set cover: Brönnimann & Goodrich (1995)
- GAT: Veličković et al. (2018)
- JK-Net: Xu et al. (2018)

## License

MIT License
