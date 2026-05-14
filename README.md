# CSCI 5527 Final Project — Estimating Vehicle Velocity from Temporal Multi-Camera BEV Representations

Investigates object-level vehicle velocity estimation using temporal Bird's-Eye View (BEV) representations derived from LiDAR point clouds in the nuScenes dataset. Consecutive frames are converted into 22-channel BEV feature maps, and a temporal neural network is trained to regress vehicle velocity using nuScenes ground-truth annotations.

---

## Folder Structure

```
csci5527_final_project/
├── datasets/          # Raw nuScenes data + generated BEV training data  → datasets/README.md
├── src/               # Model, dataset, Kalman filter, box noise modules  → src/README.md
├── scripts/           # Data pipeline + training + inference scripts      → scripts/README.md
├── configs/           # Training hyperparameters (train.yaml, finetune_bevformer.yaml)
├── outputs/           # Checkpoints, predictions, plots, training logs
│   └── runs/          # Named experiment runs (residual_model/models/, …)
├── docs/              # Design notes, improvements log, and technical report
├── requirements.txt
├── setup.sh              # One-shot setup: installs deps + auto-downloads nuScenes Mini
└── setup_bevformer.sh    # One-shot setup: creates 'bevformer' conda env for BEVFormer evaluation
```

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/Jackbaude/csci5527_final_project.git
cd csci5527_final_project
```

### 2. Create and activate a conda environment

```bash
conda create -n csci5527 python=3.10 -y
conda activate csci5527
pip install -r requirements.txt
```

### 2b. One-shot setup (mini dataset only)

`setup.sh` installs Python dependencies and automatically downloads + extracts the nuScenes Mini
dataset (~3.9 GB) using your nuscenes.org credentials. If the automated download fails it prints
manual download instructions.

```bash
bash setup.sh
```

### 2c. BEVFormer evaluation environment (optional)

To reproduce the BEVFormer comparison and fine-tuning results, a separate `bevformer` conda environment
is required (Python 3.8, PyTorch 1.10.1, CUDA 11.3, mmdet3d 0.17.1). `setup_bevformer.sh` creates
it, installs all pinned dependencies, downloads the BEVFormer-Small checkpoint, and creates the
necessary nuScenes data symlink.

```bash
bash setup_bevformer.sh
```

Requires CUDA 11.3 toolkit and `wget`. See [scripts/README.md](scripts/README.md) for the full
BEVFormer evaluation workflow.

---

## Dataset Setup

Two dataset versions are supported. All scripts accept `--version mini|full` (default: `full`).

### Mini (v1.0-mini) — 10 scenes, quick iteration

1. Go to [nuscenes.org/nuscenes](https://www.nuscenes.org/nuscenes), create a free account
2. Download **Mini** — metadata + blobs (~3.9 GB)
3. Extract into `datasets/raw/` so the structure is:

```
datasets/raw/
├── maps/
├── samples/
├── sweeps/
└── v1.0-mini/
```

### Full trainval (v1.0-trainval) — 850 scenes

1. Download **v1.0-trainval_meta.tgz** (metadata, one file)
2. Download one or more blob archives: **v1.0-trainval01_blobs.tgz**, **v1.0-trainval02_blobs.tgz**, …
3. Extract all of them into `datasets/raw_full/`
4. Run the prepare script to merge everything into the flat layout the devkit expects:

```bash
python scripts/prepare_dataset.py
```

This is idempotent — re-run it each time you download an additional blob.

Expected final layout:
```
datasets/raw_full/
├── maps/
├── samples/
├── sweeps/
└── v1.0-trainval/
```

---

## End-to-End Workflow

```
1. prepare_dataset.py  → merge raw_full blob directories (full dataset only)
2. check_dataset.py    → confirm dataset loaded correctly
3. filter_dataset.py   → find qualifying vehicles → writes datasets/filtered_{version}.csv
4. save_bev.py --batch → generate BEV data for all instances in the CSV
5. check_bev.py        → verify saved BEV data is correct
6. train.py            → train the model → outputs/checkpoints/best_model.pt
7. infer.py            → run inference → outputs/results/predictions.json
```

See [scripts/README.md](scripts/README.md) for full usage details.

---

## Scripts Overview

| Script | Purpose |
|---|---|
| `prepare_dataset.py` | Merge extracted blob directories into the flat layout expected by the devkit |
| `check_dataset.py` | Verify the raw nuScenes dataset loaded correctly |
| `filter_dataset.py` | Find qualifying `vehicle.car` instances; writes a CSV for batch BEV generation |
| `visualize.py` | Rerun 3D visualizer with LiDAR, cameras, boxes, and velocity arrows |
| `save_bev.py` | Generate BEV arrays, crops, labels, and metadata (single instance or batch from CSV) |
| `check_bev.py` | Sanity-check the output of `save_bev.py` |
| `convert_bevs_float16.py` | Convert `full_bevs/` float32 → float16 in-place to halve disk space and training I/O time |
| `train.py` | Train `TemporalVelocityPredictor`; saves best/latest/last checkpoints; supports `--resume`, `--amp`, `--compile` |
| `infer.py` | Load checkpoint, run on val set, save per-sample predictions to JSON; prints latency and error-by-distance summary |
| `create_bevformer_val_infos.py` | Build `nuscenes_infos_temporal_val.pkl` (no CAN bus required) for running BEVFormer on val |
| `match_bevformer_instances.py` | Match BEVFormer predicted boxes to filtered val instances by center-distance |
| `infer_with_bevformer_boxes.py` | Run velocity model using BEVFormer boxes as input; compare against BEVFormer's velocity head |
| `compare_bevformer_thresholds.py` | Aggregate 2m/5m/10m BEVFormer comparison results into a single report |
| `finetune_bevformer.py` | Fine-tune the pretrained model on matched BEVFormer windows with frozen LiDAR encoders |

---

## Configuration

All training hyperparameters live in [configs/train.yaml](configs/train.yaml). Key sections:

```yaml
data:
  use_subframes: false        # interleave far+near BEVs per keyframe
  add_kinematics: true        # append [dt, vx̂, vŷ] to box features
  box_noise: true             # inject camera-only detector noise during training
  use_kalman_velocity: false  # finite-diff velocity for vx̂/vŷ (false = current best)
  residual_velocity: true     # predict (GT_vel − noisy_vhat) instead of full velocity

training:
  T: 4                # temporal window (consecutive keyframes per sample)
  batch_size: 10
  accum_steps: 4      # gradient accumulation — effective batch = 40
  epochs: 30
  lr: 2.0e-4
  split_mode: scene   # 'scene' (official nuScenes splits) or 'temporal'
  scheduler: cosine
  huber_delta: 0.5    # Huber loss transition point

model:
  bev_encoder: lightweight    # 'lightweight' | 'resnet18'
  crop_encoder: lightweight   # 'lightweight' | 'efficientnet'
  temporal_model: transformer # 'gru' | 'transformer'
  transformer_nhead: 4
  transformer_num_layers: 2
  hidden_size: 318
  dropout: 0.35
```

Pass a different config with `python scripts/train.py --config configs/my_experiment.yaml`.

---

## Model Overview

`TemporalVelocityPredictor` takes a window of **T consecutive frames** and predicts `[vx, vy]` for the target vehicle at the last frame.

```
Full BEV   (B, T×22, 500, 500) ─→ BEVEncoder  (B×T batch) ─→ (B, T, 256) ─┐
Crop       (B, T×22,  64,  64) ─→ CropEncoder (B×T batch) ─→ (B, T, 128) ──┼─→ (B, T, 448) ─→ [GRU | Transformer] ─→ (B, hidden) ─→ [vx, vy]
Box params (B, T, box_dim)     ─→ Linear(box_dim→64)       ─→ (B, T,  64) ──┘
```

`box_dim` is 7 by default (`[x,y,z,l,w,h,yaw]`) and 10 when `add_kinematics=True` (appends `[dt, vx̂, vŷ]` — Kalman-filtered velocity estimate from noisy positions). When `residual_velocity=True`, the model predicts `GT_vel − noisy_vhat` and inference adds back the kinematic estimate.

The Transformer variant uses learnable positional encodings and mean-pools all token outputs before the prediction head. The GRU variant uses the final hidden state.

The 22-channel BEV encodes: log density, mean/max/min height, mean intensity, height spread, and 16 height-bin occupancy slices. Labels are normalized during training; normalization stats are saved in the checkpoint. When `residual_velocity=True`, separate `residual_mean`/`residual_std` stats are saved.

See [src/README.md](src/README.md) for full module documentation.

---

## Results

All numbers are evaluated on the official nuScenes **val** split (scene-level, no overlap with training scenes).
The primary metric is **mean vector error** = `‖pred_vel − gt_vel‖` in m/s.

### Best model — `residual_model/models/best_model.pt`

Config: T=4, 2-layer 4-head Transformer, lightweight BEV + crop encoders, 22 BEV channels, `add_kinematics=True`, `box_noise=True` (noise_scale=0.5), `residual_velocity=True`, `use_kalman_velocity=False` (finite-diff kinematic estimate), 30 epochs, Huber loss (δ=0.5), effective batch 40.

| Metric | Value |
|---|---|
| **Mean vector error** | **1.145 m/s** |
| Median vector error | 0.782 m/s |
| P90 vector error | 2.295 m/s |
| P95 vector error | 3.236 m/s |
| Mean latency | 5.82 ms/sample |
| Mean FD baseline error | 2.123 m/s |
| **Model vs FD** | **46.1% better** |

**Error by distance:**

| Range | n | Mean | Median | P90 |
|---|---|---|---|---|
| 0–20 m | 694 | 1.109 m/s | 0.655 m/s | 2.167 m/s |
| 20–40 m | 766 | 1.116 m/s | 0.854 m/s | 2.205 m/s |
| 40–60 m | 102 | 1.610 m/s | 1.376 m/s | 3.054 m/s |

The model substantially outperforms the naive finite-diff kinematic baseline (2.123 m/s) by learning to refine the residual error rather than predict full velocity from scratch.

### BEVFormer diagnostic — `best_model_finetuned`

We evaluated transfer to real camera detector outputs by running BEVFormer-Small on the nuScenes val set and comparing its velocity predictions against ours on matched windows. This is a limited diagnostic, not a full BEVFormer benchmark: BEVFormer is camera-only, while our model also uses LiDAR BEV/crop features and evaluates only frames where a BEVFormer box can be matched to the target vehicle.

**Without adaptation** the pretrained model is 41.9% worse than BEVFormer at the 2m match threshold — the residual corrections learned on GT+synthetic-noise boxes do not directly transfer to BEVFormer's different noise distribution.

**After fine-tuning** (`scripts/finetune_bevformer.py`) on matched BEVFormer windows with frozen LiDAR encoders (only box encoder + temporal model + head updated), the checked-in aggregate exports show lower velocity error on matched windows:

| Threshold | Exported windows | Fine-tuned mean | BEVFormer mean | Improvement |
|---|---|---|---|---|
| **2m** (genuine detections) | 188 | **0.97 m/s** | 2.25 m/s | +56.7% |
| 5m | 426 | **1.51 m/s** | 3.69 m/s | +59.2% |
| 10m | 867 | **2.49 m/s** | 5.04 m/s | +50.5% |

Fine-tuned checkpoint: `outputs/checkpoints/best_model_finetuned.pt`

> **Important caveat:** the current `outputs/results/bevformer_comparison_ft*.json` files are aggregate matched-window exports, not the older 5-instance held-out table. They are useful for debugging the domain gap, but should not be presented as an independent benchmark result. Both fine-tuning and evaluation use the nuScenes val split, windows overlap heavily, and matched detections cover only a subset of target frames.
