# CSCI 5527 Final Project — Temporal LiDAR-Camera Fusion for Target Vehicle Velocity Estimation

Estimates per-object vehicle velocity by fusing temporal LiDAR BEV maps, vehicle-centered crops, and 3D box kinematics through a Transformer. Trained with synthetic camera detector noise to bridge the LiDAR-camera domain gap; evaluated on nuScenes.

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
| `save_bev.py` | Generate BEV arrays, crops, labels, and metadata from LiDAR point clouds |
| `train.py` | Train `TemporalVelocityPredictor`; saves best/latest checkpoints; supports `--resume`, `--amp` |
| `infer.py` | Run inference on val set; outputs per-sample predictions, latency, and error-by-distance summary |
| `infer_with_bevformer_boxes.py` | Run model using BEVFormer boxes as input; compare against BEVFormer's velocity head |
| `finetune_bevformer.py` | Fine-tune pretrained model on matched BEVFormer windows with frozen LiDAR encoders |

See [scripts/README.md](scripts/README.md) for the full script list and BEVFormer evaluation workflow.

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

`TemporalVelocityPredictor` takes T consecutive frames and predicts `[vx, vy]` for the target vehicle at the last frame.

```
Full BEV   (B, T×22, 500, 500) ─→ BEVEncoder  ─→ (B, T, 256) ─┐
Crop       (B, T×22,  64,  64) ─→ CropEncoder ─→ (B, T, 128) ──┼─→ (B, T, 448) ─→ Transformer ─→ [vx, vy]
Box params (B, T, 10)          ─→ Linear      ─→ (B, T,  64) ──┘
```

With `residual_velocity=True` (default), the model predicts `GT_vel − noisy_vhat`; inference adds back the kinematic estimate from noisy box positions. Box params include `[x,y,z,l,w,h,yaw,dt,vx̂,vŷ]` — the last two are finite-diff velocity from the (noisy) detector positions.

See [src/README.md](src/README.md) for full module documentation.

---

## Results

Primary metric: **mean vector error** = `‖pred_vel − gt_vel‖` in m/s, evaluated on the official nuScenes val split.

### Base model — `residual_model/models/best_model.pt`

| Metric | Value |
|---|---|
| **Mean vector error** | **1.145 m/s** |
| Median vector error | 0.782 m/s |
| P90 vector error | 2.295 m/s |
| Mean latency | 5.82 ms/sample |
| FD baseline error | 2.123 m/s |
| **vs FD baseline** | **46.1% better** |

| Range | n | Mean | Median | P90 |
|---|---|---|---|---|
| 0–20 m | 694 | 1.109 m/s | 0.655 m/s | 2.167 m/s |
| 20–40 m | 766 | 1.116 m/s | 0.854 m/s | 2.205 m/s |
| 40–60 m | 102 | 1.610 m/s | 1.376 m/s | 3.054 m/s |

### BEVFormer diagnostic — `best_model_finetuned`

Held-out evaluation on 5 instances (excluded from fine-tuning) at matched BEVFormer detection windows. Without adaptation the pretrained model is 41.9% worse than BEVFormer at 2m; after fine-tuning with frozen LiDAR encoders:

| Threshold | Windows | Fine-tuned mean | BEVFormer mean | Improvement |
|---|---|---|---|---|
| **2m** | 46 | **1.11 m/s** | 1.50 m/s | +25.5% |
| 5m | 89 | **1.48 m/s** | 3.19 m/s | +53.5% |
| 10m | 130 | **1.61 m/s** | 3.80 m/s | +57.7% |

Fine-tuned checkpoint: `residual_model/models/best_model_finetuned.pt`

> **Note:** this is a limited diagnostic on 5 held-out instances (~22 effective independent windows after overlap). See the technical report for full caveats.
