# CSCI 5527 Final Project — Estimating Vehicle Velocity from Temporal Multi-Camera BEV Representations

Investigates object-level vehicle velocity estimation using temporal Bird's-Eye View (BEV) representations derived from LiDAR point clouds in the nuScenes dataset. Consecutive frames are converted into 22-channel BEV feature maps, and a temporal neural network is trained to regress vehicle velocity using nuScenes ground-truth annotations.

---

## Folder Structure

```
csci5527_final_project/
├── datasets/          # Raw nuScenes data + generated BEV training data  → datasets/README.md
├── src/               # Model and dataset modules                         → src/README.md
├── scripts/           # Data pipeline + training + inference scripts      → scripts/README.md
├── configs/           # Training hyperparameters (train.yaml)
├── outputs/           # Checkpoints, predictions, plots
├── requirements.txt
└── setup.sh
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
| `train.py` | Train `TemporalVelocityPredictor`; saves best checkpoint |
| `infer.py` | Load checkpoint, run on val set, save per-sample predictions to JSON |

---

## Configuration

All training hyperparameters live in [configs/train.yaml](configs/train.yaml):

```yaml
training:
  T: 3                # temporal window (consecutive frames per sample)
  batch_size: 10
  epochs: 50
  lr: 1.0e-4
  val_last_n: 5       # last N frames per scene held out for validation
  scheduler: cosine   # 'cosine' or 'plateau'
  grad_clip: 1.0

model:
  bev_encoder: lightweight    # 'lightweight' | 'resnet18'
  crop_encoder: efficientnet  # 'lightweight' | 'efficientnet'
  bev_channels: 22
  crop_channels: 22
  hidden_size: 256
```

Pass a different config with `python scripts/train.py --config configs/my_experiment.yaml`.

---

## Model Overview

`TemporalVelocityPredictor` takes a window of **T consecutive frames** and predicts `[vx, vy]` for the target vehicle at the last frame.

```
Full BEV   (B, T×22, 500, 500) ─→ BEVEncoder  (B×T batch) ─→ (B, T, 256) ─┐
Crop       (B, T×22,  64,  64) ─→ CropEncoder (B×T batch) ─→ (B, T, 128) ──┼─→ (B, T, 416) ─→ GRU ─→ (B, 256) ─→ [vx, vy]
Box params (B, T, 7)           ─→ Linear(7→32)             ─→ (B, T,  32) ──┘
```

The 22-channel BEV encodes: log density, mean/max/min height, mean intensity, height spread, and 16 height-bin occupancy slices. Labels are normalized to zero-mean unit-variance during training; `label_mean`/`label_std` are saved in the checkpoint for denormalization at inference.

See [src/README.md](src/README.md) for full module documentation.
