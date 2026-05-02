# Scripts

All scripts are run from the **project root**, not from inside `scripts/`.

```
scripts/
├── prepare_dataset.py  # Merge extracted blob directories into devkit-compatible layout
├── check_dataset.py    # Verify raw nuScenes dataset
├── filter_dataset.py   # Find qualifying vehicle instances; write filtered CSV
├── visualize.py        # Rerun 3D visualizer
├── save_bev.py         # Generate BEV training data (single instance or batch)
├── check_bev.py        # Verify save_bev.py output
├── train.py            # Train the velocity prediction model
└── infer.py            # Run inference and save predictions
```

---

## Recommended workflow

```
1. prepare_dataset.py  → merge raw_full blobs (full dataset only, run once per new blob)
2. check_dataset.py    → confirm dataset loads correctly
3. filter_dataset.py   → find qualifying instances → datasets/filtered_{version}.csv
4. save_bev.py --batch → generate all BEVs from the CSV automatically
5. check_bev.py        → verify saved data is correct
6. train.py            → train the model
7. infer.py            → run inference on val set
```

---

## `prepare_dataset.py` — Merge blob directories

After extracting the nuScenes trainval archives into `datasets/raw_full/`, each blob lands in its own subdirectory (`v1.0-trainval01_blobs/`, `v1.0-trainval02_blobs/`, …). This script flattens them into the single root the devkit expects.

Safe to re-run — already-merged files are skipped, empty subdirectories are cleaned up.

```bash
python scripts/prepare_dataset.py                      # uses datasets/raw_full
python scripts/prepare_dataset.py /path/to/raw_full    # explicit path
```

**Expected output:**
```
Processing metadata...
  Moved: v1.0-trainval/
  Moved: maps/
Processing v1.0-trainval01_blobs/
  Moved   samples/LIDAR_TOP/
  ...
Final layout:
  maps/
  samples/
  sweeps/
  v1.0-trainval/

Ready — run: python scripts/check_dataset.py --version full
```

---

## `check_dataset.py` — Raw dataset sanity check

Loads the nuScenes devkit and prints the scene count plus sample annotation details.

```bash
python scripts/check_dataset.py              # full dataset (default)
python scripts/check_dataset.py --version mini
```

| Argument | Default | Description |
|---|---|---|
| `--version` | `full` | `mini` (10 scenes) or `full` (850 scenes) |

---

## `filter_dataset.py` — Find qualifying vehicle instances

Scans all scenes for `vehicle.car` instances satisfying **all** of the following:

1. Visible in at least one front camera (`CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`) in **every** frame
2. Present in **at least 40 frames**
3. Within **50 m** of ego in every frame
4. Average speed > **0.5 m/s** (excludes parked vehicles)

Prints a table to stdout and writes results to `datasets/filtered_{version}.csv` — used by `save_bev.py --batch`.

```bash
python scripts/filter_dataset.py              # full dataset (default)
python scripts/filter_dataset.py --version mini
```

| Argument | Default | Description |
|---|---|---|
| `--version` | `full` | Dataset version to scan |

**Output CSV** (`datasets/filtered_full.csv`):
```
scene,instance_token,avg_speed_mps,num_frames
scene-0239,034d413a26b14ca9aa29b179cebca8a9,0.622,40
...
```

---

## `save_bev.py` — Generate BEV training data

For each qualifying vehicle instance, iterates over all frames in its scene and saves 22-channel BEV arrays, crops, velocity labels, and metadata.

```bash
# Batch mode — process all instances from the filtered CSV (recommended)
python scripts/save_bev.py --batch

# Single instance
python scripts/save_bev.py --instance a3f2c1

# Mini dataset
python scripts/save_bev.py --batch --version mini
```

| Argument | Default | Description |
|---|---|---|
| `--batch` | off | Read `datasets/filtered_{version}.csv` and process all instances |
| `--instance` | — | Instance token or suffix (mutually exclusive with `--batch`) |
| `--scene` | auto | Scene name — auto-detected from instance if omitted |
| `--output` | `datasets/bev_data` | Root output directory |
| `--version` | `full` | Dataset version |

**Output structure:**
```
datasets/bev_data/
├── full_bevs/        scene-XXXX_frameNNN.npy  → (22, 500, 500) float32
├── crops/            scene-XXXX_frameNNN.npy  → (22,  64,  64) float32  [10 m window]
├── crops_context/    scene-XXXX_frameNNN.npy  → (22,  64,  64) float32  [20 m window]
├── labels/           scene-XXXX_frameNNN.npy  → (2,)           float32  [vx, vy m/s]
├── bev_channel_stats.npz                      → per-channel mean/std for normalization
└── metadata.json
```

**BEV channels (22 total):**

| Channel | Content |
|---|---|
| 0 | Log point density |
| 1 | Mean height (z) |
| 2 | Max height (z) |
| 3 | Mean LiDAR intensity |
| 4 | Min height (z) |
| 5 | Height spread (max − min z) |
| 6–21 | Log occupancy per height bin (−1 m to +3 m, 16 equal bins) |

Instances from blobs not yet downloaded are detected via a LiDAR file check and skipped with a `SKIP` message — the batch does not crash.

---

## `check_bev.py` — Verify BEV output

Sanity-checks every entry in `metadata.json` against the saved `.npy` files.

```bash
python scripts/check_bev.py                       # default: datasets/bev_data
python scripts/check_bev.py --data datasets/bev_data
```

| Argument | Default | Description |
|---|---|---|
| `--data` | `datasets/bev_data` | Root bev_data directory to verify |

**Checks performed:**
- All `.npy` files exist for valid frames (and absent for invalid frames)
- Array shapes: `(22, 500, 500)`, `(22, 64, 64)`, `(2,)`
- All arrays are `float32` with no non-finite values
- Density channel has no negative values
- Labels match `velocity_gt` in metadata; no NaN on valid frames
- No duplicate `fname` entries

---

## `train.py` — Train the velocity prediction model

Trains `TemporalVelocityPredictor` end-to-end with MSE loss on normalized `[vx, vy]` labels. Saves the best checkpoint to `outputs/checkpoints/best_model.pt`. Shows a per-batch tqdm progress bar.

```bash
python scripts/train.py                                 # default config
python scripts/train.py --config configs/train.yaml
```

**Config keys (`configs/train.yaml`):**

| Key | Default | Description |
|---|---|---|
| `training.T` | `3` | Temporal window — consecutive frames per sample |
| `training.batch_size` | `10` | Training batch size |
| `training.epochs` | `50` | Total epochs |
| `training.lr` | `1e-4` | Adam learning rate |
| `training.weight_decay` | `0.0` | Adam weight decay |
| `training.val_last_n` | `5` | Last N frames per scene held out for validation |
| `training.scheduler` | `cosine` | LR scheduler: `cosine` or `plateau` |
| `training.grad_clip` | `1.0` | Max gradient norm (0 to disable) |
| `model.bev_encoder` | `lightweight` | BEV encoder: `lightweight` or `resnet18` |
| `model.crop_encoder` | `efficientnet` | Crop encoder: `lightweight` or `efficientnet` |
| `model.bev_channels` | `22` | Must match `BEV_N_CHANNELS` in `save_bev.py` |
| `model.crop_channels` | `22` | Same as `bev_channels` (crops extracted from BEV) |
| `model.hidden_size` | `256` | GRU hidden state size |
| `model.dropout` | `0.1` | Dropout rate in encoder stages |
| `output.ckpt_dir` | `outputs/checkpoints` | Checkpoint save directory |
| `output.plots_dir` | `outputs/plots` | Training curve save directory |

**Expected output:**
```
Epoch 001/050 [train]: 100%|████████| 42/42 [loss=0.8342]
Epoch 001/050 [val]:   100%|████████| 12/12
Epoch 001 | train=0.8231 | val=0.9104 | lr=1.00e-04
  → Saved best model (val_loss=0.9104)
```

---

## `infer.py` — Run inference on the validation set

Loads `outputs/checkpoints/best_model.pt`, runs it on the val set, and saves per-sample predictions to `outputs/results/predictions.json`.

```bash
python scripts/infer.py
```

**Output fields in `predictions.json`:**

| Field | Description |
|---|---|
| `pred_vx`, `pred_vy` | Predicted velocity (m/s) |
| `gt_vx`, `gt_vy` | Ground-truth velocity (m/s) |
| `speed_pred`, `speed_gt` | Scalar speeds |
| `speed_error` | `|speed_pred − speed_gt|` |
| `vector_error` | `‖pred − gt‖` — primary metric |

---

## `visualize.py` — Rerun 3D visualizer

Visualizes a nuScenes scene in [Rerun](https://rerun.io) with LiDAR point clouds, 6 camera feeds, 3D bounding boxes, and velocity arrows.

```bash
python scripts/visualize.py                            # default scene, all vehicles
python scripts/visualize.py --scene scene-0061
python scripts/visualize.py --mode front --scene scene-0061
python scripts/visualize.py --instance a3f2c1
python scripts/visualize.py --instance-only a3f2c1 --scene scene-0061
```

| Argument | Default | Description |
|---|---|---|
| `--mode` | `all` | `all` / `front` / `closest_front` |
| `--scene` | scene index 7 | Scene name, e.g. `scene-0061` |
| `--instance` | — | Token or suffix — annotate one vehicle |
| `--instance-only` | — | Token or suffix — isolate one vehicle (overrides `--mode`) |
