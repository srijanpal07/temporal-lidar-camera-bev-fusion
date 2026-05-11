# Scripts

All scripts are run from the **project root directory**, not from inside `scripts/`.

```
scripts/
├── check_dataset.py   # Verify raw nuScenes dataset
├── filter_dataset.py  # Find qualifying vehicle instances
├── visualize.py       # Rerun 3D visualizer
├── verify_camera_boxes.py # Export camera videos with projected nuScenes boxes
├── distance_pipeline.py # Cache records, train distance model, evaluate validation split
├── test_distance_scene.py # Test one scene with a trained distance checkpoint
├── train_distance.py  # Train distance regressor from LOS 2D boxes
├── eval_distance.py   # Evaluate distance regressor
├── render_distance_video.py # Render videos with model distance predictions
├── save_bev.py        # Generate BEV training data
├── check_bev.py       # Verify save_bev.py output
├── train.py           # Train the velocity prediction model
└── infer.py           # Run inference and save predictions
```

---

## Recommended workflow

```
1. check_dataset.py   → confirm raw dataset is loaded correctly
2. filter_dataset.py  → find instance tokens of qualifying vehicles
3. visualize.py       → inspect a scene or specific vehicle interactively
4. verify_camera_boxes.py → verify LOS projected camera box placement
5. distance_pipeline.py → process/cache distance records, train, and evaluate
6. test_distance_scene.py → render a 15s model-prediction result video for one scene
```

---

## `distance_pipeline.py` — Distance Processing, Training, and Evaluation

Runs the standard distance workflow in one command: process projected box
records, cache them, train the model, and evaluate the held-out validation
scenes.

```bash
python scripts/distance_pipeline.py --config configs/distance.yaml
```

Processed records are cached at:

```bash
outputs/distance/cache/distance_records.json
```

Later runs reuse that cache. Rebuild it only when data/projection settings
changed:

```bash
python scripts/distance_pipeline.py --config configs/distance.yaml --reprocess
```

Useful variants:

```bash
# Build or refresh the cache without training.
python scripts/distance_pipeline.py --config configs/distance.yaml --process-only

# Quick smoke test after caching.
python scripts/distance_pipeline.py --config configs/distance.yaml --epochs 1 --limit-samples 500

# Evaluate an existing checkpoint against the cached validation records.
python scripts/distance_pipeline.py --config configs/distance.yaml --skip-train
```

Outputs:
- `outputs/distance/cache/distance_records.json`
- `outputs/distance/checkpoints/best_distance_model.pt`
- `outputs/distance/plots/distance_training.png`
- `outputs/distance/results/distance_train_history.json`
- `outputs/distance/results/distance_eval.json`

## `test_distance_scene.py` — Scene-Specific Distance Test

Loads a trained distance checkpoint, runs it on every LOS projected box in one
scene, and writes a 15 second MP4 result. Keep this separate from the training
pipeline for qualitative testing on individual scenes.

```bash
python scripts/test_distance_scene.py --scene scene-1094
python scripts/test_distance_scene.py --scene scene-1094 --camera CAM_FRONT
```

Default output:

```bash
outputs/distance/results/scene-1094_all_cameras_distance_predictions.mp4
```

---

## `train_distance.py` — Box-Only Monocular Distance

Trains a small MLP that predicts object distance from detector-like metadata:
LOS 2D box geometry, nuScenes detection class id, and camera id. It does not use
image pixels or LiDAR points as model inputs.

The model predicts log-distance and is class-conditioned with a learned class
embedding. This follows the useful decomposition from the supplied monocular
velocity/distance papers: perception produces boxes, then a lightweight regressor
learns geometry/statistics from those boxes.

```bash
python scripts/train_distance.py --config configs/distance.yaml
```

Outputs:
- `outputs/distance/checkpoints/best_distance_model.pt`
- `outputs/distance/plots/distance_training.png`
- `outputs/distance/results/distance_train_history.json`

## `eval_distance.py` — Distance Evaluation

Evaluates the held-out scene split and reports MAE, RMSE, absolute relative
error, and per-class metrics.

```bash
python scripts/eval_distance.py --checkpoint outputs/distance/checkpoints/best_distance_model.pt
```

## `render_distance_video.py` — Distance Prediction Video

Loads a distance checkpoint, runs the model on every LOS projected box in a
scene, and writes a 15 second MP4 result. Labels show predicted distance, ground
truth distance, and signed error. Box color is green/yellow/red by absolute error.

```bash
python scripts/render_distance_video.py --scene scene-1094
```

Default output:

```bash
outputs/distance/results/scene-1094_all_cameras_distance_predictions.mp4
```

## `verify_camera_boxes.py` — Camera projection video

Exports an MP4 with 2D camera boxes projected from nuScenes annotations.
By default, the output video is a grid containing all six nuScenes cameras.
It writes a standard 30 fps MP4 by repeating the 2 Hz nuScenes keyframes, so
the default `--duration-sec 15` produces a 15 second video.
The projection path draws 2D boxes only and applies a per-camera LOS filter:
low-visibility nuScenes annotations are dropped first, then nearer boxes reserve
image pixels and farther boxes are kept only if their projected center is still
visible and at least half of their projected 2D box remains uncovered.
Use this before changing the detector or distance-vector target code so camera
calibration and box placement are known-good.

```bash
python scripts/verify_camera_boxes.py --scene scene-1094 --duration-sec 15 --show-vectors
python scripts/verify_camera_boxes.py --scene scene-1094 --camera CAM_FRONT --duration-sec 15
```

Outputs default to:

```bash
outputs/projection_checks/
```

Labels show the persistent instance suffix and ego-to-vehicle distance. Add
`--show-vectors` to include the ego-frame `(x, y)` center vector components.

---

## `check_dataset.py` — Raw dataset sanity check

Verifies the nuScenes dataset loads correctly. Prints the total scene count and shows category, 3D translation, velocity, and annotation links for the first 5 annotations in the first sample. No arguments needed.

```bash
python scripts/check_dataset.py
```

**Expected output:**
```
Scenes: 10
category: vehicle.car
translation: [x, y, z]
velocity_xyz: [vx, vy, vz]
prev: <token>  next: <token>
---
```

---

## `filter_dataset.py` — Find qualifying vehicle instances

Scans all 10 scenes for `vehicle.car` instances that satisfy **all** of the following:

1. Visible in at least one front camera (`CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`) in **every** frame of the scene
2. Present in **at least 40 frames** (scenes with fewer frames are excluded)
3. Within **50 m** of the ego vehicle in every frame (stays inside BEV range)
4. Moving at average speed > **0.5 m/s** (excludes parked vehicles)

The `--instance` column prints the **last 4 characters** of the instance token — this short suffix can be passed directly to `--instance` in `visualize.py` and `save_bev.py` (both scripts match by suffix).

```bash
python scripts/filter_dataset.py
```

**Expected output:**
```
Scene           --instance    Avg Speed (m/s)   Frames
-------------------------------------------------------
scene-0553      1349                   5.34          41
scene-0553      278b                   5.25          41
scene-1077      5bf4                  17.02          41
scene-1077      ae3e                  12.97          41
scene-1094      4603                   7.58          40

Total qualifying instances: 5

Example usage:
  python scripts/visualize.py --instance 1349
  python scripts/save_bev.py  --instance 1349
```

---

## `visualize.py` — Rerun 3D visualizer

Visualizes a nuScenes scene in [Rerun](https://rerun.io) with LiDAR point clouds, all 6 camera feeds, 3D bounding boxes, and velocity arrows. The Rerun viewer launches automatically.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--mode` | `all` | Annotation mode (see below) |
| `--scene` | scene index 7 | Scene name, e.g. `scene-0061` |
| `--instance` | — | Instance token or suffix — annotate only this vehicle (applied on top of `--mode`) |
| `--instance-only` | — | Instance token or suffix — isolate a single vehicle (overrides `--mode` and `--instance`) |

### `--mode` options

| Mode | Description |
|---|---|
| `all` (default) | Draw 3D boxes + velocity for every vehicle (360°) |
| `front` | Draw 3D boxes + velocity only for front-camera-visible vehicles |
| `closest_front` | Draw 3D box + velocity for the nearest moving vehicle in front of ego (speed > 0.9 m/s) |

### Examples

```bash
# Default — all vehicles, default scene
python scripts/visualize.py

# Specific scene, all vehicles
python scripts/visualize.py --scene scene-0061

# Front-visible vehicles only
python scripts/visualize.py --mode front --scene scene-0061

# Closest moving vehicle ahead of ego
python scripts/visualize.py --mode closest_front --scene scene-0061

# Annotate one specific vehicle (token from filter_dataset.py)
python scripts/visualize.py --instance a3f2c1

# Isolate one vehicle — its points highlighted in orange, background in grey
python scripts/visualize.py --instance-only a3f2c1 --scene scene-0061
```

### Notes on `--instance` vs `--instance-only`

- **`--instance`** — filters the annotations down to one vehicle but keeps all LiDAR points, all cameras, and all other scene elements. Applied on top of `--mode`, so use `--mode all` (default) to ensure the vehicle is tracked across all frames regardless of camera visibility.
- **`--instance-only`** — highlights the target vehicle's LiDAR points in bright orange, background points in dim grey. All 6 camera feeds are kept. The ego vehicle appears as a labelled box at the LiDAR origin. Only the target vehicle's bounding box is drawn.

> Using `--mode front` with `--instance` may cause the vehicle to disappear in frames where it is not front-visible. Prefer `--mode all` when tracking a specific instance.

---

## `save_bev.py` — Generate BEV training data

For a specified vehicle instance, iterates over all frames in its scene and saves:
- **`datasets/bev_data/full_bevs/`** — full BEV array `(3, 500, 500)` float32
- **`datasets/bev_data/crops/`** — vehicle crop `(3, 64, 64)` float32
- **`datasets/bev_data/labels/`** — velocity label `(2,)` float32 → `[vx, vy]`
- **`datasets/bev_data/metadata.json`** — per-frame metadata list

Arrays are only saved for valid frames (`is_valid=True`). Running the script for multiple instances accumulates all data in the same output directory — duplicate entries are automatically skipped.

See [datasets/README.md](../datasets/README.md) for full details on the output format.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--instance` | **(required)** | Instance token or suffix from `filter_dataset.py` output |
| `--scene` | auto-detected | Scene name (e.g. `scene-0061`). Auto-detected from the instance if omitted |
| `--output` | `datasets/bev_data` | Root output directory |

### Examples

```bash
# Save BEV data for one instance (scene auto-detected)
python scripts/save_bev.py --instance a3f2c1

# Explicit scene
python scripts/save_bev.py --instance a3f2c1 --scene scene-0061

# Custom output directory
python scripts/save_bev.py --instance a3f2c1 --output datasets/bev_data
```

### BEV format details

| Item | Shape | Description |
|---|---|---|
| Full BEV | `(3, 500, 500)` | Channel 0: log density, Channel 1: mean height, Channel 2: max height |
| Crop | `(3, 64, 64)` | Fixed 10 m × 10 m metric window around vehicle, resized via bilinear interpolation |
| Label | `(2,)` | `[vx, vy]` in LiDAR frame (m/s) — regression target |

**BEV range:** ±50 m, **resolution:** 0.2 m/px.
**Crop window:** always 10 m × 10 m in real-world metres before resizing — consistent regardless of vehicle distance.

### Warnings

- If the instance is visible in fewer than 39 of the ~40 frames, a warning is printed. The script still runs and saves what it can.
- Frames with NaN velocity or vehicle outside BEV range are marked `is_valid=False` in metadata and have no `.npy` files saved.

---

## `train.py` — Train the velocity prediction model

Trains `TemporalVelocityPredictor` end-to-end using MSE loss on normalized `[vx, vy]` labels. Validation loss is computed each epoch on the temporal held-out split. The best checkpoint is saved to `outputs/checkpoints/best_model.pt`.

Hyperparameters are loaded from a YAML config file (default: `configs/train.yaml`). Edit that file to change any setting — no need to touch the script.

```bash
# Default config
python scripts/train.py

# Custom config
python scripts/train.py --config configs/train.yaml
```

**Config keys (`configs/train.yaml`):**

| Key | Default | Description |
|---|---|---|
| `training.T` | `3` | Temporal window size (number of consecutive frames per sample) |
| `training.batch_size` | `20` | Training batch size |
| `training.epochs` | `50` | Total training epochs |
| `training.lr` | `1e-4` | Adam learning rate |
| `training.val_last_n` | `10` | Last N frames of every scene held out for validation |
| `output.ckpt_dir` | `outputs/checkpoints` | Directory to save checkpoints |
| `output.plots_dir` | `outputs/plots` | Directory to save training plots |

**Checkpoint contents (`outputs/checkpoints/best_model.pt`):**

| Key | Description |
|---|---|
| `model_state` | Model weights |
| `optim_state` | Adam optimizer state |
| `epoch` | Epoch at which this checkpoint was saved |
| `val_loss` | Validation loss (normalized space) at save time |
| `T` | Temporal window size used during training |
| `label_mean` | Per-component mean of training labels `(2,)` |
| `label_std` | Per-component std of training labels `(2,)` |

**Expected output:**
```
=== Hyperparameters ===
  T          = 3
  BATCH_SIZE = 20
  ...
Label mean (vx, vy): [...]
Label std  (vx, vy): [...]

CUDA available: True — training on cuda
Train samples: 39  Val samples: 38
Epoch 001 | train_loss=X.XXXX | val_loss=X.XXXX
  → Saved best model (val_loss=X.XXXX)
...
Loss curve saved to outputs/plots/loss_curve.png
```

---

## `infer.py` — Run inference on the validation set

Loads `outputs/checkpoints/best_model.pt`, reconstructs the model, runs it on the validation set, and saves per-sample predictions to `outputs/results/predictions.json`. Predictions are denormalized using `label_mean`/`label_std` from the checkpoint.

```bash
python scripts/infer.py
```

**Output — `results/predictions.json`:** a list of objects, one per validation sample:

| Field | Description |
|---|---|
| `sample_idx` | Sample index in the val set |
| `pred_vx`, `pred_vy` | Predicted velocity components (m/s) |
| `gt_vx`, `gt_vy` | Ground-truth velocity components (m/s) |
| `speed_pred`, `speed_gt` | Scalar speeds `‖[vx, vy]‖` (m/s) |
| `speed_error` | `|speed_pred − speed_gt|` |
| `vector_error` | `‖pred − gt‖` — primary evaluation metric |

Also prints mean vector error across all val samples.

**Expected output:**
```
[000] gt=X.XXm/s  pred=X.XXm/s  err=X.XXX
[001] gt=X.XXm/s  pred=X.XXm/s  err=X.XXX
...
Mean vector error: X.XXXX m/s
```

---

## `check_bev.py` — Verify BEV output

Sanity-checks every entry in `metadata.json` against the saved `.npy` files. Run this after `save_bev.py` to confirm everything saved correctly.

### What it checks

- All `.npy` files exist for valid frames (and do **not** exist for invalid frames)
- Array shapes: `(3, 500, 500)`, `(3, 64, 64)`, `(2,)`
- All arrays are `float32`
- BEV arrays contain no non-finite values
- Density channel (channel 0) has no negative values
- Label `[vx, vy]` matches `velocity_gt` in metadata
- No NaN labels on valid frames
- No duplicate `fname` entries in metadata
- `center_bev_px` is within BEV bounds

Prints a pass/fail summary, stats (speed and distance ranges), and a sample frame inspection.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--data` | `datasets/bev_data` | Root bev_data directory to verify |

```bash
# Default
python scripts/check_bev.py

# Custom directory
python scripts/check_bev.py --data datasets/bev_data
```

**Expected output (all passing):**
```
Loaded metadata.json — N entries

Valid frames checked : N
Invalid frames skipped (no arrays expected) : N
Issues found : 0

All checks passed.

--- Stats (valid frames) ---
  speed_gt  : min=X.XX  max=X.XX  mean=X.XX m/s
  dist      : min=X.X   max=X.X   mean=X.X m

--- Sample frame: scene-XXXX_frame000 ---
  full_bev  shape=(3, 500, 500)  min=X.XXX  max=X.XXX
  crop      shape=(3, 64, 64)   min=X.XXX  max=X.XXX
  label     [vx  vy]
  speed_gt  X.XX m/s  dist=X.X m
```
