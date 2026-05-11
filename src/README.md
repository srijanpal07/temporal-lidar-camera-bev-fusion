# src/

Python package containing the dataset class and model definition used by `scripts/train.py` and `scripts/infer.py`.

```
src/
├── __init__.py
├── bev.py       # Shared BEV helpers
├── dataset.py   # BEVVelocityDataset — temporal sliding-window PyTorch dataset
├── distance_dataset.py # LOS projected-box dataset for distance learning
├── distance_model.py   # Class-conditioned box-only distance regressor
├── distance_video.py   # MP4 renderer for model distance predictions
├── nuscenes_classes.py # Shared nuScenes detection class mapping
├── nuscenes_projection.py # Camera projection helpers for nuScenes annotations
├── nuscenes_video.py # MP4 renderer for projected nuScenes camera boxes
├── model.py     # TemporalVelocityPredictor — BEV encoder + GRU velocity predictor
└── utils.py     # Shared helper utilities
```

All scripts import from this package. Run all scripts from the **project root** so that `src` resolves correctly:

```bash
python scripts/train.py   # not: cd scripts && python train.py
```

---

## `dataset.py` — `BEVVelocityDataset`

PyTorch `Dataset` that reads `metadata.json` and builds a list of **sliding windows** of `T` consecutive frames for each `(scene, instance)` pair. Only frames where `is_valid=True` are used. Windows with non-consecutive frame indices are discarded.

### Constructor

```python
BEVVelocityDataset(meta_path, data_dir, T=3, split='train', val_last_n=10)
```

| Argument | Description |
|---|---|
| `meta_path` | Path to `metadata.json` |
| `data_dir` | Root of `bev_data/` (parent of `full_bevs/`, `crops/`, `labels/`) |
| `T` | Temporal window length — number of consecutive frames per sample |
| `split` | `'train'` or `'val'` |
| `val_last_n` | Number of frames at the end of each scene reserved for validation (default: 10) |

The split is **temporal within each scene**: the last `val_last_n` frames of every scene form the val set; everything before that is train. A gap of T−1 frames at the boundary is left out of both splits to prevent leakage between train and val windows.

### `__getitem__` return values

| Tensor | Shape | Description |
|---|---|---|
| `bev_stack` | `(T*3, 500, 500)` | T full-scene BEV frames concatenated along channel axis |
| `crop_stack` | `(T*3, 64, 64)` | T vehicle-centred crop frames concatenated along channel axis |
| `box_params` | `(T, 7)` | `[x, y, z, length, width, height, yaw]` per frame |
| `label` | `(2,)` | `[vx, vy]` ground-truth velocity at the **last** frame in the window |

---

## `model.py` — `TemporalVelocityPredictor`

Predicts vehicle velocity `[vx, vy]` from a temporal window of T BEV frames, crops, and 3D box parameters.

### Architecture

```
Full BEV  (B, T*3, 500, 500) → split into T → BEVEncoder  → (B, T, 256) ─┐
Crop      (B, T*3, 64,  64 ) → split into T → CropEncoder → (B, T, 128) ──┼→ cat → (B, T, 416) → GRU → (B, 256) → head → (B, 2)
Box params (B, T, 7)         → Linear(7→32) →              (B, T, 32)  ──┘
```

### Sub-modules

| Class | Input | Output | Description |
|---|---|---|---|
| `BEVEncoder` | `(B, 3, 500, 500)` | `(B, 256)` | 4-layer CNN + adaptive avg pool + linear |
| `CropEncoder` | `(B, 3, 64, 64)` | `(B, 128)` | 3-layer CNN + adaptive avg pool + linear |
| `TemporalVelocityPredictor` | bev, crop, box | `(B, 2)` | Encodes T frames separately, feeds GRU, decodes hidden state |

### Constructor

```python
TemporalVelocityPredictor(T=3, box_dim=7, hidden_size=256)
```

### Forward signature

```python
model(bev_stack, crop_stack, box_params) → (B, 2)
```

Outputs are in **normalized label space**. Use `label_mean` and `label_std` from the checkpoint to convert back to m/s:

```python
pred_ms = pred * label_std + label_mean
```

---

## Box Distance Learning Modules

### `distance_dataset.py` — `NuScenesBoxDistanceDataset`

Builds a training set directly from nuScenes projected annotations. Each record
represents one LOS-visible projected object box in one camera view. The model
features are intentionally limited to detector-like metadata:
- normalized 2D box center, size, area, aspect, bottom coordinate, and visible fraction
- nuScenes detection class id
- camera id

Labels are ego-to-object distances in metres. Records also keep metadata such as
scene, camera, annotation token, raw bbox, visibility token, and ego-frame center.

### `distance_model.py` — `ClassConditionedDistanceRegressor`

Small MLP for monocular distance learning from boxes. It concatenates box
features with learned class and camera embeddings, then regresses log-distance.
The class embedding is how different nuScenes object classes get different size
and distance statistics without requiring separate per-class models.

### `distance_video.py`

Loads a trained distance checkpoint, projects LOS boxes for a scene, runs the
distance model on each box, and renders an MP4 with predicted distance, ground
truth distance, and signed error labels.

### `nuscenes_classes.py`

Defines the nuScenes detection class set and maps raw nuScenes category names to
the shared class ids used by projection, training, and evaluation.

### `nuscenes_projection.py`

Projects raw nuScenes sample annotations into camera images using the dataset's
ego pose, calibrated sensor records, and camera intrinsics. The returned records
include 2D image boxes, ego-frame center vectors, ego-to-vehicle distances, and
the visible fraction left after LOS filtering.

### `nuscenes_video.py`

Builds the first nuScenes-only output artifact: an MP4 where each camera frame has
LOS-filtered 2D vehicle boxes drawn on it. The default layout tiles all six
cameras into one video frame in left/center/right surround order, while
single-camera videos can be rendered by passing one camera name through the CLI.
