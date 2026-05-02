# src/

Python package containing the dataset class and model definition used by `scripts/train.py` and `scripts/infer.py`.

```
src/
├── __init__.py
├── bev.py       # Shared BEV helpers
├── dataset.py   # BEVVelocityDataset — temporal sliding-window PyTorch dataset
├── detection_dataset.py  # CameraVehicleDetectionDataset — RGB-only vehicle detection
├── detection_model.py    # CameraBoxDetector — dense 2D detector + distance head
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

## Camera-only detection modules

### `detection_dataset.py` — `CameraVehicleDetectionDataset`

Builds a detection dataset from **camera frames only**. Each sample is a temporal RGB clip from one configured camera. Ground-truth 2D boxes are created by projecting nuScenes 3D vehicle annotations into the image plane.

Each dataset item returns:
- `image` — `(T*3, H, W)` temporal RGB tensor
- dense training targets for objectness, center offsets, box size, and distance
- padded GT boxes for evaluation

### `detection_model.py` — `CameraBoxDetector`

Dense detector that predicts:
- objectness per grid cell
- center offsets within the cell
- 2D box width and height
- distance to the detected vehicle

`decode_detections(...)` converts model outputs into scored 2D boxes and distances for evaluation.
