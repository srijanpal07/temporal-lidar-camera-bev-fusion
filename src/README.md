# src/

Python package containing the dataset class and model used by `scripts/train.py` and `scripts/infer.py`.

```
src/
├── __init__.py
├── dataset.py   # BEVVelocityDataset — temporal sliding-window PyTorch dataset
├── model.py     # TemporalVelocityPredictor — BEV encoder + GRU velocity predictor
└── utils.py     # Shared helper utilities
```

Run all scripts from the **project root** so that `src` resolves correctly:

```bash
python scripts/train.py   # not: cd scripts && python train.py
```

---

## `dataset.py` — `BEVVelocityDataset`

PyTorch `Dataset` that reads `metadata.json` and builds **sliding windows** of T consecutive frames for each `(scene, instance)` pair. Only `is_valid=True` frames are used. Windows with non-consecutive frame indices are discarded.

### Constructor

```python
BEVVelocityDataset(meta_path, data_dir, T=3, split='train', val_last_n=5)
```

| Argument | Description |
|---|---|
| `meta_path` | Path to `metadata.json` |
| `data_dir` | Root of `bev_data/` (parent of `full_bevs/`, `crops/`, `labels/`) |
| `T` | Temporal window length — consecutive frames per sample |
| `split` | `'train'` or `'val'` |
| `val_last_n` | Frames at the end of each scene reserved for validation |

**Split logic:** the last `val_last_n` frames of every scene form the val set; everything before is train. A gap of T−1 frames at the boundary prevents leakage.

### `__getitem__` return values

| Tensor | Shape | Description |
|---|---|---|
| `bev_stack` | `(T×22, 500, 500)` | T full-scene BEV frames concatenated on channel axis |
| `crop_stack` | `(T×22, 64, 64)` | T rotation-aligned vehicle crops (10 m window) |
| `box_params` | `(T, 7)` | `[x, y, z, length, width, height, yaw]` per frame |
| `label` | `(2,)` | `[vx, vy]` ground-truth velocity at the **last** frame |

---

## `model.py` — `TemporalVelocityPredictor`

Predicts vehicle velocity `[vx, vy]` from a temporal window of T BEV frames, crops, and 3D box parameters.

### Architecture

```
Full BEV   (B, T×22, 500, 500) ─→ reshape (B×T, 22, 500, 500) ─→ BEVEncoder  ─→ (B, T, 256) ─┐
Crop       (B, T×22,  64,  64) ─→ reshape (B×T, 22,  64,  64) ─→ CropEncoder ─→ (B, T, 128) ──┼─→ cat (B, T, 416) ─→ GRU ─→ (B, 256) ─→ head ─→ (B, 2)
Box params (B, T, 7)           ─→ Linear(7→32)                 ─→             ─→ (B, T,  32) ──┘
```

Both encoders process the full `(B×T)` batch in a single forward pass (not a Python loop over T), then reshape back to `(B, T, features)` before the GRU.

### Sub-modules

| Class | Input | Output | Description |
|---|---|---|---|
| `BEVEncoder` | `(B, 22, 500, 500)` | `(B, 256)` | 4-stage depthwise-separable CNN with residual skips + adaptive avg pool |
| `ResNet18BEVEncoder` | `(B, 22, 500, 500)` | `(B, 256)` | torchvision ResNet18 (no pretrained weights) |
| `CropEncoder` | `(B, 22, 64, 64)` | `(B, 128)` | 3-layer CNN with BatchNorm |
| `EfficientNetCropEncoder` | `(B, 22, 64, 64)` | `(B, 128)` | EfficientNet-B0 (ImageNet pretrained, first conv replaced for 22 channels) |
| `TemporalVelocityPredictor` | bev, crop, box | `(B, 2)` | Combines encoders → GRU → head |

### Constructor

```python
TemporalVelocityPredictor(
    T=3,
    box_dim=7,
    hidden_size=256,
    dropout=0.1,
    bev_encoder='lightweight',   # 'lightweight' | 'resnet18'
    crop_encoder='efficientnet', # 'lightweight' | 'efficientnet'
    bev_channels=22,
    crop_channels=22,
)
```

### Forward signature

```python
model(bev_stack, crop_stack, box_params) → (B, 2)
```

Outputs are in **normalized label space**. Denormalize with stats from the checkpoint:

```python
ckpt = torch.load('outputs/checkpoints/best_model.pt')
pred_ms = pred * ckpt['label_std'] + ckpt['label_mean']
```

### Checkpoint keys

| Key | Description |
|---|---|
| `model_state` | Model weights |
| `optim_state` | Adam optimizer state |
| `sched_state` | LR scheduler state |
| `epoch` | Epoch at which checkpoint was saved |
| `val_loss` | Validation MSE (normalized space) |
| `T` / `hidden_size` / `box_dim` | Architecture hyperparameters |
| `label_mean` / `label_std` | `(2,)` tensors for denormalizing predictions |
| `box_mean` / `box_std` | `(7,)` tensors for normalizing box params at inference |
| `bev_encoder` / `crop_encoder` | Encoder variant strings |
| `bev_channels` / `crop_channels` | Channel counts |
| `dropout` / `scheduler` / `grad_clip` | Training settings |
