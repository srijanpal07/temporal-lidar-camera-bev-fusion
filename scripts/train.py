import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — no display needed
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from src.dataset import BEVVelocityDataset
from src.model   import TemporalVelocityPredictor

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/train.yaml')
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

DATA_DIR     = cfg['data']['data_dir']
META_PATH    = cfg['data']['meta_path']
CKPT_DIR     = cfg['output']['ckpt_dir']
PLOTS_DIR    = cfg['output']['plots_dir']
SEED         = cfg['training']['seed']
T            = cfg['training']['T']
BATCH_SIZE   = cfg['training']['batch_size']
EPOCHS       = cfg['training']['epochs']
LR           = cfg['training']['lr']
WEIGHT_DECAY = cfg['training']['weight_decay']
VAL_LAST_N   = cfg['training']['val_last_n']
HIDDEN_SIZE  = cfg['model']['hidden_size']
BOX_DIM      = cfg['model']['box_dim']

# --- Reproducibility ---
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"=== Config: {args.config} ===")
print(f"  SEED       = {SEED}")
print(f"  T          = {T}")
print(f"  BATCH_SIZE = {BATCH_SIZE}")
print(f"  EPOCHS     = {EPOCHS}")
print(f"  LR         = {LR}")
print(f"  WEIGHT_DECAY = {WEIGHT_DECAY}")
print(f"  VAL_LAST_N = {VAL_LAST_N}")
print(f"  HIDDEN_SIZE= {HIDDEN_SIZE}")
print(f"  BOX_DIM    = {BOX_DIM}")
print(f"  CKPT_DIR   = {CKPT_DIR}")

# --- Data ---
train_dataset = BEVVelocityDataset(META_PATH, DATA_DIR, T=T,
                                    split='train', val_last_n=VAL_LAST_N)
val_dataset   = BEVVelocityDataset(META_PATH, DATA_DIR, T=T,
                                    split='val',   val_last_n=VAL_LAST_N)

_g = torch.Generator()
_g.manual_seed(SEED)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  generator=_g)
val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

print(f"Train samples: {len(train_dataset)}  Val samples: {len(val_dataset)}")

# --- Label normalization stats (computed from training set only) ---
# Each sample is a list of metadata dicts; last frame holds velocity_gt
train_labels = [window[-1]['velocity_gt'] for window in train_dataset.samples]
all_labels   = torch.tensor(train_labels, dtype=torch.float32)
label_mean   = all_labels.mean(0)             # (2,)
label_std    = all_labels.std(0).clamp(min=1e-6)  # (2,)
print(f"Label mean (vx, vy): {label_mean.tolist()}")
print(f"Label std  (vx, vy): {label_std.tolist()}")

# --- Model ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nCUDA available: {torch.cuda.is_available()} — training on {device}")
label_mean = label_mean.to(device)
label_std  = label_std.to(device)
model   = TemporalVelocityPredictor(T=T, box_dim=BOX_DIM, hidden_size=HIDDEN_SIZE).to(device)
optim   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.MSELoss()

# --- Training loop ---
best_val_loss = float('inf')
train_losses, val_losses = [], []

for epoch in range(EPOCHS):
    # Train
    model.train()
    train_loss = 0.0
    for bev, crop, box, label in train_loader:
        bev, crop, box, label = bev.to(device), crop.to(device), box.to(device), label.to(device)
        label_norm = (label - label_mean) / label_std
        optim.zero_grad()
        pred = model(bev, crop, box)
        loss = loss_fn(pred, label_norm)
        loss.backward()
        optim.step()
        train_loss += loss.item()

    # Validate
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for bev, crop, box, label in val_loader:
            bev, crop, box, label = bev.to(device), crop.to(device), box.to(device), label.to(device)
            label_norm = (label - label_mean) / label_std
            pred = model(bev, crop, box)
            val_loss += loss_fn(pred, label_norm).item()

    train_loss /= len(train_loader)
    val_loss   /= len(val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    print(f"Epoch {epoch+1:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch':       epoch,
            'model_state': model.state_dict(),
            'optim_state': optim.state_dict(),
            'val_loss':    val_loss,
            'T':           T,
            'hidden_size': HIDDEN_SIZE,
            'box_dim':     BOX_DIM,
            'val_last_n':  VAL_LAST_N,
            'seed':        SEED,
            'label_mean':  label_mean.cpu(),
            'label_std':   label_std.cpu(),
        }, os.path.join(CKPT_DIR, 'best_model.pt'))
        print(f"  → Saved best model (val_loss={val_loss:.4f})")

# --- Plot training curves ---
epochs = range(1, EPOCHS + 1)
best_epoch = val_losses.index(min(val_losses)) + 1

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(epochs, train_losses, label='Train loss')
ax.plot(epochs, val_losses,   label='Val loss')
ax.axvline(best_epoch, color='grey', linestyle='--', linewidth=0.8,
           label=f'Best epoch ({best_epoch})')
ax.set_xlabel('Epoch')
ax.set_ylabel('MSE loss (normalized)')
ax.set_title('Training and Validation Loss')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()

plot_path = os.path.join(PLOTS_DIR, 'loss_curve.png')
fig.savefig(plot_path, dpi=150)
plt.close(fig)
print(f"\nLoss curve saved to {plot_path}")
