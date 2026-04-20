import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.dataset import BEVVelocityDataset
from src.model   import TemporalVelocityPredictor

# --- Config ---
DATA_DIR   = 'datasets/bev_data'
META_PATH  = 'datasets/bev_data/metadata.json'
CKPT_DIR   = 'checkpoints'
T          = 3
BATCH_SIZE = 20
EPOCHS     = 50
LR         = 1e-4
VAL_LAST_N = 10   # last N frames of every scene held out for validation

os.makedirs(CKPT_DIR, exist_ok=True)

print("=== Hyperparameters ===")
print(f"  T          = {T}")
print(f"  BATCH_SIZE = {BATCH_SIZE}")
print(f"  EPOCHS     = {EPOCHS}")
print(f"  LR         = {LR}")
print(f"  VAL_LAST_N = {VAL_LAST_N}")
print(f"  CKPT_DIR   = {CKPT_DIR}")

# --- Data ---
train_dataset = BEVVelocityDataset(META_PATH, DATA_DIR, T=T,
                                    split='train', val_last_n=VAL_LAST_N)
val_dataset   = BEVVelocityDataset(META_PATH, DATA_DIR, T=T,
                                    split='val',   val_last_n=VAL_LAST_N)

train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

print(f"Train samples: {len(train_dataset)}  Val samples: {len(val_dataset)}")

# --- Label normalization stats (computed from training set only) ---
all_labels  = torch.stack([train_dataset[i][3] for i in range(len(train_dataset))])
label_mean  = all_labels.mean(0)   # (2,)
label_std   = all_labels.std(0).clamp(min=1e-6)  # (2,)
print(f"Label mean (vx, vy): {label_mean.tolist()}")
print(f"Label std  (vx, vy): {label_std.tolist()}")

# --- Model ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nCUDA available: {torch.cuda.is_available()} — training on {device}")
label_mean = label_mean.to(device)
label_std  = label_std.to(device)
model  = TemporalVelocityPredictor(T=T).to(device)
optim  = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

# --- Training loop ---
best_val_loss = float('inf')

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

    print(f"Epoch {epoch+1:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch':      epoch,
            'model_state': model.state_dict(),
            'optim_state': optim.state_dict(),
            'val_loss':   val_loss,
            'T':          T,
            'val_last_n': VAL_LAST_N,
            'label_mean': label_mean.cpu(),
            'label_std':  label_std.cpu(),
        }, os.path.join(CKPT_DIR, 'best_model.pt'))
        print(f"  → Saved best model (val_loss={val_loss:.4f})")