import json
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from src.dataset import BEVVelocityDataset
from src.model   import TemporalVelocityPredictor
from torch.utils.data import DataLoader

DATA_DIR   = 'datasets/bev_data'
META_PATH  = 'datasets/bev_data/metadata.json'
CKPT_PATH  = 'outputs/checkpoints/best_model.pt'
RESULTS_DIR = 'outputs/results'

# Load checkpoint
ckpt   = torch.load(CKPT_PATH, map_location='cpu')
T          = ckpt['T']
VAL_LAST_N = ckpt['val_last_n']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model      = TemporalVelocityPredictor(T=T).to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()

label_mean = ckpt['label_mean']
label_std  = ckpt['label_std']

dataset = BEVVelocityDataset(META_PATH, DATA_DIR, T=T, split='val',
                             val_last_n=VAL_LAST_N)
loader  = DataLoader(dataset, batch_size=1, shuffle=False)

results = []
with torch.no_grad():
    for i, (bev, crop, box, label) in enumerate(loader):
        bev, crop, box = bev.to(device), crop.to(device), box.to(device)
        pred = (model(bev, crop, box).cpu() * label_std + label_mean).numpy()[0]
        gt   = label.numpy()[0]
        speed_pred = float(np.linalg.norm(pred))
        speed_gt   = float(np.linalg.norm(gt))
        error      = float(np.linalg.norm(pred - gt))

        results.append({
            'sample_idx': i,
            'pred_vx': float(pred[0]), 'pred_vy': float(pred[1]),
            'gt_vx':   float(gt[0]),   'gt_vy':   float(gt[1]),
            'speed_pred': speed_pred,
            'speed_gt':   speed_gt,
            'speed_error': abs(speed_pred - speed_gt),
            'vector_error': error
        })
        print(f"[{i:03d}] gt={speed_gt:.2f}m/s  pred={speed_pred:.2f}m/s  err={error:.3f}")

# Save results
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, 'predictions.json'), 'w') as f:
    json.dump(results, f, indent=2)

mae = np.mean([r['vector_error'] for r in results])
print(f"\nMean vector error: {mae:.4f} m/s")