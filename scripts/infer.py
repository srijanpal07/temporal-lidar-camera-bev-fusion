import argparse
import json
import os, sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import yaml
from src.dataset import BEVVelocityDataset
from src.model   import TemporalVelocityPredictor
from torch.utils.data import DataLoader

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/train.yaml')
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

DATA_DIR    = cfg['data']['data_dir']
META_PATH   = cfg['data']['meta_path']
CKPT_PATH   = os.path.join(cfg['output']['ckpt_dir'], 'best_model.pt')
RESULTS_DIR = os.path.join(cfg['output'].get('results_dir', 'outputs/results'))

# Load checkpoint
ckpt           = torch.load(CKPT_PATH, map_location='cpu')
T              = ckpt['T']
VAL_LAST_N     = ckpt.get('val_last_n',    5)
SPLIT_MODE     = ckpt.get('split_mode',    'temporal')
VAL_SCENES     = ckpt.get('val_scenes',    None)
USE_SUBFRAMES  = ckpt.get('use_subframes', False)
DELTA_BEV      = ckpt.get('delta_bev',     False)
ADD_KINEMATICS = ckpt.get('add_kinematics', False)
TEMPORAL_MODEL = ckpt.get('temporal_model', 'gru')
HIDDEN_SIZE    = ckpt['hidden_size']
BOX_DIM        = ckpt['box_dim']
DROPOUT        = ckpt.get('dropout',       0.1)
BEV_ENCODER    = ckpt.get('bev_encoder',   'lightweight')
CROP_ENCODER   = ckpt.get('crop_encoder',  'lightweight')
BEV_CHANNELS   = ckpt.get('bev_channels',  3)
CROP_CHANNELS  = ckpt.get('crop_channels', 3)
device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = TemporalVelocityPredictor(T=T, box_dim=BOX_DIM,
                                  hidden_size=HIDDEN_SIZE,
                                  dropout=DROPOUT,
                                  bev_encoder=BEV_ENCODER,
                                  crop_encoder=CROP_ENCODER,
                                  bev_channels=BEV_CHANNELS,
                                  crop_channels=CROP_CHANNELS,
                                  temporal_model=TEMPORAL_MODEL).to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()

label_mean = ckpt['label_mean'].to(device)
label_std  = ckpt['label_std'].to(device)
box_mean   = ckpt['box_mean'].to(device)
box_std    = ckpt['box_std'].to(device)

dataset = BEVVelocityDataset(META_PATH, DATA_DIR, T=T, split='val',
                             val_last_n=VAL_LAST_N, split_scenes=VAL_SCENES,
                             use_subframes=USE_SUBFRAMES, delta_bev=DELTA_BEV,
                             add_kinematics=ADD_KINEMATICS)
loader  = DataLoader(dataset, batch_size=1, shuffle=False)

results   = []
latencies = []

with torch.no_grad():
    for i, (bev, crop, box, label) in enumerate(loader):
        bev, crop, box = bev.to(device), crop.to(device), box.to(device)

        box_norm = (box - box_mean) / box_std

        start = time.perf_counter()
        raw_pred = model(bev, crop, box_norm)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)

        pred = (raw_pred.cpu() * label_std.cpu() + label_mean.cpu()).numpy()[0]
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
            'vector_error': error,
            'latency_ms': latencies[-1],
        })
        print(f"[{i:03d}] gt={speed_gt:.2f}m/s  pred={speed_pred:.2f}m/s  err={error:.3f}  t={latencies[-1]:.1f}ms")

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, 'predictions.json'), 'w') as f:
    json.dump(results, f, indent=2)

mae = np.mean([r['vector_error'] for r in results])
print(f"\nMean vector error:  {mae:.4f} m/s")
print(f"Mean latency:       {np.mean(latencies):.2f} ms/sample")
print(f"Median latency:     {np.median(latencies):.2f} ms/sample")
