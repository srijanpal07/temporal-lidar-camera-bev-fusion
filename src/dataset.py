import json
import numpy as np
import torch
from torch.utils.data import Dataset

class BEVVelocityDataset(Dataset):
    """PyTorch dataset that serves sliding windows of T consecutive BEV frames for one vehicle instance.

    Each sample returns (bev_stack, crop_stack, box_params, label):
      bev_stack  — (T*3, 500, 500) stacked full-scene BEV frames
      crop_stack — (T*3, 64, 64)   stacked vehicle-centred crop frames
      box_params — (T, 7)          [x, y, z, l, w, h, yaw] per frame
      label      — (2,)            [vx, vy] ground-truth velocity at the last frame

    Split is temporal within each scene: the last val_last_n frames of every scene form the
    val set; everything before that is train. A T-1 frame gap at the boundary prevents leakage.
    """

    def __init__(self, meta_path, data_dir, T=3, split='train', val_last_n=10,
                 split_scenes=None):
        with open(meta_path) as f:
            all_meta = json.load(f)

        all_meta = [m for m in all_meta if m['is_valid']]

        self.data_dir = data_dir
        self.T        = T

        groups = {}
        for m in all_meta:
            key = (m['scene'], m['instance_token'])
            groups.setdefault(key, []).append(m)
        for key in groups:
            groups[key].sort(key=lambda x: x['frame'])

        self.samples = []

        if split_scenes is not None:
            # Scene-level split: all windows from the assigned scenes go to this split.
            target = set(split_scenes)
            for (scene_name, _), frames in groups.items():
                if scene_name not in target:
                    continue
                for i in range(len(frames) - T + 1):
                    window = frames[i:i + T]
                    if all(window[j+1]['frame'] == window[j]['frame'] + 1
                           for j in range(T - 1)):
                        self.samples.append(window)
        else:
            # Temporal split: last val_last_n frames of every scene held out for val.
            for key, frames in groups.items():
                max_frame   = frames[-1]['frame']
                split_frame = max_frame - val_last_n + 1

                for i in range(len(frames) - T + 1):
                    window = frames[i:i + T]
                    consecutive = all(
                        window[j+1]['frame'] == window[j]['frame'] + 1
                        for j in range(T - 1)
                    )
                    if not consecutive:
                        continue
                    if split == 'train' and window[-1]['frame'] < split_frame:
                        self.samples.append(window)
                    elif split == 'val' and window[0]['frame'] >= split_frame:
                        self.samples.append(window)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        window = self.samples[idx]

        # Full BEV — stack T frames → (T*3, 500, 500)
        bevs = []
        for frame in window:
            bev = np.load(f"{self.data_dir}/full_bevs/{frame['fname']}.npy")
            bevs.append(bev)
        bev_tensor = torch.tensor(
            np.concatenate(bevs, axis=0), dtype=torch.float32
        )

        # Crop — stack T frames → (T*3, 64, 64)
        crops = []
        for frame in window:
            crop = np.load(f"{self.data_dir}/crops/{frame['fname']}.npy")
            crops.append(crop)
        crop_tensor = torch.tensor(
            np.concatenate(crops, axis=0), dtype=torch.float32
        )

        # Box params — (T, 7): [x, y, z, l, w, h, yaw]
        box_params = []
        for frame in window:
            b = frame['box_3d']
            params = b['center_lidar'] + b['dimensions'] + [b['yaw']]
            box_params.append(params)
        box_tensor = torch.tensor(box_params, dtype=torch.float32)  # (T, 7)

        # Label — [vx, vy] at last frame
        label = np.load(f"{self.data_dir}/labels/{window[-1]['fname']}.npy")
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return bev_tensor, crop_tensor, box_tensor, label_tensor