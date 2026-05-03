import json
import numpy as np
import torch
from torch.utils.data import Dataset

class BEVVelocityDataset(Dataset):
    """PyTorch dataset that serves sliding windows of T consecutive BEV frames for one vehicle instance.

    Each sample returns (bev_stack, crop_stack, box_params, label):
      bev_stack  — (T_eff * bev_ch, 500, 500) stacked full-scene BEV frames
      crop_stack — (T * 22, 64, 64)           stacked vehicle-centred crop frames
      box_params — (T, box_dim)               [x,y,z,l,w,h,yaw] + optional [dt,vx̂,vŷ] per keyframe
      label      — (2,)                        [vx, vy] ground-truth velocity at the last frame

    T_eff = T * 2 when use_subframes=True (interleaved far+near per keyframe), else T.
    bev_ch = 22 * 2 when delta_bev=True (original + frame diff channels), else 22.
    box_dim = 7 normally; 10 when add_kinematics=True (appends [dt, vx̂, vŷ] per frame, #21/#22).
    """

    def __init__(self, meta_path, data_dir, T=3, split='train', val_last_n=10,
                 split_scenes=None, use_subframes=False, delta_bev=False,
                 add_kinematics=False):
        with open(meta_path) as f:
            all_meta = json.load(f)

        all_meta = [m for m in all_meta if m['is_valid']]

        self.data_dir       = data_dir
        self.T              = T
        self.use_subframes  = use_subframes
        self.delta_bev      = delta_bev
        self.add_kinematics = add_kinematics

        groups = {}
        for m in all_meta:
            key = (m['scene'], m['instance_token'])
            groups.setdefault(key, []).append(m)
        for key in groups:
            groups[key].sort(key=lambda x: x['frame'])

        self.samples = []

        if split_scenes is not None:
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

        # Full BEV — build temporal stack
        bev_list = []
        for frame in window:
            bev_near = np.load(f"{self.data_dir}/full_bevs/{frame['fname']}.npy")
            if self.use_subframes:
                bev_far = np.load(f"{self.data_dir}/full_bevs_far/{frame['fname']}.npy")
                bev_list.extend([bev_far, bev_near])  # far first (older), near second
            else:
                bev_list.append(bev_near)

        bev_stack = np.concatenate(bev_list, axis=0)  # (T_eff * C, H, W)
        bev_tensor = torch.tensor(bev_stack, dtype=torch.float32)

        # Delta-BEV: append frame-to-frame differences as extra channels (#28)
        if self.delta_bev:
            C     = bev_list[0].shape[0]
            T_eff = len(bev_list)
            H, W  = bev_tensor.shape[1], bev_tensor.shape[2]
            frames_t = bev_tensor.reshape(T_eff, C, H, W)
            deltas   = torch.zeros_like(frames_t)
            deltas[1:] = frames_t[1:] - frames_t[:-1]
            bev_tensor = torch.cat([frames_t, deltas], dim=1).reshape(T_eff * 2 * C, H, W)

        # Crop — stack T keyframes → (T*22, 64, 64)
        crops = []
        for frame in window:
            crop = np.load(f"{self.data_dir}/crops/{frame['fname']}.npy")
            crops.append(crop)
        crop_tensor = torch.tensor(
            np.concatenate(crops, axis=0), dtype=torch.float32
        )

        # Box params — (T, 7+): [x, y, z, l, w, h, yaw] + optional [dt, vx̂, vŷ] (#21/#22)
        box_params = []
        for t, frame in enumerate(window):
            b = frame['box_3d']
            params = b['center_lidar'] + b['dimensions'] + [b['yaw']]  # 7 features

            if self.add_kinematics:
                if t == 0:
                    # No previous frame — forward difference using frame 1 if available
                    if len(window) > 1:
                        dt = max((window[1]['timestamp'] - frame['timestamp']) / 1e6, 0.1)
                        pos_next = np.array(window[1]['box_3d']['center_ref'][:2])
                        pos_cur  = np.array(b['center_ref'][:2])
                        vx_hat, vy_hat = (pos_next - pos_cur) / dt
                    else:
                        dt, vx_hat, vy_hat = 0.5, 0.0, 0.0
                else:
                    # Backward difference from previous frame in reference LiDAR frame
                    prev = window[t - 1]
                    dt   = max((frame['timestamp'] - prev['timestamp']) / 1e6, 0.1)
                    pos_cur  = np.array(b['center_ref'][:2])
                    pos_prev = np.array(prev['box_3d']['center_ref'][:2])
                    vx_hat, vy_hat = (pos_cur - pos_prev) / dt
                params += [dt, float(vx_hat), float(vy_hat)]

            box_params.append(params)
        box_tensor = torch.tensor(box_params, dtype=torch.float32)

        # Label — [vx, vy] at last frame
        label = np.load(f"{self.data_dir}/labels/{window[-1]['fname']}.npy")
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return bev_tensor, crop_tensor, box_tensor, label_tensor
