"""
Saves per-frame BEV data for a specified vehicle instance across all frames
of its scene. Intended to build the training dataset for BEV-based velocity
estimation.

Output directory structure:
    datasets/bev_data_baseline/
    ├── full_bevs/   scene-0061_frame000.npy  → (3, 500, 500) float32
    ├── crops/       scene-0061_frame000.npy  → (3, 64, 64)   float32
    ├── labels/      scene-0061_frame000.npy  → (2,)           float32  [vx, vy]
    └── metadata.json                         → list of per-frame dicts

BEV array channels (all in LiDAR frame):
    Channel 0 : log point density  (log1p of point count per cell)
    Channel 1 : mean height (z)    (metres)
    Channel 2 : max  height (z)    (metres)

BEV coordinate convention:
    row = (BEV_RANGE - x) / VOXEL_SIZE   x forward  → top of image (row 0)
    col = (BEV_RANGE - y) / VOXEL_SIZE   y left      → right of image
    ego sits at pixel (BEV_SIZE//2, BEV_SIZE//2) = (250, 250)

Crop convention:
    A fixed CROP_METRIC_SIZE × CROP_METRIC_SIZE metre window is extracted
    around the vehicle centre in the BEV grid, then resized to
    CROP_SIZE × CROP_SIZE pixels via bilinear interpolation.
    This ensures consistent spatial context regardless of vehicle distance.

Usage:
    python scripts/save_bev.py --instance a3f2c1
    python scripts/save_bev.py --instance a3f2c1 --scene scene-0061
    python scripts/save_bev.py --instance a3f2c1 --output datasets/bev_data_baseline

Arguments:
    --instance  (required) Instance token or suffix from filter_dataset.py output.
    --scene     Scene name (e.g. 'scene-0061'). Auto-detected from instance if omitted.
    --output    Root output directory (default: datasets/bev_data_baseline).
"""

import argparse
import json
import os

import numpy as np
from PIL import Image
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from pyquaternion import Quaternion

# ---------------------------------------------------------------------------
# BEV parameters
# ---------------------------------------------------------------------------

BEV_RANGE        = 50.0                          # metres each side of ego
BEV_SIZE         = 500                           # pixels per side
VOXEL_SIZE       = (BEV_RANGE * 2) / BEV_SIZE   # 0.2 m/px
CROP_METRIC_SIZE = 10.0                          # fixed metric window around vehicle (metres)
CROP_SIZE        = 64                            # output crop size after resize (pixels)

MIN_FRAMES = 39   # warn if instance is visible in fewer frames than this

# ---------------------------------------------------------------------------
# BEV construction
# ---------------------------------------------------------------------------

def build_bev(pts: np.ndarray) -> np.ndarray:
    """
    Convert (N, 3) LiDAR points to a (3, BEV_SIZE, BEV_SIZE) float32 array.

    Channel 0 : log1p point density
    Channel 1 : mean height (z)
    Channel 2 : max  height (z)
    """
    mask = (np.abs(pts[:, 0]) < BEV_RANGE) & (np.abs(pts[:, 1]) < BEV_RANGE)
    pts  = pts[mask]

    rows = np.clip(((BEV_RANGE - pts[:, 0]) / VOXEL_SIZE).astype(int), 0, BEV_SIZE - 1)
    cols = np.clip(((BEV_RANGE - pts[:, 1]) / VOXEL_SIZE).astype(int), 0, BEV_SIZE - 1)

    density    = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    height_sum = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    height_cnt = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    max_height = np.full( (BEV_SIZE, BEV_SIZE), -np.inf, dtype=np.float32)

    np.add.at(density,    (rows, cols), 1.0)
    np.add.at(height_sum, (rows, cols), pts[:, 2])
    np.add.at(height_cnt, (rows, cols), 1.0)
    np.maximum.at(max_height, (rows, cols), pts[:, 2])

    mean_height = np.where(height_cnt > 0, height_sum / height_cnt, 0.0)
    max_height[max_height == -np.inf] = 0.0

    return np.stack([np.log1p(density), mean_height, max_height], axis=0)


def lidar_to_bev_px(x: float, y: float):
    """
    Convert LiDAR (x, y) coordinates to BEV (row, col) pixel indices.
    Returns (row, col) or None if outside BEV range.
    """
    row = int((BEV_RANGE - x) / VOXEL_SIZE)
    col = int((BEV_RANGE - y) / VOXEL_SIZE)
    if 0 <= row < BEV_SIZE and 0 <= col < BEV_SIZE:
        return row, col
    return None


def extract_crop(bev: np.ndarray, row: int, col: int) -> np.ndarray:
    """
    Extract a fixed CROP_METRIC_SIZE × CROP_METRIC_SIZE metre window centred
    on (row, col) from the BEV, then resize to (3, CROP_SIZE, CROP_SIZE).

    Using a metric window ensures consistent spatial context regardless of
    how far the vehicle is from the ego — a car at 10 m and one at 40 m
    will both yield a 10 m × 10 m patch before resizing.

    Zero-pads if the crop window extends outside the BEV boundary.
    """
    half_px = int((CROP_METRIC_SIZE / 2) / VOXEL_SIZE)  # e.g. 5 / 0.2 = 25 px

    r0, r1 = row - half_px, row + half_px
    c0, c1 = col - half_px, col + half_px

    pad_top    = max(0, -r0)
    pad_bottom = max(0, r1 - BEV_SIZE)
    pad_left   = max(0, -c0)
    pad_right  = max(0, c1 - BEV_SIZE)

    if any([pad_top, pad_bottom, pad_left, pad_right]):
        bev = np.pad(bev, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)))
        row += pad_top
        col += pad_left
        half_px_r = half_px
        half_px_c = half_px
    else:
        half_px_r = half_px_c = half_px

    patch = bev[:, row - half_px_r: row + half_px_r,
                   col - half_px_c: col + half_px_c]   # (3, ~50, ~50)

    # Resize each channel to CROP_SIZE × CROP_SIZE via bilinear interpolation
    channels = []
    for c in range(patch.shape[0]):
        img = Image.fromarray(patch[c]).resize(
            (CROP_SIZE, CROP_SIZE), Image.BILINEAR
        )
        channels.append(np.array(img, dtype=np.float32))
    return np.stack(channels, axis=0)   # (3, CROP_SIZE, CROP_SIZE)

# ---------------------------------------------------------------------------
# Velocity
# ---------------------------------------------------------------------------

def velocity_to_lidar_frame(nusc, ann_token: str, lidar_data: dict):
    """
    Transform annotation velocity from global frame → LiDAR frame.
    Returns [vx, vy] as a list, or None if velocity is NaN.
    """
    vel_global = nusc.box_velocity(ann_token)
    if np.any(np.isnan(vel_global)):
        return None

    ego_pose = nusc.get('ego_pose',          lidar_data['ego_pose_token'])
    calib    = nusc.get('calibrated_sensor', lidar_data['calibrated_sensor_token'])

    vel_ego   = Quaternion(ego_pose['rotation']).inverse.rotate(vel_global)
    vel_lidar = Quaternion(calib['rotation']).inverse.rotate(vel_ego)
    return vel_lidar[:2].tolist()   # [vx, vy]

# ---------------------------------------------------------------------------
# nuScenes helpers
# ---------------------------------------------------------------------------

def find_instance_token(nusc, suffix: str) -> str:
    """Return the full instance token matching the given suffix (or exact token)."""
    matches = [inst['token'] for inst in nusc.instance if inst['token'].endswith(suffix)]
    if not matches:
        raise ValueError(f"No instance token ending with '{suffix}' found.")
    if len(matches) > 1:
        raise ValueError(f"Multiple tokens end with '{suffix}': {matches}. Use a longer suffix.")
    return matches[0]


def get_scene_for_instance(nusc, instance_token: str) -> dict:
    """Return the scene dict containing the given instance."""
    inst      = nusc.get('instance', instance_token)
    first_ann = nusc.get('sample_annotation', inst['first_annotation_token'])
    sample    = nusc.get('sample', first_ann['sample_token'])
    return nusc.get('scene', sample['scene_token'])


def collect_ann_map(nusc, instance_token: str) -> dict:
    """
    Build {sample_token: ann_token} for every annotation of this instance.
    Traverses the annotation chain from first to last.
    """
    ann_map   = {}
    inst      = nusc.get('instance', instance_token)
    ann_token = inst['first_annotation_token']
    while ann_token:
        ann = nusc.get('sample_annotation', ann_token)
        ann_map[ann['sample_token']] = ann_token
        ann_token = ann['next']
    return ann_map

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Save per-frame BEV data for a vehicle instance")
    parser.add_argument('--instance', required=True,
                        help="Instance token or suffix of the target vehicle (from filter_dataset.py).")
    parser.add_argument('--scene',  default=None,
                        help="Scene name (e.g. 'scene-0061'). Auto-detected from instance if omitted.")
    parser.add_argument('--output', default=os.path.join('datasets', 'bev_data_baseline'),
                        help="Root output directory (default: datasets/bev_data_baseline).")
    args = parser.parse_args()

    nusc = NuScenes(
        version='v1.0-mini',
        dataroot=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets', 'raw'),
        verbose=True,
    )

    # Resolve instance and scene
    instance_token = find_instance_token(nusc, args.instance)

    if args.scene:
        matches = [s for s in nusc.scene if s['name'] == args.scene]
        if not matches:
            raise ValueError(f"Scene '{args.scene}' not found.")
        scene = matches[0]
    else:
        scene = get_scene_for_instance(nusc, instance_token)

    scene_name = scene['name']
    print(f"Instance : {instance_token}")
    print(f"Scene    : {scene_name}")

    # Collect ordered samples for this scene
    samples, token = [], scene['first_sample_token']
    while token:
        s = nusc.get('sample', token)
        samples.append(s)
        token = s['next']
    print(f"Frames   : {len(samples)}")

    # Annotation map for this instance
    ann_map       = collect_ann_map(nusc, instance_token)
    visible_count = sum(1 for s in samples if s['token'] in ann_map)

    if visible_count < MIN_FRAMES:
        print(f"WARNING: instance visible in only {visible_count}/{len(samples)} frames "
              f"(expected >= {MIN_FRAMES}). Frames without the instance will be skipped.")

    # Output dirs
    full_bev_dir = os.path.join(args.output, 'full_bevs')
    crop_dir     = os.path.join(args.output, 'crops')
    label_dir    = os.path.join(args.output, 'labels')
    for d in [full_bev_dir, crop_dir, label_dir]:
        os.makedirs(d, exist_ok=True)

    metadata    = []
    saved_count = 0

    for frame_idx, sample in enumerate(samples):

        if sample['token'] not in ann_map:
            print(f"  frame {frame_idx:03d}: instance not present — skipping")
            continue

        ann_token = ann_map[sample['token']]
        ann       = nusc.get('sample_annotation', ann_token)

        # LiDAR point cloud
        lidar_token = sample['data']['LIDAR_TOP']
        lidar_data  = nusc.get('sample_data', lidar_token)
        pc  = LidarPointCloud.from_file(nusc.dataroot + '/' + lidar_data['filename'])
        pts = pc.points[:3].T   # (N, 3)

        # Full BEV — (3, 500, 500)
        bev = build_bev(pts)

        # Box in LiDAR frame (returned by get_sample_data)
        _, boxes, _ = nusc.get_sample_data(lidar_token)
        box = next((b for b in boxes if b.token == ann_token), None)
        if box is None:
            print(f"  frame {frame_idx:03d}: box not found in LiDAR data — skipping")
            continue

        center_lidar = box.center.tolist()           # [x, y, z]
        dimensions   = box.wlh[[1, 0, 2]].tolist()  # [length, width, height]
        yaw          = float(box.orientation.yaw_pitch_roll[0])

        # BEV pixel coordinates of vehicle centre
        bev_px   = lidar_to_bev_px(box.center[0], box.center[1])
        is_valid = bev_px is not None

        if bev_px is not None:
            row, col = bev_px
        else:
            row, col = BEV_SIZE // 2, BEV_SIZE // 2
            print(f"  frame {frame_idx:03d}: vehicle outside BEV range — is_valid=False")

        # Crop — fixed 10m×10m window resized to (3, 64, 64)
        crop = extract_crop(bev, row, col)

        # Velocity label — [vx, vy] in LiDAR frame
        vel = velocity_to_lidar_frame(nusc, ann_token, lidar_data)
        if vel is None:
            is_valid = False
            vel      = [float('nan'), float('nan')]
            print(f"  frame {frame_idx:03d}: NaN velocity — is_valid=False")

        label    = np.array(vel, dtype=np.float32)   # (2,)
        speed_gt = float(np.linalg.norm(label)) if is_valid else float('nan')

        # Distance — ego vehicle centre to box centre, both in global frame
        ego_pose     = nusc.get('ego_pose', lidar_data['ego_pose_token'])
        box_global   = np.array(ann['translation'][:2])
        ego_global   = np.array(ego_pose['translation'][:2])
        dist         = float(np.linalg.norm(box_global - ego_global))

        fname = f"{scene_name}_frame{frame_idx:03d}"

        # Only save arrays for valid frames — skip saving NaN labels to disk
        if is_valid:
            np.save(os.path.join(full_bev_dir, f"{fname}.npy"), bev)
            np.save(os.path.join(crop_dir,     f"{fname}.npy"), crop)
            np.save(os.path.join(label_dir,    f"{fname}.npy"), label)
            saved_count += 1

        metadata.append({
            "scene":          scene_name,
            "frame":          frame_idx,
            "fname":          fname,
            "sample_token":   sample['token'],
            "ann_token":      ann_token,
            "instance_token": instance_token,
            "box_3d": {
                "center_lidar":  center_lidar,
                "dimensions":    dimensions,    # [length, width, height]
                "yaw":           yaw,
                "center_bev_px": [row, col],
                # box_params (7,) can be reconstructed in your dataset class as:
                # center_lidar + dimensions + [yaw]
            },
            "distance_to_ego": dist,
            "velocity_gt":     vel,
            "speed_gt":        speed_gt,
            "timestamp":       sample['timestamp'],
            "is_valid":        is_valid,
        })

        print(f"  frame {frame_idx:03d} → {fname}  "
              f"speed={speed_gt:.2f} m/s  dist={dist:.1f} m  valid={is_valid}")

    # Append to metadata.json, deduplicating by fname
    meta_path      = os.path.join(args.output, 'metadata.json')
    existing       = []
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            existing = json.load(f)

    existing_fnames = {e['fname'] for e in existing}
    new_entries     = [m for m in metadata if m['fname'] not in existing_fnames]
    duplicates      = len(metadata) - len(new_entries)

    with open(meta_path, 'w') as f:
        json.dump(existing + new_entries, f, indent=2)

    print(f"\nDone. {saved_count} valid frames saved to {args.output}/")
    if duplicates:
        print(f"Skipped {duplicates} duplicate entries already in metadata.json")
    print(f"metadata.json: {len(existing) + len(new_entries)} total entries → {meta_path}")


if __name__ == '__main__':
    main()
