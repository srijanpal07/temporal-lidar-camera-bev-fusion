import numpy as np


BEV_RANGE = 50.0
BEV_SIZE = 500
VOXEL_SIZE = (BEV_RANGE * 2) / BEV_SIZE


def build_bev(points_xyz: np.ndarray) -> np.ndarray:
    """Convert LiDAR points (N, 3) into a 3-channel BEV image."""
    mask = (
        (np.abs(points_xyz[:, 0]) < BEV_RANGE)
        & (np.abs(points_xyz[:, 1]) < BEV_RANGE)
    )
    pts = points_xyz[mask]

    rows = np.clip(((BEV_RANGE - pts[:, 0]) / VOXEL_SIZE).astype(int), 0, BEV_SIZE - 1)
    cols = np.clip(((BEV_RANGE - pts[:, 1]) / VOXEL_SIZE).astype(int), 0, BEV_SIZE - 1)

    density = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    height_sum = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    height_cnt = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    max_height = np.full((BEV_SIZE, BEV_SIZE), -np.inf, dtype=np.float32)

    np.add.at(density, (rows, cols), 1.0)
    np.add.at(height_sum, (rows, cols), pts[:, 2])
    np.add.at(height_cnt, (rows, cols), 1.0)
    np.maximum.at(max_height, (rows, cols), pts[:, 2])

    mean_height = np.where(height_cnt > 0, height_sum / height_cnt, 0.0)
    max_height[max_height == -np.inf] = 0.0

    return np.stack([np.log1p(density), mean_height, max_height], axis=0).astype(np.float32)


def lidar_to_bev_px(x: float, y: float):
    """Map LiDAR-frame metres to continuous BEV pixel coordinates."""
    row = (BEV_RANGE - x) / VOXEL_SIZE
    col = (BEV_RANGE - y) / VOXEL_SIZE
    if 0.0 <= row < BEV_SIZE and 0.0 <= col < BEV_SIZE:
        return row, col
    return None


def bev_px_to_lidar(row: float, col: float):
    """Map continuous BEV pixel coordinates back to LiDAR-frame metres."""
    x = BEV_RANGE - row * VOXEL_SIZE
    y = BEV_RANGE - col * VOXEL_SIZE
    return x, y
