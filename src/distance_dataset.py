import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from torch.utils.data import Dataset

from src.nuscenes_classes import (
    NUSCENES_DETECTION_CLASSES,
    category_to_detection_class,
    detection_categories,
)
from src.nuscenes_projection import CAMERA_NAMES, project_sample_boxes


BOX_FEATURE_NAMES = [
    "cx_norm",
    "cy_norm",
    "width_norm",
    "height_norm",
    "log_width_norm",
    "log_height_norm",
    "log_area_norm",
    "log_aspect",
    "bottom_norm",
    "visible_fraction",
]


def normalize_distance_record(record):
    """Convert cached JSON-compatible records back to training-ready types."""
    normalized = dict(record)
    normalized["features"] = np.asarray(normalized["features"], dtype=np.float32)
    normalized["class_idx"] = int(normalized["class_idx"])
    normalized["camera_idx"] = int(normalized["camera_idx"])
    normalized["bbox"] = tuple(float(v) for v in normalized["bbox"])

    for key in ("distance", "depth", "ego_x", "ego_y", "visible_fraction"):
        if key in normalized:
            normalized[key] = np.float32(normalized[key])

    return normalized


def distance_records_to_jsonable(records):
    """Convert distance records containing numpy values into plain JSON values."""
    return [_jsonable_value(record) for record in records]


def distance_records_from_jsonable(records):
    return [normalize_distance_record(record) for record in records]


def _jsonable_value(value):
    if isinstance(value, dict):
        return {key: _jsonable_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class NuScenesBoxDistanceDataset(Dataset):
    """LOS projected nuScenes boxes for class-conditioned distance regression.

    The model input is intentionally limited to detector-like metadata: 2D box
    geometry, object class id, and camera id. No image pixels or LiDAR points are
    returned as features.
    """

    def __init__(
        self,
        dataroot,
        version="v1.0-mini",
        split="train",
        cameras=None,
        class_names=None,
        val_scene_count=2,
        max_distance=80.0,
        min_visibility_token=2,
        min_visible_fraction=0.5,
        min_visible_area=25,
        require_los=True,
        verbose=False,
        records=None,
    ):
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        self.split = split
        self.cameras = tuple(cameras or CAMERA_NAMES)
        self.camera_to_idx = {camera: idx for idx, camera in enumerate(self.cameras)}
        self.class_names = list(class_names or NUSCENES_DETECTION_CLASSES)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.include_categories = detection_categories(self.class_names)
        self.feature_names = list(BOX_FEATURE_NAMES)

        if records is not None:
            self.records = distance_records_from_jsonable(records)
            return

        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)

        scenes = list(self.nusc.scene)
        if not 0 < val_scene_count < len(scenes):
            raise ValueError("val_scene_count must be between 1 and number of scenes - 1.")
        selected_scenes = scenes[:-val_scene_count] if split == "train" else scenes[-val_scene_count:]

        self.records = []
        for scene in selected_scenes:
            sample_token = scene["first_sample_token"]
            while sample_token:
                sample = self.nusc.get("sample", sample_token)
                for camera in self.cameras:
                    cam_data = self.nusc.get("sample_data", sample["data"][camera])
                    image_width = int(cam_data["width"])
                    image_height = int(cam_data["height"])
                    projected_boxes = project_sample_boxes(
                        self.nusc,
                        sample,
                        camera,
                        max_distance=max_distance,
                        include_categories=self.include_categories,
                        require_los=require_los,
                        min_visibility_token=min_visibility_token,
                        min_visible_fraction=min_visible_fraction,
                        min_visible_area=min_visible_area,
                    )
                    for box in projected_boxes:
                        detection_class = category_to_detection_class(box.category_name)
                        if detection_class not in self.class_to_idx:
                            continue
                        if box.distance_m <= 0 or not np.isfinite(box.distance_m):
                            continue

                        features = box_features(box, image_width, image_height)
                        self.records.append(
                            {
                                "features": features.astype(np.float32),
                                "class_idx": self.class_to_idx[detection_class],
                                "class_name": detection_class,
                                "camera_idx": self.camera_to_idx[camera],
                                "camera": camera,
                                "distance": np.float32(box.distance_m),
                                "depth": np.float32(box.depth_m),
                                "ego_x": np.float32(box.center_ego_m[0]),
                                "ego_y": np.float32(box.center_ego_m[1]),
                                "bbox": tuple(float(v) for v in box.bbox_image_px),
                                "visible_fraction": np.float32(box.visible_fraction),
                                "visibility_token": box.visibility_token,
                                "scene": scene["name"],
                                "sample_token": sample["token"],
                                "ann_token": box.ann_token,
                                "instance_token": box.instance_token,
                                "image_path": os.path.join(self.nusc.dataroot, cam_data["filename"]),
                            }
                        )
                sample_token = sample["next"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        return {
            "features": torch.tensor(record["features"], dtype=torch.float32),
            "class_idx": torch.tensor(record["class_idx"], dtype=torch.long),
            "camera_idx": torch.tensor(record["camera_idx"], dtype=torch.long),
            "distance": torch.tensor(record["distance"], dtype=torch.float32),
            "log_distance": torch.tensor(np.log(record["distance"]), dtype=torch.float32),
            "record_idx": torch.tensor(idx, dtype=torch.long),
        }


def box_features(box, image_width, image_height):
    x1, y1, x2, y2 = box.bbox_image_px
    width_px = max(x2 - x1, 1.0)
    height_px = max(y2 - y1, 1.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    eps = 1e-6
    width_norm = width_px / image_width
    height_norm = height_px / image_height
    area_norm = width_norm * height_norm
    return np.array(
        [
            cx / image_width,
            cy / image_height,
            width_norm,
            height_norm,
            np.log(width_norm + eps),
            np.log(height_norm + eps),
            np.log(area_norm + eps),
            np.log((width_norm + eps) / (height_norm + eps)),
            y2 / image_height,
            box.visible_fraction,
        ],
        dtype=np.float32,
    )


def summarize_records(records, class_names):
    per_class = {name: 0 for name in class_names}
    distances = []
    for record in records:
        per_class[record["class_name"]] += 1
        distances.append(float(record["distance"]))
    distances = np.asarray(distances, dtype=np.float32)
    return {
        "count": len(records),
        "per_class": per_class,
        "distance_min": float(distances.min()) if len(distances) else 0.0,
        "distance_mean": float(distances.mean()) if len(distances) else 0.0,
        "distance_max": float(distances.max()) if len(distances) else 0.0,
    }
