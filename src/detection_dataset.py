import math
import os
import random

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, box_in_image, view_points
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


VEHICLE_CLASSES = {
    "vehicle.car",
    "vehicle.truck",
    "vehicle.bus.bendy",
    "vehicle.bus.rigid",
    "vehicle.trailer",
    "vehicle.construction",
    "vehicle.emergency.ambulance",
    "vehicle.emergency.police",
}


class CameraVehicleDetectionDataset(Dataset):
    """Camera-only vehicle detection dataset with projected nuScenes boxes."""

    def __init__(
        self,
        dataroot,
        version="v1.0-mini",
        split="train",
        cameras=None,
        image_size=(640, 360),
        output_stride=4,
        clip_offsets=None,
        val_scene_count=2,
        max_boxes=64,
        min_box_size=12,
        max_distance=None,
        verbose=False,
    ):
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if image_size[0] % output_stride != 0 or image_size[1] % output_stride != 0:
            raise ValueError("image_size must be divisible by output_stride.")

        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)
        self.cameras = cameras or [
            "CAM_FRONT",
            "CAM_FRONT_LEFT",
            "CAM_FRONT_RIGHT",
            "CAM_BACK",
            "CAM_BACK_LEFT",
            "CAM_BACK_RIGHT",
        ]
        self.clip_offsets = clip_offsets or [-1, 0, 1]
        self.image_width, self.image_height = image_size
        self.output_stride = output_stride
        self.output_width = self.image_width // output_stride
        self.output_height = self.image_height // output_stride
        self.max_boxes = max_boxes
        self.min_box_size = min_box_size
        self.max_distance = max_distance
        self.split = split

        scenes = list(self.nusc.scene)
        if not 0 < val_scene_count < len(scenes):
            raise ValueError("val_scene_count must be between 1 and number of scenes - 1.")

        selected_scenes = scenes[:-val_scene_count] if split == "train" else scenes[-val_scene_count:]

        self.samples = []
        for scene in selected_scenes:
            sample_token = scene["first_sample_token"]
            while sample_token:
                sample = self.nusc.get("sample", sample_token)
                for camera in self.cameras:
                    self.samples.append((scene["name"], sample["token"], camera))
                sample_token = sample["next"]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        scene_name, sample_token, camera = self.samples[idx]
        sample = self.nusc.get("sample", sample_token)
        cam_token = sample["data"][camera]
        cam_data = self.nusc.get("sample_data", cam_token)
        orig_width, orig_height = cam_data["width"], cam_data["height"]

        boxes = self._collect_gt_boxes(cam_token, cam_data, orig_width, orig_height)
        images = self._load_clip_images(sample, camera)
        images, boxes = self._augment(images, boxes)

        image_tensors = []
        for image in images:
            image_np = np.asarray(image, dtype=np.float32) / 255.0
            image_tensors.append(torch.tensor(image_np.transpose(2, 0, 1), dtype=torch.float32))
        image_tensor = torch.cat(image_tensors, dim=0)

        target, gt_boxes, gt_mask = self._build_targets(boxes)
        return image_tensor, target, gt_boxes, gt_mask, scene_name, sample_token, camera

    def _load_clip_images(self, center_sample, camera):
        images = []
        for offset in self.clip_offsets:
            sample = self._offset_sample(center_sample, offset)
            cam_token = sample["data"][camera]
            cam_data = self.nusc.get("sample_data", cam_token)
            image = Image.open(os.path.join(self.nusc.dataroot, cam_data["filename"])).convert("RGB")
            image = image.resize((self.image_width, self.image_height), Image.BILINEAR)
            images.append(image)
        return images

    def _offset_sample(self, sample, offset):
        current = sample
        key = "next" if offset > 0 else "prev"
        for _ in range(abs(offset)):
            next_token = current[key]
            if not next_token:
                return current
            current = self.nusc.get("sample", next_token)
        return current

    def _collect_gt_boxes(self, cam_token, cam_data, orig_width, orig_height):
        calib = self.nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
        intrinsic = np.array(calib["camera_intrinsic"], dtype=np.float32)
        imsize = (orig_width, orig_height)
        ego_pose = self.nusc.get("ego_pose", cam_data["ego_pose_token"])
        ego_xy = np.array(ego_pose["translation"][:2], dtype=np.float32)

        _, boxes, _ = self.nusc.get_sample_data(cam_token)
        x_scale = self.image_width / orig_width
        y_scale = self.image_height / orig_height

        results = []
        for box in boxes:
            if box.name not in VEHICLE_CLASSES:
                continue
            if not box_in_image(box, intrinsic, imsize, vis_level=BoxVisibility.ANY):
                continue

            corners_3d = box.corners()
            visible = corners_3d[2, :] > 1e-3
            if not np.any(visible):
                continue

            corners_2d = view_points(corners_3d[:, visible], intrinsic, normalize=True)
            x1 = float(np.clip(corners_2d[0].min(), 0, orig_width - 1)) * x_scale
            y1 = float(np.clip(corners_2d[1].min(), 0, orig_height - 1)) * y_scale
            x2 = float(np.clip(corners_2d[0].max(), 0, orig_width - 1)) * x_scale
            y2 = float(np.clip(corners_2d[1].max(), 0, orig_height - 1)) * y_scale

            if x2 <= x1 or y2 <= y1:
                continue

            width = x2 - x1
            height = y2 - y1
            if width < self.min_box_size or height < self.min_box_size:
                continue

            ann = self.nusc.get("sample_annotation", box.token)
            center_global = np.array(ann["translation"][:2], dtype=np.float32)
            distance = float(np.linalg.norm(center_global - ego_xy))
            if self.max_distance is not None and distance > self.max_distance:
                continue

            results.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "width": width,
                    "height": height,
                    "center_x": 0.5 * (x1 + x2),
                    "center_y": 0.5 * (y1 + y2),
                    "distance": distance,
                }
            )

        results.sort(key=lambda item: item["distance"])
        return results

    def _augment(self, images, boxes):
        if self.split != "train":
            return images, boxes

        boxes = [dict(box) for box in boxes]
        images = list(images)

        if random.random() < 0.5:
            images = [image.transpose(Image.FLIP_LEFT_RIGHT) for image in images]
            for box in boxes:
                x1 = self.image_width - box["x2"]
                x2 = self.image_width - box["x1"]
                box["x1"] = x1
                box["x2"] = x2
                box["center_x"] = 0.5 * (x1 + x2)

        if random.random() < 0.8:
            brightness = random.uniform(0.85, 1.15)
            contrast = random.uniform(0.85, 1.15)
            color = random.uniform(0.85, 1.15)
            aug_images = []
            for image in images:
                image = ImageEnhance.Brightness(image).enhance(brightness)
                image = ImageEnhance.Contrast(image).enhance(contrast)
                image = ImageEnhance.Color(image).enhance(color)
                aug_images.append(image)
            images = aug_images

        return images, boxes

    def _build_targets(self, boxes):
        heatmap = np.zeros((1, self.output_height, self.output_width), dtype=np.float32)
        size = np.zeros((self.max_boxes, 2), dtype=np.float32)
        offset = np.zeros((self.max_boxes, 2), dtype=np.float32)
        distance = np.zeros((self.max_boxes, 1), dtype=np.float32)
        indices = np.zeros((self.max_boxes,), dtype=np.int64)
        mask = np.zeros((self.max_boxes,), dtype=np.uint8)
        gt_boxes = np.zeros((self.max_boxes, 5), dtype=np.float32)
        gt_mask = torch.zeros((self.max_boxes,), dtype=torch.bool)

        target_idx = 0
        occupied_cells = set()

        for box in boxes:
            if target_idx >= self.max_boxes:
                break

            cx = box["center_x"] / self.output_stride
            cy = box["center_y"] / self.output_stride
            ix = int(cx)
            iy = int(cy)
            if ix < 0 or ix >= self.output_width or iy < 0 or iy >= self.output_height:
                continue

            flat_index = iy * self.output_width + ix
            if flat_index in occupied_cells:
                continue
            occupied_cells.add(flat_index)

            radius = gaussian_radius(
                math.ceil(box["height"] / self.output_stride),
                math.ceil(box["width"] / self.output_stride),
            )
            draw_umich_gaussian(heatmap[0], (ix, iy), max(1, int(radius)))

            size[target_idx] = np.log(
                np.array(
                    [
                        max(box["width"] / self.output_stride, 1e-3),
                        max(box["height"] / self.output_stride, 1e-3),
                    ],
                    dtype=np.float32,
                )
            )
            offset[target_idx] = np.array([cx - ix, cy - iy], dtype=np.float32)
            distance[target_idx, 0] = np.log(max(box["distance"], 1e-3))
            indices[target_idx] = flat_index
            mask[target_idx] = 1

            gt_boxes[target_idx] = np.array(
                [box["x1"], box["y1"], box["x2"], box["y2"], box["distance"]],
                dtype=np.float32,
            )
            gt_mask[target_idx] = True
            target_idx += 1

        target = {
            "heatmap": torch.tensor(heatmap, dtype=torch.float32),
            "size": torch.tensor(size, dtype=torch.float32),
            "offset": torch.tensor(offset, dtype=torch.float32),
            "distance": torch.tensor(distance, dtype=torch.float32),
            "indices": torch.tensor(indices, dtype=torch.long),
            "mask": torch.tensor(mask, dtype=torch.bool),
        }
        return target, torch.tensor(gt_boxes, dtype=torch.float32), gt_mask


def gaussian_radius(det_h, det_w, min_overlap=0.7):
    a1 = 1
    b1 = det_h + det_w
    c1 = det_w * det_h * (1 - min_overlap) / (1 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 ** 2 - 4 * a1 * c1))
    r1 = (b1 + sq1) / 2

    a2 = 4
    b2 = 2 * (det_h + det_w)
    c2 = (1 - min_overlap) * det_w * det_h
    sq2 = math.sqrt(max(0.0, b2 ** 2 - 4 * a2 * c2))
    r2 = (b2 + sq2) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (det_h + det_w)
    c3 = (min_overlap - 1) * det_w * det_h
    sq3 = math.sqrt(max(0.0, b3 ** 2 - 4 * a3 * c3))
    r3 = (b3 + sq3) / 2
    return min(r1, r2, r3)


def gaussian2d(shape, sigma=1):
    m, n = [(ss - 1.0) / 2.0 for ss in shape]
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h


def draw_umich_gaussian(heatmap, center, radius, k=1):
    diameter = 2 * radius + 1
    gaussian = gaussian2d((diameter, diameter), sigma=diameter / 6)
    x, y = center

    height, width = heatmap.shape[0:2]
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    if left < 0 or right <= 0 or top < 0 or bottom <= 0:
        return heatmap

    masked_heatmap = heatmap[y - top : y + bottom, x - left : x + right]
    masked_gaussian = gaussian[radius - top : radius + bottom, radius - left : radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap
