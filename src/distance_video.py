import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.distance_dataset import box_features
from src.distance_model import ClassConditionedDistanceRegressor
from src.nuscenes_classes import category_to_detection_class, detection_categories
from src.nuscenes_projection import CAMERA_NAMES, project_sample_boxes
from src.nuscenes_video import (
    DEFAULT_VIDEO_CAMERAS,
    draw_frame_header,
    even_int,
    frame_repeat_count,
    get_scene,
    iter_scene_samples,
    load_camera_image,
    open_video_writer,
    resize_width,
    text_box,
    write_video_frame,
)


@dataclass(frozen=True)
class DistancePredictionVideoConfig:
    checkpoint_path: str
    scene_name: str | None = None
    scene_index: int = 0
    cameras: tuple[str, ...] = DEFAULT_VIDEO_CAMERAS
    output_path: str | None = None
    max_frames: int | None = None
    duration_sec: float | None = 15.0
    source_fps: float = 2.0
    output_fps: float = 30.0
    tile_width: int = 480
    single_width: int = 1280
    show_ground_truth: bool = True
    show_error: bool = True
    max_distance: float | None = None
    min_visibility_token: int | None = None
    min_visible_fraction: float | None = None
    min_visible_area: int | None = None
    require_los: bool | None = None


def render_distance_prediction_video(nusc, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_distance_model(config.checkpoint_path, device)
    data_cfg = ckpt["config"]["data"]
    class_names = list(ckpt["class_names"])
    camera_names = tuple(ckpt["camera_names"])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    camera_to_idx = {name: idx for idx, name in enumerate(camera_names)}

    scene = get_scene(nusc, config.scene_name, config.scene_index)
    scene_name = scene["name"]
    samples = list(iter_scene_samples(nusc, scene))
    if config.max_frames is not None:
        samples = samples[: config.max_frames]
    elif config.duration_sec is not None:
        samples = samples[: max(1, int(round(config.duration_sec * config.source_fps)))]
    if not samples:
        raise RuntimeError(f"No samples found for scene {scene_name}")

    output_path = config.output_path or default_distance_output_path(scene_name, config.cameras)
    first_frame, first_count = render_prediction_frame(
        nusc,
        samples[0],
        scene_name,
        0,
        config,
        model,
        device,
        data_cfg,
        class_names,
        class_to_idx,
        camera_to_idx,
    )
    cv2, writer = open_video_writer(output_path, first_frame.size, config.output_fps)
    repeat_count = frame_repeat_count(config.source_fps, config.output_fps)
    video_frame_count = 0
    prediction_count = 0

    try:
        for frame_idx, sample in enumerate(samples):
            if frame_idx == 0:
                frame, count = first_frame, first_count
            else:
                frame, count = render_prediction_frame(
                    nusc,
                    sample,
                    scene_name,
                    frame_idx,
                    config,
                    model,
                    device,
                    data_cfg,
                    class_names,
                    class_to_idx,
                    camera_to_idx,
                )
            prediction_count += count
            for _ in range(repeat_count):
                write_video_frame(cv2, writer, frame)
                video_frame_count += 1
    finally:
        writer.release()

    return output_path, len(samples), video_frame_count, prediction_count


def load_distance_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = ClassConditionedDistanceRegressor(
        feature_dim=len(ckpt["feature_names"]),
        num_classes=len(ckpt["class_names"]),
        num_cameras=len(ckpt["camera_names"]),
        **ckpt["config"]["model"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def render_prediction_frame(
    nusc,
    sample,
    scene_name,
    frame_idx,
    config,
    model,
    device,
    data_cfg,
    class_names,
    class_to_idx,
    camera_to_idx,
):
    if len(config.cameras) == 1:
        image, count = render_prediction_camera(
            nusc,
            sample,
            config.cameras[0],
            config,
            model,
            device,
            data_cfg,
            class_names,
            class_to_idx,
            camera_to_idx,
        )
        image = resize_width(image, config.single_width)
        draw_frame_header(
            image,
            f"{scene_name} | frame {frame_idx:03d} | {config.cameras[0]} | {count} predictions",
        )
        return image, count

    tile_width = even_int(max(2, config.tile_width))
    tile_height = even_int(round(tile_width * 9 / 16))
    grid_cols = 3
    grid_rows = int(np.ceil(len(config.cameras) / grid_cols))
    grid = Image.new("RGB", (tile_width * grid_cols, tile_height * grid_rows), (0, 0, 0))
    total_count = 0

    for idx, camera_name in enumerate(config.cameras):
        tile, count = render_prediction_camera(
            nusc,
            sample,
            camera_name,
            config,
            model,
            device,
            data_cfg,
            class_names,
            class_to_idx,
            camera_to_idx,
        )
        tile = tile.resize((tile_width, tile_height), Image.BILINEAR)
        draw_frame_header(tile, f"{camera_name} | {count} distance predictions")
        x = (idx % grid_cols) * tile_width
        y = (idx // grid_cols) * tile_height
        grid.paste(tile, (x, y))
        total_count += count

    draw_frame_header(
        grid,
        f"{scene_name} | frame {frame_idx:03d} | model distance predictions",
        xy=(8, max(8, grid.height - 22)),
    )
    return grid, total_count


def render_prediction_camera(
    nusc,
    sample,
    camera_name,
    config,
    model,
    device,
    data_cfg,
    class_names,
    class_to_idx,
    camera_to_idx,
):
    image = load_camera_image(nusc, sample, camera_name)
    boxes = project_sample_boxes(
        nusc,
        sample,
        camera_name,
        max_distance=value_or_config(config.max_distance, data_cfg.get("max_distance")),
        include_categories=detection_categories(class_names),
        require_los=value_or_config(config.require_los, data_cfg.get("require_los", True)),
        min_visibility_token=value_or_config(
            config.min_visibility_token,
            data_cfg.get("min_visibility_token", 2),
        ),
        min_visible_fraction=value_or_config(
            config.min_visible_fraction,
            data_cfg.get("min_visible_fraction", 0.5),
        ),
        min_visible_area=value_or_config(config.min_visible_area, data_cfg.get("min_visible_area", 25)),
    )

    predictions = predict_boxes(model, device, boxes, image.size, camera_name, class_to_idx, camera_to_idx)
    draw_distance_predictions(image, predictions, config)
    return image, len(predictions)


def predict_boxes(model, device, boxes, image_size, camera_name, class_to_idx, camera_to_idx):
    image_width, image_height = image_size
    valid = []
    features = []
    class_indices = []
    camera_indices = []
    for box in boxes:
        class_name = category_to_detection_class(box.category_name)
        if class_name not in class_to_idx or camera_name not in camera_to_idx:
            continue
        valid.append((box, class_name))
        features.append(box_features(box, image_width, image_height))
        class_indices.append(class_to_idx[class_name])
        camera_indices.append(camera_to_idx[camera_name])

    if not valid:
        return []

    feature_tensor = torch.tensor(np.stack(features), dtype=torch.float32, device=device)
    class_tensor = torch.tensor(class_indices, dtype=torch.long, device=device)
    camera_tensor = torch.tensor(camera_indices, dtype=torch.long, device=device)
    with torch.no_grad():
        pred_distances = model.predict_distance(feature_tensor, class_tensor, camera_tensor).cpu().numpy()

    records = []
    for (box, class_name), pred_distance in zip(valid, pred_distances):
        records.append(
            {
                "box": box,
                "class_name": class_name,
                "pred_distance": float(pred_distance),
                "gt_distance": float(box.distance_m),
                "error": float(pred_distance - box.distance_m),
            }
        )
    return records


def draw_distance_predictions(image, predictions, config):
    draw = ImageDraw.Draw(image)
    image_width, image_height = image.size
    for item in predictions:
        box = item["box"]
        color = prediction_color(abs(item["error"]))
        x1, y1, x2, y2 = box.bbox_image_px
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{item['class_name']} pred {item['pred_distance']:.1f}m"
        if config.show_ground_truth:
            label += f" gt {item['gt_distance']:.1f}m"
        if config.show_error:
            label += f" e {item['error']:+.1f}"
        draw_prediction_label(draw, (image_width, image_height), box.bbox_image_px, label, color)


def draw_prediction_label(draw, image_size, bbox, label, color):
    image_width, image_height = image_size
    x1, y1, _, _ = bbox
    label_bbox = draw.textbbox((0, 0), label)
    label_width = label_bbox[2] - label_bbox[0] + 6
    label_height = label_bbox[3] - label_bbox[1] + 6
    label_x = int(np.clip(x1, 0, max(0, image_width - label_width)))
    label_y = int(np.clip(y1 - label_height, 0, max(0, image_height - label_height)))
    text_box(draw, (label_x, label_y), label, fill=color)


def prediction_color(abs_error):
    if abs_error < 3.0:
        return (80, 255, 120)
    if abs_error < 8.0:
        return (255, 210, 80)
    return (255, 90, 90)


def value_or_config(value, config_value):
    return config_value if value is None else value


def default_distance_output_path(scene_name, cameras):
    camera_part = "all_cameras" if len(cameras) > 1 else cameras[0]
    return os.path.join("outputs", "distance", "results", f"{scene_name}_{camera_part}_distance_predictions.mp4")
