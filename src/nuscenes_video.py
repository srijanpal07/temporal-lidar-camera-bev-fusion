import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from src.nuscenes_classes import detection_categories
from src.nuscenes_projection import CAMERA_NAMES, project_sample_boxes


DEFAULT_VIDEO_CAMERAS = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
)

COLORS = [
    (80, 255, 120),
    (80, 220, 255),
    (255, 210, 80),
    (255, 120, 220),
    (190, 160, 255),
    (255, 150, 80),
]


@dataclass(frozen=True)
class ProjectionVideoConfig:
    scene_name: str | None = None
    scene_index: int = 0
    cameras: tuple[str, ...] = DEFAULT_VIDEO_CAMERAS
    output_path: str | None = None
    instance_suffix: str | None = None
    max_distance: float | None = 80.0
    include_categories: set[str] | None = None
    require_los: bool = True
    min_visibility_token: int | None = 2
    min_visible_fraction: float = 0.5
    min_visible_area: int = 25
    max_frames: int | None = None
    duration_sec: float | None = 15.0
    source_fps: float = 2.0
    output_fps: float = 30.0
    tile_width: int = 480
    single_width: int = 1280
    box_style: str = "bbox"
    draw_labels: bool = True
    show_vectors: bool = False
    save_frames_dir: str | None = None


def render_projection_video(nusc, config):
    """Render a nuScenes scene as an MP4 with projected vehicle boxes."""
    scene = get_scene(nusc, config.scene_name, config.scene_index)
    scene_name = scene["name"]
    samples = list(iter_scene_samples(nusc, scene))
    if config.max_frames is not None:
        samples = samples[: config.max_frames]
    elif config.duration_sec is not None:
        frame_count = max(1, int(round(config.duration_sec * config.source_fps)))
        samples = samples[:frame_count]
    if not samples:
        raise RuntimeError(f"No samples found for scene {scene_name}")

    output_path = config.output_path or default_output_path(scene_name, config.cameras)
    if config.save_frames_dir:
        os.makedirs(config.save_frames_dir, exist_ok=True)

    first_frame = render_frame(nusc, samples[0], scene_name, 0, config)
    cv2, writer = open_video_writer(output_path, first_frame.size, config.output_fps)
    repeat_count = frame_repeat_count(config.source_fps, config.output_fps)
    video_frame_count = 0

    try:
        for frame_idx, sample in enumerate(samples):
            frame = first_frame if frame_idx == 0 else render_frame(nusc, sample, scene_name, frame_idx, config)
            for _ in range(repeat_count):
                write_video_frame(cv2, writer, frame)
                video_frame_count += 1
            if config.save_frames_dir:
                frame.save(os.path.join(config.save_frames_dir, f"{frame_idx:03d}.png"))
    finally:
        writer.release()

    return output_path, len(samples), video_frame_count


def get_scene(nusc, scene_name, scene_index):
    if scene_name is not None:
        matches = [scene for scene in nusc.scene if scene["name"] == scene_name]
        if not matches:
            available = ", ".join(scene["name"] for scene in nusc.scene)
            raise ValueError(f"Scene {scene_name!r} not found. Available scenes: {available}")
        return matches[0]

    if scene_index < 0 or scene_index >= len(nusc.scene):
        raise ValueError(f"scene_index must be between 0 and {len(nusc.scene) - 1}.")
    return nusc.scene[scene_index]


def iter_scene_samples(nusc, scene):
    sample_token = scene["first_sample_token"]
    while sample_token:
        sample = nusc.get("sample", sample_token)
        yield sample
        sample_token = sample["next"]


def render_frame(nusc, sample, scene_name, frame_idx, config):
    if len(config.cameras) == 1:
        return render_single_camera_frame(nusc, sample, scene_name, frame_idx, config)
    return render_camera_grid_frame(nusc, sample, scene_name, frame_idx, config)


def render_single_camera_frame(nusc, sample, scene_name, frame_idx, config):
    camera_name = config.cameras[0]
    image, boxes = render_camera(nusc, sample, camera_name, config)
    image = resize_width(image, config.single_width)
    draw_frame_header(
        image,
        f"{scene_name} | frame {frame_idx:03d} | {camera_name} | {len(boxes)} objects",
    )
    return image


def render_camera_grid_frame(nusc, sample, scene_name, frame_idx, config):
    tile_width = even_int(max(2, config.tile_width))
    tile_height = even_int(round(tile_width * 9 / 16))
    grid_cols = 3
    grid_rows = int(np.ceil(len(config.cameras) / grid_cols))

    tiles = []
    counts = []
    for camera_name in config.cameras:
        image, boxes = render_camera(nusc, sample, camera_name, config)
        image = image.resize((tile_width, tile_height), Image.BILINEAR)
        draw_frame_header(image, f"{camera_name} | {len(boxes)} objects")
        tiles.append(image)
        counts.append(len(boxes))

    grid = Image.new("RGB", (tile_width * grid_cols, tile_height * grid_rows), (0, 0, 0))
    for idx, tile in enumerate(tiles):
        x = (idx % grid_cols) * tile_width
        y = (idx // grid_cols) * tile_height
        grid.paste(tile, (x, y))

    draw_frame_header(
        grid,
        f"{scene_name} | frame {frame_idx:03d} | {sum(counts)} projected objects",
        xy=(8, max(8, grid.height - 22)),
    )
    return grid


def render_camera(nusc, sample, camera_name, config):
    image = load_camera_image(nusc, sample, camera_name)
    boxes = project_sample_boxes(
        nusc,
        sample,
        camera_name,
        max_distance=config.max_distance,
        include_categories=config.include_categories or detection_categories(),
        require_los=config.require_los,
        min_visibility_token=config.min_visibility_token,
        min_visible_fraction=config.min_visible_fraction,
        min_visible_area=config.min_visible_area,
    )
    if config.instance_suffix:
        boxes = [box for box in boxes if box.instance_token.endswith(config.instance_suffix)]

    draw_projected_boxes(
        image,
        boxes,
        box_style=config.box_style,
        draw_labels=config.draw_labels,
        show_vectors=config.show_vectors,
    )
    return image, boxes


def load_camera_image(nusc, sample, camera_name):
    cam_data = nusc.get("sample_data", sample["data"][camera_name])
    image_path = os.path.join(nusc.dataroot, cam_data["filename"])
    return Image.open(image_path).convert("RGB")


def draw_projected_boxes(image, boxes, box_style, draw_labels, show_vectors):
    draw = ImageDraw.Draw(image)
    image_width, image_height = image.size

    for box in boxes:
        color = color_for_instance(box.instance_token)
        if box_style in {"wire", "both"}:
            for start, end in box.line_segments_px:
                draw.line(
                    [
                        clamp_point(start, image_width, image_height),
                        clamp_point(end, image_width, image_height),
                    ],
                    fill=color,
                    width=3,
                )

        if box_style in {"bbox", "both"}:
            x1, y1, x2, y2 = box.bbox_image_px
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        if draw_labels:
            draw_box_label(draw, image.size, box, color, show_vectors)


def draw_box_label(draw, image_size, box, color, show_vectors):
    image_width, image_height = image_size
    class_name = box.category_name.replace("vehicle.", "")
    label = f"{box.instance_token[-4:]} {class_name} {box.distance_m:.1f}m"
    if show_vectors:
        ego_x, ego_y = box.center_ego_m[:2]
        label += f" ({ego_x:.1f}, {ego_y:.1f})"

    x1, y1, _, _ = box.bbox_image_px
    label_bbox = draw.textbbox((0, 0), label)
    label_width = label_bbox[2] - label_bbox[0] + 6
    label_height = label_bbox[3] - label_bbox[1] + 6
    label_x = int(np.clip(x1, 0, max(0, image_width - label_width)))
    label_y = int(np.clip(y1 - label_height, 0, max(0, image_height - label_height)))
    text_box(draw, (label_x, label_y), label, fill=color)


def color_for_instance(instance_token):
    try:
        color_idx = int(instance_token[-2:], 16) % len(COLORS)
    except ValueError:
        color_idx = sum(ord(char) for char in instance_token) % len(COLORS)
    return COLORS[color_idx]


def clamp_point(point, image_width, image_height):
    margin = 2 * max(image_width, image_height)
    x = int(round(np.clip(point[0], -margin, image_width + margin)))
    y = int(round(np.clip(point[1], -margin, image_height + margin)))
    return x, y


def text_box(draw, xy, text, fill):
    x, y = xy
    bbox = draw.textbbox((x, y), text)
    pad = 3
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=(0, 0, 0),
    )
    draw.text((x, y), text, fill=fill)


def draw_frame_header(image, text, xy=(8, 8)):
    draw = ImageDraw.Draw(image)
    text_box(draw, xy, text, fill=(255, 255, 255))


def resize_width(image, width):
    width = even_int(max(2, width))
    height = even_int(round(image.height * (width / image.width)))
    return image.resize((width, height), Image.BILINEAR)


def even_int(value):
    value = int(value)
    return value if value % 2 == 0 else value + 1


def frame_repeat_count(source_fps, output_fps):
    if source_fps <= 0 or output_fps <= 0:
        raise ValueError("source_fps and output_fps must be positive.")
    return max(1, int(round(output_fps / source_fps)))


def default_output_path(scene_name, cameras):
    camera_part = "all_cameras" if len(cameras) > 1 else cameras[0]
    return os.path.join("outputs", "projection_checks", f"{scene_name}_{camera_part}_boxes.mp4")


def open_video_writer(path, frame_size, fps):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for MP4 export. Install opencv-python.") from exc

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return cv2, writer


def write_video_frame(cv2, writer, image):
    frame = np.asarray(image)
    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
