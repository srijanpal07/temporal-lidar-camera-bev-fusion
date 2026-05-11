from dataclasses import dataclass, replace

import numpy as np
from pyquaternion import Quaternion


CAMERA_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

BOX_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


@dataclass(frozen=True)
class ProjectedBox:
    ann_token: str
    instance_token: str
    category_name: str
    visibility_token: str
    distance_m: float
    depth_m: float
    center_ego_m: np.ndarray
    center_camera_m: np.ndarray
    center_image_px: tuple[float, float] | None
    bbox_image_px: tuple[float, float, float, float]
    line_segments_px: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    visible_corner_count: int
    visible_fraction: float = 1.0


def is_vehicle_category(category_name):
    return category_name.startswith("vehicle.")


def box_in_camera_frame(nusc, ann_token, cam_data):
    """Return a nuScenes Box transformed from global coordinates into a camera frame."""
    box = nusc.get_box(ann_token)
    ego_pose = nusc.get("ego_pose", cam_data["ego_pose_token"])
    cam_calib = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])

    box.translate(-np.array(ego_pose["translation"], dtype=np.float64))
    box.rotate(Quaternion(ego_pose["rotation"]).inverse)
    box.translate(-np.array(cam_calib["translation"], dtype=np.float64))
    box.rotate(Quaternion(cam_calib["rotation"]).inverse)
    return box


def annotation_center_in_ego(nusc, ann, sample_data):
    """Return the annotation center vector in the ego frame for this sensor timestamp."""
    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    center_global = np.array(ann["translation"], dtype=np.float64)
    ego_translation = np.array(ego_pose["translation"], dtype=np.float64)
    return np.array(Quaternion(ego_pose["rotation"]).inverse.rotate(center_global - ego_translation))


def project_camera_points(points_camera, intrinsic):
    points_camera = np.asarray(points_camera, dtype=np.float64)
    projected = points_camera @ np.asarray(intrinsic, dtype=np.float64).T
    return projected[:, :2] / projected[:, 2:3]


def clip_segment_to_near_plane(point_a, point_b, near_plane=0.1):
    point_a = np.asarray(point_a, dtype=np.float64)
    point_b = np.asarray(point_b, dtype=np.float64)
    z_a = point_a[2]
    z_b = point_b[2]
    inside_a = z_a >= near_plane
    inside_b = z_b >= near_plane

    if inside_a and inside_b:
        return point_a, point_b
    if not inside_a and not inside_b:
        return None

    denom = z_b - z_a
    if abs(denom) < 1e-9:
        return None

    t = (near_plane - z_a) / denom
    intersection = point_a + t * (point_b - point_a)
    if inside_a:
        return point_a, intersection
    return intersection, point_b


def project_annotation_to_camera(nusc, ann_token, cam_data, near_plane=0.1):
    """Project one sample_annotation into one camera image.

    The returned 3D wireframe segments are clipped against the positive camera-z
    near plane before projection. This avoids the common failure mode where boxes
    that cross behind the camera create giant, misleading image lines.
    """
    ann = nusc.get("sample_annotation", ann_token)
    cam_calib = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
    intrinsic = np.array(cam_calib["camera_intrinsic"], dtype=np.float64)
    image_width = int(cam_data["width"])
    image_height = int(cam_data["height"])

    box_camera = box_in_camera_frame(nusc, ann_token, cam_data)
    corners_camera = box_camera.corners().T

    line_segments = []
    projected_points = []
    for start_idx, end_idx in BOX_EDGES:
        clipped = clip_segment_to_near_plane(
            corners_camera[start_idx],
            corners_camera[end_idx],
            near_plane=near_plane,
        )
        if clipped is None:
            continue

        points_2d = project_camera_points(np.stack(clipped, axis=0), intrinsic)
        if not np.all(np.isfinite(points_2d)):
            continue

        segment = (
            (float(points_2d[0, 0]), float(points_2d[0, 1])),
            (float(points_2d[1, 0]), float(points_2d[1, 1])),
        )
        line_segments.append(segment)
        projected_points.append(points_2d)

    if not projected_points:
        return None

    projected_points = np.concatenate(projected_points, axis=0)
    x_min, y_min = projected_points.min(axis=0)
    x_max, y_max = projected_points.max(axis=0)
    if x_max < 0 or y_max < 0 or x_min > image_width - 1 or y_min > image_height - 1:
        return None

    bbox = (
        float(np.clip(x_min, 0, image_width - 1)),
        float(np.clip(y_min, 0, image_height - 1)),
        float(np.clip(x_max, 0, image_width - 1)),
        float(np.clip(y_max, 0, image_height - 1)),
    )
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None

    visible_corner_count = 0
    corners_in_front = corners_camera[:, 2] >= near_plane
    if np.any(corners_in_front):
        corner_pixels = project_camera_points(corners_camera[corners_in_front], intrinsic)
        visible_corner_count = int(
            np.sum(
                (corner_pixels[:, 0] >= 0)
                & (corner_pixels[:, 0] <= image_width - 1)
                & (corner_pixels[:, 1] >= 0)
                & (corner_pixels[:, 1] <= image_height - 1)
            )
        )

    center_image = None
    if box_camera.center[2] >= near_plane:
        center_px = project_camera_points(np.asarray([box_camera.center]), intrinsic)[0]
        if np.all(np.isfinite(center_px)):
            center_image = (float(center_px[0]), float(center_px[1]))

    center_ego = annotation_center_in_ego(nusc, ann, cam_data)
    distance = float(np.linalg.norm(center_ego[:2]))
    in_front_depths = corners_camera[corners_camera[:, 2] >= near_plane, 2]
    depth = float(in_front_depths.min()) if len(in_front_depths) else float(box_camera.center[2])
    return ProjectedBox(
        ann_token=ann_token,
        instance_token=ann["instance_token"],
        category_name=ann["category_name"],
        visibility_token=ann.get("visibility_token", ""),
        distance_m=distance,
        depth_m=depth,
        center_ego_m=center_ego.astype(np.float32),
        center_camera_m=box_camera.center.astype(np.float32),
        center_image_px=center_image,
        bbox_image_px=bbox,
        line_segments_px=tuple(line_segments),
        visible_corner_count=visible_corner_count,
    )


def project_sample_boxes(
    nusc,
    sample,
    camera_name,
    max_distance=None,
    include_categories=None,
    require_los=True,
    min_visibility_token=2,
    min_visible_fraction=0.5,
    min_visible_area=25,
    near_plane=0.1,
):
    cam_data = nusc.get("sample_data", sample["data"][camera_name])
    image_size = (int(cam_data["width"]), int(cam_data["height"]))
    projected = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        if include_categories is None:
            if not is_vehicle_category(ann["category_name"]):
                continue
        elif ann["category_name"] not in include_categories:
            continue
        if min_visibility_token is not None:
            try:
                visibility_token = int(ann.get("visibility_token", 0))
            except (TypeError, ValueError):
                visibility_token = 0
            if visibility_token < min_visibility_token:
                continue

        center_ego = annotation_center_in_ego(nusc, ann, cam_data)
        distance = float(np.linalg.norm(center_ego[:2]))
        if max_distance is not None and distance > max_distance:
            continue

        projected_box = project_annotation_to_camera(
            nusc,
            ann_token,
            cam_data,
            near_plane=near_plane,
        )
        if projected_box is not None:
            projected.append(projected_box)

    if require_los:
        projected = filter_line_of_sight_boxes(
            projected,
            image_size=image_size,
            min_visible_fraction=min_visible_fraction,
            min_visible_area=min_visible_area,
        )

    return sorted(projected, key=lambda item: item.distance_m, reverse=True)


def project_sample_vehicle_boxes(*args, **kwargs):
    return project_sample_boxes(*args, **kwargs)


def filter_line_of_sight_boxes(boxes, image_size, min_visible_fraction=0.5, min_visible_area=25):
    """Drop projected boxes that are almost entirely hidden by nearer boxes.

    This is a per-camera 2D line-of-sight approximation: nearer boxes reserve
    image pixels first, then farther boxes must have enough still-uncovered
    projected area to be kept.
    """
    image_width, image_height = image_size
    occupied = np.zeros((image_height, image_width), dtype=np.bool_)
    visible_boxes = []

    for box in sorted(boxes, key=lambda item: item.depth_m):
        x1, y1, x2, y2 = clipped_box_extent(box.bbox_image_px, image_width, image_height)
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            continue

        center_x, center_y = projected_box_center(box)
        center_ix = int(round(center_x))
        center_iy = int(round(center_y))
        center_in_image = 0 <= center_ix < image_width and 0 <= center_iy < image_height
        if center_in_image and occupied[center_iy, center_ix]:
            continue

        visible_area = int((~occupied[y1:y2, x1:x2]).sum())
        visible_fraction = visible_area / float(area)
        if visible_area < min_visible_area or visible_fraction < min_visible_fraction:
            continue

        visible_boxes.append(replace(box, visible_fraction=float(visible_fraction)))
        occupied[y1:y2, x1:x2] = True

    return visible_boxes


def projected_box_center(box):
    if box.center_image_px is not None and np.all(np.isfinite(box.center_image_px)):
        return box.center_image_px

    x1, y1, x2, y2 = box.bbox_image_px
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def clipped_box_extent(bbox, image_width, image_height):
    x1, y1, x2, y2 = bbox
    left = int(np.clip(np.floor(x1), 0, image_width))
    top = int(np.clip(np.floor(y1), 0, image_height))
    right = int(np.clip(np.ceil(x2) + 1, 0, image_width))
    bottom = int(np.clip(np.ceil(y2) + 1, 0, image_height))
    return left, top, right, bottom
