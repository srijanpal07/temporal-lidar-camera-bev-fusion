"""
Run a trained distance model on one nuScenes scene and render prediction output.

This is intentionally separate from distance_pipeline.py so validation-set
training/evaluation and scene-specific qualitative testing stay independent.
"""

import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from nuscenes.nuscenes import NuScenes

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.distance_video import DistancePredictionVideoConfig, render_distance_prediction_video
from src.nuscenes_projection import CAMERA_NAMES
from src.nuscenes_video import DEFAULT_VIDEO_CAMERAS


def parse_args():
    parser = argparse.ArgumentParser(description="Test distance predictions on one nuScenes scene.")
    parser.add_argument("--checkpoint", default="outputs/distance/checkpoints/best_distance_model.pt")
    parser.add_argument("--dataroot", default="datasets/raw")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--scene", default="scene-1094")
    parser.add_argument("--scene-index", type=int, default=0)
    parser.add_argument(
        "--camera",
        choices=CAMERA_NAMES,
        default=None,
        help="Render one camera. By default, renders all six cameras in a grid.",
    )
    parser.add_argument("--duration-sec", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--source-fps", type=float, default=2.0)
    parser.add_argument("--output-fps", "--fps", dest="output_fps", type=float, default=30.0)
    parser.add_argument("--output", default=None)
    parser.add_argument("--tile-width", type=int, default=480)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--hide-ground-truth", action="store_true")
    parser.add_argument("--hide-error", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cameras = (args.camera,) if args.camera else DEFAULT_VIDEO_CAMERAS
    config = DistancePredictionVideoConfig(
        checkpoint_path=args.checkpoint,
        scene_name=args.scene,
        scene_index=args.scene_index,
        cameras=cameras,
        output_path=args.output,
        max_frames=args.max_frames,
        duration_sec=args.duration_sec,
        source_fps=args.source_fps,
        output_fps=args.output_fps,
        tile_width=args.tile_width,
        single_width=args.width,
        show_ground_truth=not args.hide_ground_truth,
        show_error=not args.hide_error,
    )

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    output_path, source_frames, video_frames, predictions = render_distance_prediction_video(nusc, config)
    duration = video_frames / args.output_fps
    print(
        f"Saved {source_frames} nuScenes frames as {video_frames} video frames "
        f"({duration:.1f}s), with {predictions} model predictions, to {output_path}"
    )


if __name__ == "__main__":
    main()
