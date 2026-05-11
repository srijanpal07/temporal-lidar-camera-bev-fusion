import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from nuscenes.nuscenes import NuScenes

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.nuscenes_projection import CAMERA_NAMES
from src.nuscenes_video import DEFAULT_VIDEO_CAMERAS, ProjectionVideoConfig, render_projection_video


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a nuScenes camera video with projected vehicle boxes."
    )
    parser.add_argument("--dataroot", default="datasets/raw")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--scene", default=None, help="Scene name, e.g. scene-1094.")
    parser.add_argument(
        "--scene-index",
        type=int,
        default=0,
        help="Scene index used when --scene is omitted.",
    )
    parser.add_argument(
        "--camera",
        choices=CAMERA_NAMES,
        default=None,
        help="Render one camera. By default, renders all six cameras in a grid.",
    )
    parser.add_argument(
        "--instance",
        default=None,
        help="Optional full instance token or suffix to isolate one vehicle.",
    )
    parser.add_argument("--max-distance", type=float, default=80.0)
    parser.add_argument(
        "--min-visibility-token",
        type=int,
        default=2,
        choices=[1, 2, 3, 4],
        help="Minimum nuScenes visibility token to keep. Default 2 drops v0-40 objects.",
    )
    parser.add_argument(
        "--min-visible-fraction",
        type=float,
        default=0.5,
        help="Minimum unoccluded 2D box area required after nearer boxes reserve pixels.",
    )
    parser.add_argument(
        "--min-visible-area",
        type=int,
        default=25,
        help="Minimum unoccluded pixel area required after LOS filtering.",
    )
    parser.add_argument(
        "--disable-los-filter",
        action="store_true",
        help="Show all projected boxes even when they are covered by nearer boxes.",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=15.0,
        help="Approximate video duration. Ignored when --max-frames is set.",
    )
    parser.add_argument(
        "--source-fps",
        type=float,
        default=2.0,
        help="nuScenes keyframe rate used to choose source frames.",
    )
    parser.add_argument(
        "--output-fps",
        "--fps",
        dest="output_fps",
        type=float,
        default=30.0,
        help="MP4 playback frame rate. Frames are repeated from the nuScenes keyframes.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--save-frames-dir",
        default=None,
        help="Optional directory for per-frame PNGs in addition to the MP4.",
    )
    parser.add_argument("--hide-labels", action="store_true")
    parser.add_argument(
        "--show-vectors",
        action="store_true",
        help="Include ego-frame x/y vector components in the labels.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Output width for single-camera videos.",
    )
    parser.add_argument(
        "--tile-width",
        type=int,
        default=480,
        help="Per-camera tile width for all-camera grid videos.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cameras = (args.camera,) if args.camera else DEFAULT_VIDEO_CAMERAS
    config = ProjectionVideoConfig(
        scene_name=args.scene,
        scene_index=args.scene_index,
        cameras=cameras,
        output_path=args.output,
        instance_suffix=args.instance,
        max_distance=args.max_distance,
        require_los=not args.disable_los_filter,
        min_visibility_token=args.min_visibility_token,
        min_visible_fraction=args.min_visible_fraction,
        min_visible_area=args.min_visible_area,
        max_frames=args.max_frames,
        duration_sec=args.duration_sec,
        source_fps=args.source_fps,
        output_fps=args.output_fps,
        tile_width=args.tile_width,
        single_width=args.width,
        box_style="bbox",
        draw_labels=not args.hide_labels,
        show_vectors=args.show_vectors,
        save_frames_dir=args.save_frames_dir,
    )

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    output_path, source_frame_count, video_frame_count = render_projection_video(nusc, config)
    duration = video_frame_count / args.output_fps
    print(
        f"Saved {source_frame_count} nuScenes frames as "
        f"{video_frame_count} video frames ({duration:.1f}s) to {output_path}"
    )


if __name__ == "__main__":
    main()
