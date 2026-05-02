import argparse
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detection_dataset import CameraVehicleDetectionDataset
from src.detection_model import CameraBoxDetector, bbox_center_error, bbox_iou, decode_detections


def match_detections(preds, gt_boxes, iou_thresh):
    matched_gt = set()
    matches = []
    false_positives = 0

    for pred_idx, pred in enumerate(sorted(preds, key=lambda item: item["score"], reverse=True)):
        best_idx = None
        best_iou = 0.0
        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = bbox_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx is not None and best_iou >= iou_thresh:
            gt = gt_boxes[best_idx]
            matched_gt.add(best_idx)
            matches.append(
                {
                    "pred_idx": pred_idx,
                    "gt_idx": best_idx,
                    "iou": best_iou,
                    "center_error_px": bbox_center_error(pred, gt),
                    "distance_error_m": abs(pred["distance"] - gt["distance"]),
                }
            )
        else:
            false_positives += 1

    false_negatives = len(gt_boxes) - len(matched_gt)
    return matches, false_positives, false_negatives


def draw_visualization(image_tensor, gt_records, preds, matches, out_path):
    channels_per_frame = 3
    num_frames = image_tensor.shape[1] // channels_per_frame
    center = num_frames // 2
    start = center * channels_per_frame
    image_np = (
        image_tensor[0, start : start + channels_per_frame].cpu().permute(1, 2, 0).numpy() * 255.0
    ).clip(0, 255).astype("uint8")
    image = Image.fromarray(image_np)
    draw = ImageDraw.Draw(image)

    matched_gt = {match["gt_idx"] for match in matches}
    matched_pred = {match["pred_idx"] for match in matches}

    for idx, gt in enumerate(gt_records):
        color = "lime" if idx in matched_gt else "yellow"
        draw.rectangle([gt["x1"], gt["y1"], gt["x2"], gt["y2"]], outline=color, width=2)
        draw.text((gt["x1"], max(0, gt["y1"] - 12)), f"GT {gt['distance']:.1f}m", fill=color)

    for idx, pred in enumerate(preds):
        color = "cyan" if idx in matched_pred else "red"
        draw.rectangle([pred["x1"], pred["y1"], pred["x2"], pred["y2"]], outline=color, width=2)
        draw.text(
            (pred["x1"], min(image.height - 12, pred["y2"] + 2)),
            f"P {pred['score']:.2f} {pred['distance']:.1f}m",
            fill=color,
        )

    image.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/detection/checkpoints/best_detector.pt")
    parser.add_argument("--conf-thresh", type=float, default=0.35)
    parser.add_argument("--iou-match-thresh", type=float, default=0.5)
    parser.add_argument("--save-vis", action="store_true")
    parser.add_argument("--vis-count", type=int, default=24)
    parser.add_argument("--limit-samples", type=int, default=None)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    output_cfg = cfg["output"]
    model_cfg = ckpt.get("model_config", cfg.get("model", {}))

    dataset = CameraVehicleDetectionDataset(
        dataroot=data_cfg["dataroot"],
        version=data_cfg["version"],
        split="val",
        cameras=data_cfg["cameras"],
        image_size=tuple(data_cfg["image_size"]),
        output_stride=train_cfg["output_stride"],
        clip_offsets=data_cfg["clip_offsets"],
        val_scene_count=train_cfg["val_scene_count"],
        max_boxes=train_cfg["max_boxes"],
        min_box_size=train_cfg["min_box_size"],
        max_distance=data_cfg.get("max_distance"),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_len = len(data_cfg["clip_offsets"])
    model = CameraBoxDetector(
        in_channels=model_cfg.get("in_channels", 3 * clip_len),
        num_frames=model_cfg.get("num_frames", clip_len),
        base_channels=model_cfg.get("base_channels", 32),
    ).to(device)
    try:
        model.load_state_dict(ckpt["model_state"])
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint does not match the current detector architecture. "
            "Retrain with scripts/train_detector.py before evaluating."
        ) from exc
    model.eval()

    os.makedirs(output_cfg["results_dir"], exist_ok=True)
    vis_dir = os.path.join(output_cfg["results_dir"], "visualizations")
    if args.save_vis:
        os.makedirs(vis_dir, exist_ok=True)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    ious = []
    center_errors = []
    distance_errors = []
    sample_results = []
    saved_vis = 0

    with torch.no_grad():
        for sample_idx, (image, _, gt_boxes, gt_mask, scene_names, sample_tokens, cameras) in enumerate(loader):
            if args.limit_samples is not None and sample_idx >= args.limit_samples:
                break

            image = image.to(device)
            pred = model(image)
            decoded = decode_detections(
                pred,
                image_size=tuple(data_cfg["image_size"]),
                output_stride=train_cfg["output_stride"],
                conf_thresh=args.conf_thresh,
                top_k=train_cfg["max_boxes"],
                iou_nms_thresh=train_cfg["nms_iou_thresh"],
            )

            gt_valid = gt_boxes[0][gt_mask[0]].tolist()
            gt_records = [
                {
                    "x1": item[0],
                    "y1": item[1],
                    "x2": item[2],
                    "y2": item[3],
                    "distance": item[4],
                }
                for item in gt_valid
            ]

            matches, fp, fn = match_detections(decoded, gt_records, iou_thresh=args.iou_match_thresh)
            total_tp += len(matches)
            total_fp += fp
            total_fn += fn
            ious.extend(match["iou"] for match in matches)
            center_errors.extend(match["center_error_px"] for match in matches)
            distance_errors.extend(match["distance_error_m"] for match in matches)

            sample_results.append(
                {
                    "scene": scene_names[0],
                    "sample_token": sample_tokens[0],
                    "camera": cameras[0],
                    "num_gt": len(gt_records),
                    "num_pred": len(decoded),
                    "num_matches": len(matches),
                    "predictions": decoded,
                }
            )

            if args.save_vis and saved_vis < args.vis_count:
                out_name = f"{saved_vis:03d}_{scene_names[0]}_{cameras[0]}_{sample_tokens[0][:8]}.png"
                draw_visualization(
                    image,
                    gt_records,
                    decoded,
                    matches,
                    os.path.join(vis_dir, out_name),
                )
                saved_vis += 1

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    mean_iou = sum(ious) / max(len(ious), 1)
    center_mae = sum(center_errors) / max(len(center_errors), 1)
    distance_mae = sum(distance_errors) / max(len(distance_errors), 1)

    summary = {
        "checkpoint": args.checkpoint,
        "confidence_threshold": args.conf_thresh,
        "iou_match_threshold": args.iou_match_thresh,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "matched_mean_iou": mean_iou,
        "center_mae_px": center_mae,
        "distance_mae_m": distance_mae,
        "samples": sample_results,
    }

    results_path = os.path.join(output_cfg["results_dir"], "detector_eval.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Precision:     {precision:.4f}")
    print(f"Recall:        {recall:.4f}")
    print(f"Matched IoU:   {mean_iou:.4f}")
    print(f"Center MAE:    {center_mae:.4f} px")
    print(f"Distance MAE:  {distance_mae:.4f} m")
    print(f"Saved evaluation to {results_path}")
    if args.save_vis:
        print(f"Saved {saved_vis} visualization images to {vis_dir}")


if __name__ == "__main__":
    main()
