import argparse
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.distance_dataset import NuScenesBoxDistanceDataset
from src.distance_model import ClassConditionedDistanceRegressor, distance_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/distance/checkpoints/best_distance_model.pt")
    parser.add_argument("--limit-samples", type=int, default=None)
    return parser.parse_args()


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def build_dataset(cfg):
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    return NuScenesBoxDistanceDataset(
        dataroot=data_cfg["dataroot"],
        version=data_cfg["version"],
        split="val",
        cameras=data_cfg["cameras"],
        class_names=data_cfg["class_names"],
        val_scene_count=train_cfg["val_scene_count"],
        max_distance=data_cfg.get("max_distance"),
        min_visibility_token=data_cfg.get("min_visibility_token", 2),
        min_visible_fraction=data_cfg.get("min_visible_fraction", 0.5),
        min_visible_area=data_cfg.get("min_visible_area", 25),
        require_los=data_cfg.get("require_los", True),
    )


def main():
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    dataset = build_dataset(cfg)
    if args.limit_samples is not None:
        dataset.records = dataset.records[: args.limit_samples]
    loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClassConditionedDistanceRegressor(
        feature_dim=len(ckpt["feature_names"]),
        num_classes=len(ckpt["class_names"]),
        num_cameras=len(ckpt["camera_names"]),
        **cfg["model"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    predictions = []
    pred_all = []
    target_all = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            pred_distance = model.predict_distance(batch["features"], batch["class_idx"], batch["camera_idx"]).cpu()
            target_distance = batch["distance"].cpu()
            record_indices = batch["record_idx"].cpu().tolist()
            pred_all.append(pred_distance)
            target_all.append(target_distance)

            for pred, target, record_idx in zip(pred_distance.tolist(), target_distance.tolist(), record_indices):
                record = dataset.records[record_idx]
                predictions.append(
                    {
                        "scene": record["scene"],
                        "sample_token": record["sample_token"],
                        "camera": record["camera"],
                        "class_name": record["class_name"],
                        "bbox": record["bbox"],
                        "gt_distance_m": float(target),
                        "pred_distance_m": float(pred),
                        "abs_error_m": float(abs(pred - target)),
                        "visible_fraction": float(record["visible_fraction"]),
                        "visibility_token": record["visibility_token"],
                    }
                )

    pred_all = torch.cat(pred_all)
    target_all = torch.cat(target_all)
    summary = distance_metrics(pred_all, target_all)
    summary["checkpoint"] = args.checkpoint
    summary["num_samples"] = len(predictions)
    summary["per_class"] = per_class_metrics(predictions)

    results_dir = cfg["output"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "distance_eval.json")
    with open(results_path, "w") as f:
        json.dump({"summary": summary, "predictions": predictions}, f, indent=2)

    print(f"MAE:     {summary['mae_m']:.3f} m")
    print(f"RMSE:    {summary['rmse_m']:.3f} m")
    print(f"AbsRel:  {summary['abs_rel']:.4f}")
    print(f"Samples: {summary['num_samples']}")
    print(f"Saved evaluation to {results_path}")


def per_class_metrics(predictions):
    grouped = {}
    for item in predictions:
        grouped.setdefault(item["class_name"], []).append(item)

    result = {}
    for class_name, items in grouped.items():
        errors = np.asarray([item["abs_error_m"] for item in items], dtype=np.float32)
        gt = np.asarray([item["gt_distance_m"] for item in items], dtype=np.float32)
        result[class_name] = {
            "count": len(items),
            "mae_m": float(errors.mean()),
            "rmse_m": float(np.sqrt(np.square(errors).mean())),
            "abs_rel": float((errors / np.clip(gt, 1e-3, None)).mean()),
        }
    return result


if __name__ == "__main__":
    main()
