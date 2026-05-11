"""
End-to-end distance training pipeline.

This script builds or loads cached LOS 2D box records, trains the class-conditioned
distance regressor, and evaluates it on the validation scenes. Use --reprocess to
rebuild the cached records after changing data/projection settings.
"""

import argparse
import json
import os
import random
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.distance_dataset import (
    NuScenesBoxDistanceDataset,
    distance_records_to_jsonable,
    summarize_records,
)
from src.distance_model import (
    ClassConditionedDistanceRegressor,
    distance_metrics,
    log_distance_loss,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Process, train, and evaluate the distance model.")
    parser.add_argument("--config", default="configs/distance.yaml")
    parser.add_argument("--cache", default=None, help="Processed record cache path.")
    parser.add_argument("--reprocess", action="store_true", help="Rebuild processed records instead of using cache.")
    parser.add_argument("--process-only", action="store_true", help="Build or refresh the cache, then exit.")
    parser.add_argument("--skip-train", action="store_true", help="Skip training and evaluate an existing checkpoint.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip validation-set evaluation.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for eval when training is skipped.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs from config.")
    parser.add_argument("--limit-samples", type=int, default=None, help="Small smoke-test subset after caching.")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def default_cache_path(cfg):
    return cfg["output"].get("cache_path", "outputs/distance/cache/distance_records.json")


def build_dataset(cfg, split, records=None, cameras=None, class_names=None):
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    return NuScenesBoxDistanceDataset(
        dataroot=data_cfg["dataroot"],
        version=data_cfg["version"],
        split=split,
        cameras=cameras or data_cfg["cameras"],
        class_names=class_names or data_cfg["class_names"],
        val_scene_count=train_cfg["val_scene_count"],
        max_distance=data_cfg.get("max_distance"),
        min_visibility_token=data_cfg.get("min_visibility_token", 2),
        min_visible_fraction=data_cfg.get("min_visible_fraction", 0.5),
        min_visible_area=data_cfg.get("min_visible_area", 25),
        require_los=data_cfg.get("require_los", True),
        records=records,
    )


def load_or_process_datasets(cfg, cache_path, reprocess=False):
    if os.path.exists(cache_path) and not reprocess:
        print(f"Loading processed distance records from {cache_path}")
        with open(cache_path) as f:
            payload = json.load(f)
        expected_cache_config = {
            "data": cfg["data"],
            "val_scene_count": cfg["training"]["val_scene_count"],
        }
        if payload.get("config") != expected_cache_config:
            print("Cached records were built with different data settings; pass --reprocess to rebuild them.")
        train_dataset = build_dataset(
            cfg,
            "train",
            records=payload["splits"]["train"],
            cameras=payload.get("camera_names"),
            class_names=payload.get("class_names"),
        )
        val_dataset = build_dataset(
            cfg,
            "val",
            records=payload["splits"]["val"],
            cameras=payload.get("camera_names"),
            class_names=payload.get("class_names"),
        )
        return train_dataset, val_dataset

    print("Processing nuScenes projected boxes into distance records...")
    train_dataset = build_dataset(cfg, "train")
    val_dataset = build_dataset(cfg, "val")
    payload = {
        "version": 1,
        "config": {
            "data": cfg["data"],
            "val_scene_count": cfg["training"]["val_scene_count"],
        },
        "feature_names": train_dataset.feature_names,
        "class_names": train_dataset.class_names,
        "camera_names": train_dataset.cameras,
        "splits": {
            "train": distance_records_to_jsonable(train_dataset.records),
            "val": distance_records_to_jsonable(val_dataset.records),
        },
    }
    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved processed distance records to {cache_path}")
    return train_dataset, val_dataset


def apply_sample_limit(train_dataset, val_dataset, limit_samples):
    if limit_samples is None:
        return
    train_dataset.records = train_dataset.records[:limit_samples]
    val_dataset.records = val_dataset.records[: max(1, limit_samples // 4)]
    print(
        f"Using sample limit: train={len(train_dataset)} val={len(val_dataset)} "
        f"(cache remains full-size)"
    )


def make_loader(dataset, cfg, shuffle):
    return DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=shuffle,
        num_workers=cfg["training"].get("num_workers", 0),
    )


def evaluate_loader(model, loader, device, beta):
    model.eval()
    pred_distances = []
    target_distances = []
    losses = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            pred_log = model(batch["features"], batch["class_idx"], batch["camera_idx"])
            loss = log_distance_loss(pred_log, batch["log_distance"], beta=beta)
            losses.append(float(loss.item()))
            pred_distances.append(pred_log.exp().cpu())
            target_distances.append(batch["distance"].cpu())

    pred_distances = torch.cat(pred_distances)
    target_distances = torch.cat(target_distances)
    metrics = distance_metrics(pred_distances, target_distances)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def train(cfg, train_dataset, val_dataset):
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("Train and val datasets must both contain at least one sample.")

    os.makedirs(cfg["output"]["ckpt_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["plots_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)

    print("Train dataset:", summarize_records(train_dataset.records, train_dataset.class_names))
    print("Val dataset:", summarize_records(val_dataset.records, val_dataset.class_names))

    train_loader = make_loader(train_dataset, cfg, shuffle=True)
    val_loader = make_loader(val_dataset, cfg, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClassConditionedDistanceRegressor(
        feature_dim=len(train_dataset.feature_names),
        num_classes=len(train_dataset.class_names),
        num_cameras=len(train_dataset.cameras),
        **cfg["model"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"].get("weight_decay", 0.0),
    )

    history = []
    best_mae = float("inf")
    best_path = os.path.join(cfg["output"]["ckpt_dir"], "best_distance_model.pt")
    beta = cfg["training"].get("smooth_l1_beta", 0.1)

    print(f"Training on {device} for {cfg['training']['epochs']} epochs")
    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred_log = model(batch["features"], batch["class_idx"], batch["camera_idx"])
            loss = log_distance_loss(pred_log, batch["log_distance"], beta=beta)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_metrics = evaluate_loader(model, val_loader, device, beta)
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **val_metrics})
        print(
            f"Epoch {epoch + 1:03d} | train_loss={train_loss:.4f} "
            f"| val_loss={val_metrics['loss']:.4f} | val_mae={val_metrics['mae_m']:.3f}m "
            f"| val_rmse={val_metrics['rmse_m']:.3f}m"
        )

        if val_metrics["mae_m"] < best_mae:
            best_mae = val_metrics["mae_m"]
            torch.save(
                {
                    "config": cfg,
                    "model_state": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                    "feature_names": train_dataset.feature_names,
                    "class_names": train_dataset.class_names,
                    "camera_names": train_dataset.cameras,
                },
                best_path,
            )
            print(f"  -> Saved best checkpoint to {best_path}")

    history_path = os.path.join(cfg["output"]["results_dir"], "distance_train_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    plot_path = os.path.join(cfg["output"]["plots_dir"], "distance_training.png")
    plot_history(history, plot_path)
    print(f"Saved history to {history_path}")
    print(f"Saved plot to {plot_path}")
    return best_path


def evaluate_checkpoint(cfg, val_dataset, checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    loader = make_loader(val_dataset, cfg, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClassConditionedDistanceRegressor(
        feature_dim=len(ckpt["feature_names"]),
        num_classes=len(ckpt["class_names"]),
        num_cameras=len(ckpt["camera_names"]),
        **ckpt["config"]["model"],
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
                record = val_dataset.records[record_idx]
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
    summary["checkpoint"] = checkpoint_path
    summary["num_samples"] = len(predictions)
    summary["per_class"] = per_class_metrics(predictions)

    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)
    results_path = os.path.join(cfg["output"]["results_dir"], "distance_eval.json")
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


def plot_history(history, path):
    epochs = [item["epoch"] for item in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [item["train_loss"] for item in history], label="train")
    axes[0].plot(epochs, [item["loss"] for item in history], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Smooth L1 on log distance")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [item["mae_m"] for item in history], label="MAE")
    axes[1].plot(epochs, [item["rmse_m"] for item in history], label="RMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metres")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    seed_everything(cfg["training"].get("seed", 7))
    cache_path = args.cache or default_cache_path(cfg)
    train_dataset, val_dataset = load_or_process_datasets(cfg, cache_path, reprocess=args.reprocess)
    apply_sample_limit(train_dataset, val_dataset, args.limit_samples)

    if args.process_only:
        print("Process-only complete.")
        return

    checkpoint_path = args.checkpoint
    if not args.skip_train:
        checkpoint_path = train(cfg, train_dataset, val_dataset)
    elif checkpoint_path is None:
        checkpoint_path = os.path.join(cfg["output"]["ckpt_dir"], "best_distance_model.pt")

    if not args.skip_eval:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        evaluate_checkpoint(cfg, val_dataset, checkpoint_path)


if __name__ == "__main__":
    main()
