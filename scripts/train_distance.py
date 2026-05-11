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

from src.distance_dataset import NuScenesBoxDistanceDataset, summarize_records
from src.distance_model import (
    ClassConditionedDistanceRegressor,
    distance_metrics,
    log_distance_loss,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/distance.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit-samples", type=int, default=None)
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


def build_dataset(cfg, split):
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    return NuScenesBoxDistanceDataset(
        dataroot=data_cfg["dataroot"],
        version=data_cfg["version"],
        split=split,
        cameras=data_cfg["cameras"],
        class_names=data_cfg["class_names"],
        val_scene_count=train_cfg["val_scene_count"],
        max_distance=data_cfg.get("max_distance"),
        min_visibility_token=data_cfg.get("min_visibility_token", 2),
        min_visible_fraction=data_cfg.get("min_visible_fraction", 0.5),
        min_visible_area=data_cfg.get("min_visible_area", 25),
        require_los=data_cfg.get("require_los", True),
    )


def evaluate(model, loader, device):
    model.eval()
    pred_distances = []
    target_distances = []
    losses = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            pred_log = model(batch["features"], batch["class_idx"], batch["camera_idx"])
            loss = log_distance_loss(pred_log, batch["log_distance"])
            losses.append(float(loss.item()))
            pred_distances.append(pred_log.exp().cpu())
            target_distances.append(batch["distance"].cpu())

    pred_distances = torch.cat(pred_distances)
    target_distances = torch.cat(target_distances)
    metrics = distance_metrics(pred_distances, target_distances)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    seed_everything(cfg["training"].get("seed", 7))
    os.makedirs(cfg["output"]["ckpt_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["plots_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)

    train_dataset = build_dataset(cfg, "train")
    val_dataset = build_dataset(cfg, "val")
    if args.limit_samples is not None:
        train_dataset.records = train_dataset.records[: args.limit_samples]
        val_dataset.records = val_dataset.records[: max(1, args.limit_samples // 4)]

    print("Train dataset:", summarize_records(train_dataset.records, train_dataset.class_names))
    print("Val dataset:", summarize_records(val_dataset.records, val_dataset.class_names))
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("Train and val datasets must both contain at least one sample.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"].get("num_workers", 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"].get("num_workers", 0),
    )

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

        val_metrics = evaluate(model, val_loader, device)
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


if __name__ == "__main__":
    main()
