import argparse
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

from src.detection_dataset import CameraVehicleDetectionDataset
from src.detection_model import CameraBoxDetector, detection_loss


def mean_metrics(metrics):
    if not metrics:
        raise RuntimeError("No batches completed; check dataset paths and batch limits.")
    keys = metrics[0].keys()
    return {key: sum(item[key] for item in metrics) / len(metrics) for key in keys}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    scaler=None,
    loss_weights=None,
    use_amp=False,
    grad_clip_norm=5.0,
    log_interval=0,
    max_batches=None,
):
    is_train = optimizer is not None
    model.train(is_train)
    metrics = []
    skipped_batches = 0

    for batch_idx, (image, target, *_) in enumerate(loader, start=1):
        if max_batches is not None and batch_idx > max_batches:
            break

        image = image.to(device)
        target = {key: value.to(device, non_blocking=True) for key, value in target.items()}

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model(image)
            loss, loss_items = detection_loss(pred, target, **(loss_weights or {}))

        if not torch.isfinite(loss):
            skipped_batches += 1
            print(f"  ! skipped non-finite loss at batch {batch_idx}", flush=True)
            continue

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

        metrics.append(loss_items)

        if log_interval and batch_idx % log_interval == 0:
            prefix = "train" if is_train else "val"
            print(
                f"  {prefix} batch {batch_idx:04d}/{len(loader):04d} "
                f"loss={loss_items['total']:.4f} "
                f"hm={loss_items['heatmap']:.4f} "
                f"size={loss_items['size']:.4f} "
                f"dist={loss_items['distance']:.4f}",
                flush=True,
            )

    result = mean_metrics(metrics)
    result["skipped_batches"] = skipped_batches
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/detect.yaml")
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    output_cfg = cfg["output"]
    model_cfg = cfg.get("model", {})

    set_seed(train_cfg.get("seed", 7))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    os.makedirs(output_cfg["ckpt_dir"], exist_ok=True)
    os.makedirs(output_cfg["plots_dir"], exist_ok=True)

    print(f"=== Config: {args.config} ===")
    for key, value in train_cfg.items():
        print(f"  {key} = {value}")

    dataset_kwargs = dict(
        dataroot=data_cfg["dataroot"],
        version=data_cfg["version"],
        cameras=data_cfg["cameras"],
        image_size=tuple(data_cfg["image_size"]),
        output_stride=train_cfg["output_stride"],
        clip_offsets=data_cfg["clip_offsets"],
        val_scene_count=train_cfg["val_scene_count"],
        max_boxes=train_cfg["max_boxes"],
        min_box_size=train_cfg["min_box_size"],
        max_distance=data_cfg.get("max_distance"),
    )
    train_dataset = CameraVehicleDetectionDataset(split="train", **dataset_kwargs)
    val_dataset = CameraVehicleDetectionDataset(split="val", **dataset_kwargs)

    num_workers = train_cfg.get("num_workers", 0)
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_len = len(data_cfg["clip_offsets"])
    model = CameraBoxDetector(
        in_channels=3 * clip_len,
        num_frames=clip_len,
        base_channels=model_cfg.get("base_channels", 32),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg["epochs"],
        eta_min=train_cfg["min_lr"],
    )
    use_amp = bool(train_cfg.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    print(f"Device: {device}")
    print(f"AMP: {use_amp}")
    print(f"Train images: {len(train_dataset)}  Val images: {len(val_dataset)}")
    print(f"Image size: {tuple(data_cfg['image_size'])}  Clip frames: {clip_len}")

    train_history = []
    val_history = []
    best_val = float("inf")

    for epoch in range(train_cfg["epochs"]):
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            scaler=scaler,
            loss_weights=train_cfg["loss_weights"],
            use_amp=use_amp,
            grad_clip_norm=train_cfg.get("grad_clip_norm", 5.0),
            log_interval=train_cfg.get("log_interval", 0),
            max_batches=args.limit_train_batches,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                optimizer=None,
                loss_weights=train_cfg["loss_weights"],
                use_amp=use_amp,
                log_interval=0,
                max_batches=args.limit_val_batches,
            )

        train_history.append(train_metrics)
        val_history.append(val_metrics)

        print(
            f"Epoch {epoch + 1:03d} | "
            f"train_total={train_metrics['total']:.4f} "
            f"val_total={val_metrics['total']:.4f} | "
            f"val_hm={val_metrics['heatmap']:.4f} "
            f"val_size={val_metrics['size']:.4f} "
            f"val_off={val_metrics['offset']:.4f} "
            f"val_dist={val_metrics['distance']:.4f} "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            ckpt_path = os.path.join(output_cfg["ckpt_dir"], "best_detector.pt")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_total": val_metrics["total"],
                    "config": cfg,
                    "model_config": {
                        "in_channels": 3 * clip_len,
                        "num_frames": clip_len,
                        "base_channels": model_cfg.get("base_channels", 32),
                    },
                },
                ckpt_path,
            )
            print(f"  -> Saved best detector to {ckpt_path}")

        scheduler.step()

    epochs = range(1, train_cfg["epochs"] + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [m["total"] for m in train_history], label="Train total")
    ax.plot(epochs, [m["total"] for m in val_history], label="Val total")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Camera Detector Training Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    plot_path = os.path.join(output_cfg["plots_dir"], "detector_loss.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Loss curve saved to {plot_path}")


if __name__ == "__main__":
    main()
