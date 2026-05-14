#!/bin/bash
# setup_bevformer.sh
#
# Creates the 'bevformer' conda environment needed to run BEVFormer evaluation,
# fine-tuning, and the associated helper scripts. Run from the repo root.
#
# Requirements:
#   - conda installed and on PATH
#   - CUDA 11.3 toolkit (check: nvcc --version)
#   - wget installed (check: which wget)
#
# Usage:
#   bash setup_bevformer.sh

ENV_NAME="bevformer"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BEVFORMER_CKPT_URL="https://github.com/zhiqi-li/storage/releases/download/v1.0/bevformer_small_epoch_24.pth"
BACKBONE_URL="https://github.com/zhiqi-li/storage/releases/download/v1.0/r101_dcn_fcos3d_pretrain.pth"

echo "=== Creating '$ENV_NAME' conda environment (Python 3.8) ==="
conda create -n "$ENV_NAME" python=3.8 -y
echo ""

echo "=== Installing PyTorch 1.10.1 + CUDA 11.3 ==="
conda run -n "$ENV_NAME" pip install \
    torch==1.10.1+cu113 \
    torchvision==0.11.2+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113
echo ""

echo "=== Installing numpy 1.19.5 (required by numba 0.48 and mmdet3d) ==="
conda run -n "$ENV_NAME" pip install "numpy==1.19.5"
echo ""

echo "=== Installing mmcv-full 1.4.0 (pre-built wheel for CUDA 11.3 / PyTorch 1.10) ==="
conda run -n "$ENV_NAME" pip install "mmcv-full==1.4.0" \
    -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
echo ""

echo "=== Installing mmdet 2.19.1 and mmsegmentation 0.20.2 ==="
conda run -n "$ENV_NAME" pip install "mmdet==2.19.1" "mmsegmentation==0.20.2"
echo ""

echo "=== Installing numba 0.48.0 and llvmlite 0.31.0 ==="
conda run -n "$ENV_NAME" pip install "numba==0.48.0" "llvmlite==0.31.0"
echo ""

echo "=== Installing mmdet3d 0.17.1 from local source ==="
conda run -n "$ENV_NAME" pip install -e "$REPO_ROOT/bevformer/mmdetection3d"
echo ""

echo "=== Installing remaining dependencies ==="
conda run -n "$ENV_NAME" pip install \
    "nuscenes-devkit==1.1.10" \
    "pyquaternion==0.9.9" \
    "networkx==2.2" \
    "pandas==1.4.4" \
    "scikit-image==0.19.3" \
    "trimesh==2.35.39" \
    "lyft-dataset-sdk==0.0.8" \
    "plyfile==1.0.3" \
    "pycocotools==2.0.7" \
    "fvcore==0.1.5.post20221221" \
    "iopath==0.1.10" \
    "addict==2.4.0" \
    "yapf==0.43.0" \
    "termcolor==2.4.0" \
    "scipy==1.10.1" \
    "tqdm==4.67.3" \
    "pillow==10.4.0" \
    "typing_extensions==4.13.2"
echo ""

echo "=== Downloading BEVFormer-Small checkpoint and R101-DCN backbone ==="
CKPT_DIR="$REPO_ROOT/bevformer/ckpts"
mkdir -p "$CKPT_DIR"

if [ ! -f "$CKPT_DIR/bevformer_small_epoch_24.pth" ]; then
    echo "Downloading BEVFormer-Small (~230 MB)..."
    wget -q --show-progress -O "$CKPT_DIR/bevformer_small_epoch_24.pth" "$BEVFORMER_CKPT_URL"
    if [ $? -ne 0 ]; then
        echo "Download failed. Get it manually:"
        echo "  $BEVFORMER_CKPT_URL"
        echo "  → place at: bevformer/ckpts/bevformer_small_epoch_24.pth"
    fi
else
    echo "bevformer_small_epoch_24.pth already present — skipping."
fi

if [ ! -f "$CKPT_DIR/r101_dcn_fcos3d_pretrain.pth" ]; then
    echo "Downloading R101-DCN backbone (~250 MB)..."
    wget -q --show-progress -O "$CKPT_DIR/r101_dcn_fcos3d_pretrain.pth" "$BACKBONE_URL"
    if [ $? -ne 0 ]; then
        echo "Download failed. Get it manually:"
        echo "  $BACKBONE_URL"
        echo "  → place at: bevformer/ckpts/r101_dcn_fcos3d_pretrain.pth"
    fi
else
    echo "r101_dcn_fcos3d_pretrain.pth already present — skipping."
fi
echo ""

echo "=== Setting up nuScenes data symlink for BEVFormer ==="
echo "BEVFormer expects nuScenes data at: bevformer/data/nuscenes/"
echo ""
read -p "Enter the path to your nuScenes full dataset root (e.g. /mnt/datasets/nuscenes): " NUSCENES_PATH

if [ -n "$NUSCENES_PATH" ] && [ -d "$NUSCENES_PATH" ]; then
    mkdir -p "$REPO_ROOT/bevformer/data"
    ln -sfn "$NUSCENES_PATH" "$REPO_ROOT/bevformer/data/nuscenes"
    echo "Symlink created: bevformer/data/nuscenes → $NUSCENES_PATH"
else
    echo "Path not found or empty — skipping symlink."
    echo "Create it manually: ln -s /your/nuscenes/path bevformer/data/nuscenes"
fi
echo ""

echo "================================================================"
echo "=== Setup complete! ==="
echo "================================================================"
echo ""
echo "Next: reproduce the BEVFormer evaluation in this order:"
echo ""
echo "  1. Build val infos (no CAN bus required):"
echo "       conda run -n bevformer python3 scripts/create_bevformer_val_infos.py"
echo ""
echo "  2. Run BEVFormer-Small inference on the val set (~18 min, 1 GPU):"
echo "       cd bevformer"
echo "       conda run -n bevformer bash tools/dist_test.sh \\"
echo "           projects/configs/bevformer/bevformer_small.py \\"
echo "           ckpts/bevformer_small_epoch_24.pth \\"
echo "           1 \\"
echo "           --out ../bevformer/work_dirs/bevformer_val_results.pkl \\"
echo "           --eval bbox"
echo "       cd .."
echo ""
echo "  3. Match BEVFormer boxes to filtered instances (run once per threshold):"
echo "       conda run -n bevformer python3 scripts/match_bevformer_instances.py \\"
echo "           --filtered-csv datasets/filtered_full.csv \\"
echo "           --bevformer-results bevformer/work_dirs/bevformer_val_results.pkl \\"
echo "           --infos bevformer/data/nuscenes/nuscenes_infos_temporal_val.pkl \\"
echo "           --dataroot $NUSCENES_PATH \\"
echo "           --max-center-distance 5.0 \\"
echo "           --output outputs/results/bevformer_instance_boxes_5m.json"
echo ""
echo "  4-7. See scripts/README.md for infer_with_bevformer_boxes.py,"
echo "       compare_bevformer_thresholds.py, and finetune_bevformer.py."
echo ""
