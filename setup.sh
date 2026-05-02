#!/bin/bash

set -u

DATASET_DIR="datasets/raw"
VENV_DIR=".venv"

if [ -n "${VIRTUAL_ENV:-}" ]; then
    PYTHON_BIN="python"
    PIP_BIN="python -m pip"
    echo "=== Using active virtual environment: $VIRTUAL_ENV ==="
else
    if [ ! -d "$VENV_DIR" ]; then
        echo "=== Creating project virtual environment at $VENV_DIR ==="
        python3 -m venv "$VENV_DIR" || {
            echo "Failed to create virtual environment."
            exit 1
        }
    fi
    PYTHON_BIN="$VENV_DIR/bin/python"
    PIP_BIN="$VENV_DIR/bin/python -m pip"
    echo "=== Using project virtual environment: $VENV_DIR ==="
    echo "Activate it later with: source $VENV_DIR/bin/activate"
fi

echo "=== Installing Python dependencies ==="
if ! $PIP_BIN install --upgrade pip setuptools wheel; then
    echo ""
    echo "Bootstrapping pip/setuptools/wheel failed."
    exit 1
fi

if ! $PIP_BIN install -r requirements.txt; then
    echo ""
    echo "Dependency installation failed."
    exit 1
fi
echo ""

echo "=== Downloading nuScenes Mini Dataset ==="
echo "You need a free account at https://www.nuscenes.org to download the dataset."
echo ""
read -p "Enter your nuScenes email: " NUSCENES_EMAIL
read -s -p "Enter your nuScenes password: " NUSCENES_PASSWORD
echo ""

mkdir -p "$DATASET_DIR"

DOWNLOAD_FAILED=0

echo "Logging in..."
TOKEN=$(curl -s -X POST "https://o9k5xn5546.execute-api.us-east-1.amazonaws.com/v1/users/password/login" \
    -H "Content-Type: application/json" \
    -d "{\"email\": \"$NUSCENES_EMAIL\", \"password\": \"$NUSCENES_PASSWORD\"}" \
    | "$PYTHON_BIN" -c "import sys,json; d=json.load(sys.stdin); print(d.get('token',''))" 2>/dev/null)

if [ -z "$TOKEN" ]; then
    echo "Login failed — could not retrieve auth token."
    DOWNLOAD_FAILED=1
fi

if [ "$DOWNLOAD_FAILED" -eq 0 ]; then
    echo "Getting download URL..."
    DOWNLOAD_URL=$(curl -s -X GET \
        "https://o9k5xn5546.execute-api.us-east-1.amazonaws.com/v1/archives/nuscenes_mini" \
        -H "Authorization: Bearer $TOKEN" \
        | "$PYTHON_BIN" -c "import sys,json; d=json.load(sys.stdin); print(d.get('url',''))" 2>/dev/null)

    if [ -z "$DOWNLOAD_URL" ]; then
        echo "Failed to get download URL."
        DOWNLOAD_FAILED=1
    fi
fi

if [ "$DOWNLOAD_FAILED" -eq 0 ]; then
    echo "Downloading dataset (~3.88 GB)..."
    curl -L "$DOWNLOAD_URL" -o "$DATASET_DIR/nuscenes_mini.tar.gz"
    if [ $? -ne 0 ]; then
        echo "Download failed."
        DOWNLOAD_FAILED=1
        rm -f "$DATASET_DIR/nuscenes_mini.tar.gz"
    fi
fi

if [ "$DOWNLOAD_FAILED" -eq 0 ]; then
    echo "Extracting..."
    tar -xzf "$DATASET_DIR/nuscenes_mini.tar.gz" -C "$DATASET_DIR"
    rm "$DATASET_DIR/nuscenes_mini.tar.gz"
    echo ""
    echo "=== Setup complete! Dataset extracted to: $DATASET_DIR ==="
else
    echo ""
    echo "=== Automated dataset download failed. ==="
    echo "Please download the dataset manually by following these steps:"
    echo ""
    echo "  1. Go to https://www.nuscenes.org/nuscenes"
    echo "  2. Create a free account and log in"
    echo "  3. Click 'Downloads' in the top navigation"
    echo "  4. Under 'Full dataset (v1.0)' expand the 'Mini' section"
    echo "  5. Click 'Metadata and sensor file blobs '[US]' (~3.88 GB)"
    echo "  6. Extract the downloaded archive into: $DATASET_DIR/"
    echo "     so that the structure looks like:"
    echo "       $DATASET_DIR/v1.0-mini/"
    echo "       $DATASET_DIR/samples/"
    echo "       $DATASET_DIR/sweeps/"
    echo "       $DATASET_DIR/maps/"
    echo ""
    echo "Python dependencies were installed successfully. Once the dataset"
    echo "is in place you can run the scripts straight away."
fi
