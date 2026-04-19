# CSCI 5527 Final Project — Estimating Vehicle Velocity from Temporal Multi-Camera BEV Representations

Investigates object-level vehicle velocity estimation using temporal Bird's-Eye View (BEV) representations derived from multi-camera images in the nuScenes dataset. Consecutive frames are converted into BEV feature maps, and a lightweight temporal neural network is trained to regress vehicle velocity using nuScenes ground-truth annotations.

---

## Folder Structure

```
csci5527_final_project/
├── datasets/
│   ├── raw/                        # nuScenes mini dataset (downloaded by setup.sh)
│   │   ├── maps/
│   │   ├── samples/                # Keyframe sensor data (cameras, LiDAR, radar)
│   │   ├── sweeps/                 # Non-keyframe sensor data
│   │   └── v1.0-mini/             # JSON metadata (scenes, annotations, etc.)
│   └── filtered/
│       └── nuscenes_filtered/  # not decided on the file structure 
├── outputs/                        # Script outputs go here
├── scripts/
│   ├── check_dataset.py           # Sanity-check the dataset
│   ├── filter_dataset.py          # Filter moving front-visible vehicles
│   └── visualize.py               # Rerun 3D visualizer
├── requirements.txt
├── setup.sh                        # One-shot setup: installs deps + downloads dataset
└── README.md
```

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/Jackbaude/csci5527_final_project.git
cd csci5527_final_project
```

### 2. Create and activate a conda environment

```bash
conda create -n csci5527 python=3.10 -y
conda activate csci5527
```

### 3. Run the setup script

```bash
bash setup.sh
```

This will:
- Install all Python dependencies from `requirements.txt`
- Prompt for your nuScenes account credentials and attempt to download the dataset automatically
- Extract the nuScenes mini dataset into `datasets/raw/`

> **Note:** Python dependencies are always installed first. If the automated download fails for any reason, the script will print clear instructions and exit cleanly — your environment will still be fully set up.

---

### Manual dataset download (if automated download fails)

1. Go to [nuscenes.org/nuscenes](https://www.nuscenes.org/nuscenes)
2. Create a **free account** and log in
3. Click **Downloads** in the top navigation bar
4. Scroll to **Full dataset (v1.0)** and expand the **Mini** section
5. Click **Metadata and sensor file blobs [US]** — ~3.88 GB
6. Extract the downloaded archive into `datasets/raw/` so the structure looks like:

```
datasets/raw/
├── maps/
├── samples/
├── sweeps/
└── v1.0-mini/
```

---

## nuScenes Mini Dataset Overview

The mini split contains **10 scenes**, each recorded at **2 Hz for ~20 seconds**, giving roughly **40 keyframes per scene**.

### What each scene contains per keyframe

| Sensor | Count | Location in `datasets/raw/` |
|---|---|---|
| Cameras | 6 | `samples/CAM_FRONT/`, `CAM_FRONT_LEFT/`, `CAM_FRONT_RIGHT/`, `CAM_BACK/`, `CAM_BACK_LEFT/`, `CAM_BACK_RIGHT/` |
| LiDAR | 1 (roof-mounted, 360°) | `samples/LIDAR_TOP/` |
| Radar | 5 (front + corners) | `samples/RADAR_FRONT/`, `RADAR_FRONT_LEFT/`, `RADAR_FRONT_RIGHT/`, `RADAR_BACK_LEFT/`, `RADAR_BACK_RIGHT/` |

- **`samples/`** — keyframe data (one entry per 0.5 s tick, synced across all sensors)
- **`sweeps/`** — full-rate non-keyframe data (cameras at ~12 Hz, LiDAR at 20 Hz) with no annotations
- **`maps/`** — 4 HD map PNGs covering the recording locations (Boston Seaport, Singapore)
- **`v1.0-mini/`** — all JSON metadata:
  - `scene.json` — the 10 scenes with description and frame links
  - `sample.json` — every keyframe with pointers to sensor data and annotations
  - `sample_annotation.json` — 3D bounding boxes, category, visibility, velocity links
  - `instance.json` — persistent object IDs across frames
  - `calibrated_sensor.json` — intrinsics / extrinsics for each sensor
  - `ego_pose.json` — ego vehicle pose (translation + rotation) at each timestamp

### Key numbers

| Property | Value |
|---|---|
| Scenes | 10 |
| Keyframes per scene | ~40 |
| Total keyframes | ~400 |
| Cameras per frame | 6 (full 360° coverage) |

---

## Scripts

### `check_dataset.py` — Sanity check

Verifies the dataset loaded correctly. Prints the total number of scenes and shows category, 3D position, velocity, and annotation links for the first 5 annotations in the first sample.

```bash
python scripts/check_dataset.py
```

Expected output:
```
Scenes: 10
category: vehicle.car
translation: [x, y, z]
velocity_xyz: [vx, vy, vz]
...
```

---

### `filter_dataset.py` — Filter moving vehicles

Scans all scenes for `vehicle.car` instances that are:
1. Visible in a front camera (`CAM_FRONT`, `CAM_FRONT_LEFT`, or `CAM_FRONT_RIGHT`) in **every** frame of a scene
2. Moving at an average speed > 0.5 m/s (excludes parked vehicles)

Prints a table of qualifying instances with their speed and frame count.

```bash
python scripts/filter_dataset.py
```

Expected output:
```
Scene                Instance Token                      Avg Speed   Frames
--------------------------------------------------------------------------------
scene-0061           a3f2c1...                               3.45        39
...
Total qualifying instances: N
```

---

### `visualize.py` — 3D Rerun visualizer

Visualizes a scene in [Rerun](https://rerun.io) with LiDAR point clouds, all 6 camera feeds, 3D bounding boxes, and velocity arrows. Opens the Rerun viewer automatically.

| `--mode` | Description |
|---|---|
| `all` | Annotate every vehicle in the scene (360°) |
| `front` | Annotate only front-camera-visible vehicles |
| `closest_front` | Annotate only the nearest moving vehicle in front of ego |

```bash
# Visualize all vehicles in the default scene
python scripts/visualize.py --mode all

# Visualize only front-visible vehicles in a specific scene
python scripts/visualize.py --mode front --scene scene-0061

# Track the closest moving vehicle ahead of the ego
python scripts/visualize.py --mode closest_front --scene scene-0103
```

> Requires the Rerun viewer — it launches automatically when the script runs.
