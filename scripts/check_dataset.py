"""
Quick sanity-check script for the nuScenes mini dataset.
Prints the total number of scenes, then for the first 5 annotations in the
first sample: category name, 3D translation, velocity (vx, vy, vz), and
prev/next annotation links.

Usage:
    python check_dataset.py

Arguments:
    None — inspects the first sample in the dataset automatically.

Output per annotation:
    category     : nuScenes category name (e.g. 'vehicle.car')
    translation  : [x, y, z] position in global frame (metres)
    velocity_xyz : [vx, vy, vz] in m/s estimated from consecutive frames
    prev / next  : neighbouring annotation tokens for temporal chaining

Requirements: nuScenes devkit  (pip install nuscenes-devkit)
Dataset must be present at:
    /home/beast/Documents/CSCI 5527/Project/datasets  (version v1.0-mini)
"""

import os
from nuscenes.nuscenes import NuScenes

DATAROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets", "raw")

nusc = NuScenes(
    version="v1.0-mini",
    dataroot=DATAROOT,
    verbose=True
)

print("Scenes:", len(nusc.scene))


# pick one sample
sample = nusc.sample[0]

# annotation tokens for that sample
ann_tokens = sample['anns']

for tok in ann_tokens[:5]:
    ann = nusc.get('sample_annotation', tok)
    vel = nusc.box_velocity(tok)   # returns [vx, vy, vz]
    print('category:', ann['category_name'])
    print('translation:', ann['translation'])
    print('velocity_xyz:', vel)
    print('prev:', ann['prev'], 'next:', ann['next'])
    print('---')
