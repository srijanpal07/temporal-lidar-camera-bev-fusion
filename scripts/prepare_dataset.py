"""
Merges the extracted nuScenes trainval directory structure into the flat
layout expected by the nuScenes devkit.

Each blob and the metadata archive extract into their own top-level folder.
This script flattens them so the devkit can find everything under one root:

    raw_full/
      v1.0-trainval/    <- JSON metadata (from v1.0-trainval_meta/)
      maps/             <- map files     (from v1.0-trainval_meta/)
      samples/          <- sensor data   (merged from all v1.0-trainvalXX_blobs/)
      sweeps/           <- sweep data    (merged from all v1.0-trainvalXX_blobs/)

Usage:
    python scripts/prepare_dataset.py                     # uses datasets/raw_full
    python scripts/prepare_dataset.py /path/to/raw_full   # explicit path

The script is idempotent — safe to re-run as you download more blob parts.
Already-merged files are left in place.
"""

import shutil
import sys
from pathlib import Path


def merge_dir(src: Path, dst: Path) -> int:
    """Move all files from src into dst. Returns count of files moved."""
    dst.mkdir(parents=True, exist_ok=True)
    moved = 0
    for f in src.iterdir():
        target = dst / f.name
        if not target.exists():
            f.rename(target)
            moved += 1
    return moved


def remove_if_empty(path: Path):
    leftovers = [p for p in path.iterdir() if p.name != "LICENSE" and not p.name.startswith(".")]
    if not leftovers:
        shutil.rmtree(path)
        print(f"  Removed empty dir: {path.name}/")


def main():
    if len(sys.argv) > 1:
        raw_full = Path(sys.argv[1])
    else:
        raw_full = Path(__file__).parent.parent / "datasets" / "raw_full"

    if not raw_full.exists():
        print(f"ERROR: directory not found: {raw_full}")
        sys.exit(1)

    print(f"Target directory: {raw_full}\n")

    # ── 1. Metadata ────────────────────────────────────────────────────────
    meta_dir = raw_full / "v1.0-trainval_meta"
    if meta_dir.exists():
        print("Processing metadata...")
        for item in ("v1.0-trainval", "maps"):
            src = meta_dir / item
            dst = raw_full / item
            if dst.exists():
                print(f"  Already present: {item}/")
            elif src.exists():
                src.rename(dst)
                print(f"  Moved: {item}/")
        remove_if_empty(meta_dir)
    else:
        if (raw_full / "v1.0-trainval").exists():
            print("Metadata already merged.")
        else:
            print("WARNING: no v1.0-trainval_meta/ found — download the metadata archive first.")

    # ── 2. Blobs ───────────────────────────────────────────────────────────
    blob_dirs = sorted(raw_full.glob("v1.0-trainval*_blobs"))
    if not blob_dirs:
        print("\nNo blob directories found — nothing to merge.")
    else:
        for blob_dir in blob_dirs:
            print(f"\nProcessing {blob_dir.name}/")
            for split in ("samples", "sweeps"):
                src_split = blob_dir / split
                dst_split = raw_full / split
                if not src_split.exists():
                    continue
                dst_split.mkdir(exist_ok=True)
                for sensor_dir in sorted(src_split.iterdir()):
                    dst_sensor = dst_split / sensor_dir.name
                    if not dst_sensor.exists():
                        sensor_dir.rename(dst_sensor)
                        print(f"  Moved   {split}/{sensor_dir.name}/")
                    else:
                        n = merge_dir(sensor_dir, dst_sensor)
                        if n:
                            print(f"  Merged  {split}/{sensor_dir.name}/  ({n} files)")
                        else:
                            print(f"  Skipped {split}/{sensor_dir.name}/  (already up to date)")
                        if not any(sensor_dir.iterdir()):
                            sensor_dir.rmdir()
                try:
                    src_split.rmdir()
                except OSError:
                    pass
            remove_if_empty(blob_dir)

    # ── 3. Summary ─────────────────────────────────────────────────────────
    print("\nFinal layout:")
    for item in sorted(raw_full.iterdir()):
        if item.is_dir():
            print(f"  {item.name}/")
        else:
            print(f"  {item.name}")

    required = ["v1.0-trainval", "maps", "samples", "sweeps"]
    missing = [r for r in required if not (raw_full / r).exists()]
    if missing:
        print(f"\nWARNING: still missing: {missing}")
        print("Download and extract the corresponding archives, then re-run this script.")
    else:
        print("\nReady — run: python scripts/check_dataset.py --version full")


if __name__ == "__main__":
    main()
