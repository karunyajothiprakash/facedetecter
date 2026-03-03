"""
prepare_dataset.py — Download & Prepare Sample Dataset
========================================================


Downloads the popular "Face Mask Detection" dataset from Kaggle (via
direct GitHub mirrors) or generates a tiny synthetic dataset for quick
smoke-testing the training pipeline.

Usage:
    # Download real dataset (recommended)
    python prepare_dataset.py --source kaggle

    # Generate tiny synthetic dataset (for quick test, no internet needed)
    python prepare_dataset.py --source synthetic --count 50
"""

import argparse
import os
import random
import urllib.request
import zipfile
import numpy as np
import cv2

DATASET_DIR = "dataset"


# ─── Synthetic dataset (for offline / quick testing) ──────────────────────────

def generate_synthetic_dataset(count_per_class: int = 50):
    """
    Create fake face images:
    - with_mask    : random face-like oval + rectangle (mask shape)
    - without_mask : random face-like oval only
    """
    classes = {
        "with_mask":    _make_masked_face,
        "without_mask": _make_bare_face,
    }
    for cls, fn in classes.items():
        path = os.path.join(DATASET_DIR, cls)
        os.makedirs(path, exist_ok=True)
        for i in range(count_per_class):
            img = fn()
            cv2.imwrite(os.path.join(path, f"{cls}_{i:04d}.jpg"), img)
        print(f"[INFO] Generated {count_per_class} '{cls}' images → {path}")


def _base_face(size=128):
    img = np.ones((size, size, 3), dtype=np.uint8) * 210  # skin tone
    cx, cy = size // 2, size // 2
    # Head
    cv2.ellipse(img, (cx, cy), (size // 3, int(size * 0.42)),
                0, 0, 360, (190, 160, 130), -1)
    # Eyes
    for ex in [cx - 18, cx + 18]:
        cv2.circle(img, (ex, cy - 10), 6, (50, 50, 50), -1)
    # Noise
    noise = np.random.randint(0, 25, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


def _make_bare_face(size=128):
    img = _base_face(size)
    # Mouth
    cv2.ellipse(img, (size // 2, size // 2 + 18), (14, 7),
                0, 0, 180, (100, 60, 60), 2)
    return img


def _make_masked_face(size=128):
    img = _base_face(size)
    cx, cy = size // 2, size // 2
    # Mask (blue surgical mask)
    pts = np.array([
        [cx - 28, cy + 4],
        [cx + 28, cy + 4],
        [cx + 32, cy + 28],
        [cx - 32, cy + 28],
    ], np.int32)
    cv2.fillPoly(img, [pts], (200, 130, 60))
    cv2.polylines(img, [pts], True, (150, 100, 40), 1)
    return img


# ─── Real dataset download ─────────────────────────────────────────────────────

# GitHub mirror of the Chandrikadeb7 mask dataset (CC0 licensed subset)
DATASET_ZIP_URL  = "https://github.com/chandrikadeb7/Face-Mask-Detection/archive/refs/heads/master.zip"
EXTRACTED_FOLDER = "Face-Mask-Detection-master"


def download_kaggle_dataset():
    """Download the real face mask dataset from GitHub."""
    zip_path = "face_mask_dataset.zip"

    if os.path.exists(DATASET_DIR) and len(os.listdir(DATASET_DIR)) > 0:
        print(f"[INFO] Dataset already exists at '{DATASET_DIR}', skipping download.")
        return

    print("[INFO] Downloading face mask dataset (~47 MB) …")
    print("       Source: github.com/chandrikadeb7/Face-Mask-Detection")

    try:
        urllib.request.urlretrieve(DATASET_ZIP_URL, zip_path,
            reporthook=_download_progress)
    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}")
        print("[TIP] Run with --source synthetic for an offline alternative.")
        return

    print("\n[INFO] Extracting …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(".")

    # Move dataset folder
    src = os.path.join(EXTRACTED_FOLDER, "dataset")
    if os.path.exists(src):
        import shutil
        shutil.move(src, DATASET_DIR)
        shutil.rmtree(EXTRACTED_FOLDER, ignore_errors=True)
        os.remove(zip_path)
        print(f"[INFO] Dataset ready at '{DATASET_DIR}'")
    else:
        print("[WARN] Expected folder structure not found — check the ZIP contents.")


def _download_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(100.0, 100 * downloaded / total_size)
    bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
    print(f"\r  [{bar}] {pct:.1f}%", end="", flush=True)


# ─── Entry point ──────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Prepare dataset for training")
    ap.add_argument("--source", choices=["kaggle", "synthetic"], default="kaggle",
                    help="'kaggle' downloads real data; 'synthetic' generates fake data")
    ap.add_argument("--count", type=int, default=100,
                    help="Images per class (synthetic only, default: 100)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.source == "kaggle":
        download_kaggle_dataset()
    else:
        generate_synthetic_dataset(args.count)
        print("[INFO] Synthetic dataset created.")
        print("[TIP] This is for pipeline testing only.")
        print("      Use --source kaggle for a real model.")
