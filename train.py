"""
train.py — Train the Face Mask Detector
========================================


Usage:
    python train.py --dataset dataset

Dataset folder structure expected:
    dataset/
        with_mask/     (images of people wearing masks)
        without_mask/  (images of people without masks)
"""

import argparse
from detect_video import train

def parse_args():
    ap = argparse.ArgumentParser(description="Train Face Mask Detector")
    ap.add_argument("-d", "--dataset",  required=True,
                    help="Path to dataset directory")
    ap.add_argument("-m", "--model",    default="mask_detector.h5",
                    help="Output model file (default: mask_detector.h5)")
    ap.add_argument("-l", "--labels",   default="label_binarizer.pkl",
                    help="Output label binarizer file")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("=" * 55)
    print("  Face Mask Detector — Training")
    print(f"  Dataset : {args.dataset}")
    print(f"  Model   : {args.model}")
    print("=" * 55)
    model, lb = train(
        dataset_dir    = args.dataset,
        model_save_path= args.model,
        lb_save_path   = args.labels,
    )
    print("\n[DONE] Training complete!")
