"""
detect_image.py — Face Mask Detection on a Single Image


Usage:
    python detect_image.py --image test.jpg
    python detect_image.py --image test.jpg --output result.jpg
"""

import argparse
import pickle
import cv2

from mask_detector        import load_trained_model, predict_mask, CONFIDENCE
from face_detector_helper import load_face_detector, detect_faces, draw_prediction


def parse_args():
    ap = argparse.ArgumentParser(description="Mask Detection on Image")
    ap.add_argument("-i", "--image",  required=True, help="Path to input image")
    ap.add_argument("-m", "--model",  default="mask_detector.h5")
    ap.add_argument("-l", "--labels", default="label_binarizer.pkl")
    ap.add_argument("-o", "--output", default=None,
                    help="Optional output image path (e.g., result.jpg)")
    return ap.parse_args()


def main():
    args = parse_args()

    # Load models
    print("[INFO] Loading models …")
    face_net   = load_face_detector()
    mask_model = load_trained_model(args.model)
    with open(args.labels, "rb") as f:
        lb = pickle.load(f)

    # Read image
    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(f"Image not found: {args.image}")

    # Detect & annotate
    boxes = detect_faces(frame, face_net, confidence_threshold=CONFIDENCE)

    if not boxes:
        print("[INFO] No faces detected.")
    else:
        with_mask = no_mask = 0
        for box in boxes:
            (startX, startY, endX, endY) = box
            face_roi = frame[startY:endY, startX:endX]
            if face_roi.size == 0:
                continue
            label, conf, color = predict_mask(face_roi, mask_model, lb)
            draw_prediction(frame, box, label, conf, color)
            if label == "with_mask":
                with_mask += 1
            else:
                no_mask += 1

        print(f"[RESULT] Faces detected : {len(boxes)}")
        print(f"         With mask      : {with_mask}")
        print(f"         Without mask   : {no_mask}")

    # Save output
    if args.output:
        cv2.imwrite(args.output, frame)
        print(f"[INFO] Output saved → {args.output}")

    # Display
    cv2.imshow("Mask Detection Result", frame)
    print("[INFO] Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
