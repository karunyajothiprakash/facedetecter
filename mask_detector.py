"""
Face Detector
=============

"""

import os
import urllib.request
import numpy as np
import cv2

# Caffe model URLs (auto-downloaded on first run)
PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
WEIGHTS_URL  = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20180205_fp16/res10_300x300_ssd_iter_140000_fp16.caffemodel"

PROTOTXT_PATH = "face_detector/deploy.prototxt"
WEIGHTS_PATH  = "face_detector/res10_300x300_ssd_iter_140000_fp16.caffemodel"


def download_face_detector():
    """Download Caffe face detector model files if not present."""
    os.makedirs("face_detector", exist_ok=True)

    if not os.path.exists(PROTOTXT_PATH):
        print("[INFO] Downloading face detector prototxt …")
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
        print("[INFO] → deploy.prototxt saved")

    if not os.path.exists(WEIGHTS_PATH):
        print("[INFO] Downloading face detector weights (~2 MB) …")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
        print("[INFO] → caffemodel saved")


def load_face_detector():
    """Load and return the OpenCV DNN face net."""
    download_face_detector()
    net = cv2.dnn.readNet(PROTOTXT_PATH, WEIGHTS_PATH)
    print("[INFO] Face detector loaded")
    return net


def detect_faces(frame: np.ndarray, net, confidence_threshold: float = 0.5):
    """
    Detect faces in a frame using the DNN model.

    Args:
        frame              : BGR image (numpy array)
        net                : Loaded cv2.dnn net
        confidence_threshold: Minimum detection confidence

    Returns:
        List of (startX, startY, endX, endY) bounding boxes (clamped to frame)
    """
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0),
    )
    net.setInput(blob)
    detections = net.forward()

    boxes = []
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf < confidence_threshold:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
        # Clamp to frame bounds
        startX = max(0, startX); startY = max(0, startY)
        endX   = min(w - 1, endX); endY = min(h - 1, endY)
        boxes.append((startX, startY, endX, endY))

    return boxes


def draw_prediction(frame: np.ndarray,
                    box:   tuple,
                    label: str,
                    conf:  float,
                    color: tuple) -> None:
    """
    Draw bounding box + label on frame in-place.

    Args:
        frame : BGR image
        box   : (startX, startY, endX, endY)
        label : "with_mask" or "without_mask"
        conf  : confidence score 0–1
        color : BGR tuple
    """
    (startX, startY, endX, endY) = box
    display = f"{label.replace('_', ' ').title()}: {conf:.0%}"

    # Rectangle
    cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    # Label background
    (tw, th), _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    by = startY - 10 if startY - 10 > 10 else startY + 10
    cv2.rectangle(frame, (startX, by - th - 5), (startX + tw + 4, by + 2), color, -1)

    # Label text
    cv2.putText(frame, display, (startX + 2, by - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
