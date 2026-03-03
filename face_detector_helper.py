"""
face_detector_helper.py — OpenCV DNN Face Detector
====================================================

"""

import os, urllib.request
import numpy as np
import cv2

PROTOTXT = "face_detector/deploy.prototxt"
WEIGHTS  = "face_detector/res10_300x300_ssd_iter_140000_fp16.caffemodel"

_PROTO_URL   = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
_WEIGHTS_URL = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20180205_fp16/res10_300x300_ssd_iter_140000_fp16.caffemodel"


def load_face_detector():
    os.makedirs("face_detector", exist_ok=True)
    if not os.path.exists(PROTOTXT):
        print("[INFO] Downloading face detector prototxt …")
        urllib.request.urlretrieve(_PROTO_URL, PROTOTXT)
    if not os.path.exists(WEIGHTS):
        print("[INFO] Downloading face detector weights (~2 MB) …")
        urllib.request.urlretrieve(_WEIGHTS_URL, WEIGHTS)
    print("[INFO] Face detector loaded.")
    return cv2.dnn.readNet(PROTOTXT, WEIGHTS)


def detect_faces(frame: np.ndarray, net, conf_thresh: float = 0.5) -> list:
    """Return list of (x1,y1,x2,y2) bounding boxes."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104, 177, 123)
    )
    net.setInput(blob)
    dets = net.forward()

    boxes = []
    for i in range(dets.shape[2]):
        if dets[0, 0, i, 2] < conf_thresh:
            continue
        box = (dets[0, 0, i, 3:7] * [w, h, w, h]).astype("int")
        x1, y1, x2, y2 = box
        boxes.append((max(0,x1), max(0,y1), min(w-1,x2), min(h-1,y2)))
    return boxes
