"""
detect_webcam.py — Real-Time Webcam Mask Detection (Alert Mode)
================================================================


Output : Console alerts + sound beep + desktop popup + CSV log
         (NO video window drawn — alert-only mode)

Usage:
    python detect_webcam.py
    python detect_webcam.py --camera 1 --cooldown 5
    python detect_webcam.py --show            ← add minimal preview window
"""

import argparse, pickle, time, cv2
from mask_detector        import load_trained_model, predict_mask, CONFIDENCE
from face_detector_helper import load_face_detector, detect_faces
from alert_system         import AlertSystem


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",    default="mask_detector.h5")
    ap.add_argument("--labels",   default="label_binarizer.pkl")
    ap.add_argument("--camera",   type=int,   default=0)
    ap.add_argument("--cooldown", type=float, default=3.0,
                    help="Seconds between repeated violation alerts (default 3)")
    ap.add_argument("--interval", type=float, default=0.5,
                    help="Seconds between frame checks (default 0.5)")
    ap.add_argument("--show",     action="store_true",
                    help="Show a minimal preview window")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-popup", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()

    print("[INFO] Loading models …")
    face_net   = load_face_detector()
    mask_model = load_trained_model(args.model)
    with open(args.labels, "rb") as f:
        lb = pickle.load(f)

    alerts = AlertSystem(
        enable_sound   = not args.no_sound,
        enable_popup   = not args.no_popup,
        enable_log     = True,
        alert_cooldown = args.cooldown,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise IOError(f"Cannot open camera {args.camera}")

    print(f"\n[INFO] Webcam started. Checking every {args.interval}s.")
    print(f"[INFO] Press Ctrl+C to stop.\n")

    last_check = 0.0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            if now - last_check >= args.interval:
                last_check = now
                boxes      = detect_faces(frame, face_net, CONFIDENCE)
                results    = []
                for (x1, y1, x2, y2) in boxes:
                    roi = frame[y1:y2, x1:x2]
                    if roi.size == 0:
                        continue
                    label, conf = predict_mask(roi, mask_model, lb)
                    results.append((label, conf))
                alerts.check(results, source_label="Webcam")

            if args.show:
                cv2.imshow("Mask Monitor (alert-only mode)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        alerts.summary()


if __name__ == "__main__":
    main()
