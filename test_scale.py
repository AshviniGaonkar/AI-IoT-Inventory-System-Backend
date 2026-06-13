"""
Quick test — camera + scale weight reading only (no YOLO needed).
Auto-detects the scale display — just point the camera and run.

Usage:  python test_scale.py
        python test_scale.py --camera 1
        python test_scale.py --scale-roi 400,500,700,600   (optional: skip auto-detect)
"""

import argparse
import signal
import sys
import time

try:
    import cv2
except ImportError:
    sys.exit("pip install opencv-python")

from weight_reader import WeightReader

# Ctrl+C always exits cleanly, even when OpenCV window isn't focused
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))


def main():
    p = argparse.ArgumentParser(description="Test scale weight reading")
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--scale-roi', default=None,
                   help="x1,y1,x2,y2 — use fixed ROI instead of auto-detect")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Fixed ROI or auto-detect
    roi = None
    if args.scale_roi:
        roi = tuple(int(v) for v in args.scale_roi.split(','))
        print(f"Using fixed ROI: {roi}")
    else:
        print("Auto-detect mode — point the camera at the scale display.")

    reader = WeightReader(roi=roi)
    print("Controls: q=quit  d=show debug/preprocessed view\n")

    show_debug = False
    frame_count = 0
    fps = 0.0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_count += 1

            # FPS counter
            if frame_count % 10 == 0:
                now = time.perf_counter()
                fps = 10.0 / (now - t_start)
                t_start = now

            # Read weight every 5th frame (OCR is slow)
            if frame_count % 5 == 0:
                weight = reader.read(frame)
            else:
                weight = reader._last_weight

            # Draw ROI box + weight overlay
            reader.draw_overlay(frame, weight)

            # Large weight display
            if weight is not None:
                text = f"{weight:.3f} kg"
                cv2.putText(frame, text, (12, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 3)
            else:
                cv2.putText(frame, "Searching for scale display...", (12, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Scale Test", frame)

            # Debug: show preprocessed crop
            if show_debug:
                active_roi = reader.get_active_roi()
                if active_roi:
                    x1, y1, x2, y2 = active_roi
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        processed = WeightReader.preprocess(crop)
                        cv2.imshow("Preprocessed", processed)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                show_debug = not show_debug
                if not show_debug:
                    cv2.destroyWindow("Preprocessed")
                print(f"Debug view: {'ON' if show_debug else 'OFF'}")

    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
