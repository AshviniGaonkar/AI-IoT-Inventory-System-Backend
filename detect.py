"""
YOLOv8 Fruit & Vegetable Detection — Real-time Webcam Inference
With optional weight reading from a digital scale display (EasyOCR).

& ".venv/Scripts/python.exe" -m uvicorn api_server:app --host 0.0.0.0 --port 8000
http://127.0.0.1:8000/latest
& ".venv/Scripts/python.exe" detect.py --model "runs/detect/runs/train/fruit_veg_detector6/weights/best.pt" --scale --camera 0
& ".venv/Scripts/python.exe" detect.py --model "runs/detect/runs/train/fruit_veg_detector6/weights/best.pt" --scale --camera 1
ngrok http 8000
& ".venv/Scripts/python.exe" -c "from pyngrok import ngrok; t=ngrok.connect(8000); print(t.public_url)"

"""

import argparse
import json
import sys
import time
from pathlib import Path
from collections import Counter
from ultralytics import YOLO
import requests as http_requests

try:
    import cv2
except ImportError:
    sys.exit("opencv-python required: pip install opencv-python")

from weight_reader import WeightReader


def find_model(explicit_path=None):
    """Find the best trained weights, most-recent first."""
    if explicit_path and Path(explicit_path).exists():
        return explicit_path

    runs = Path('runs/train')
    if runs.exists():
        candidates = sorted(
            runs.glob('fruit_veg_detector*/weights/best.pt'),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if candidates:
            return str(candidates[0])

    for p in ['best.pt', 'runs/train/fruit_veg_detector/weights/best.pt']:
        if Path(p).exists():
            return p
    return None


def run(args):
    model_path = find_model(args.model)
    if model_path is None:
        sys.exit("No model found. Train first: python train.py")

    print(f"Model : {model_path}")
    print(f"Conf  : {args.conf}")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── Weight reader setup ──────────────────────────────────────────
    ROI_CONFIG = Path("scale_roi.json")

    weight_reader = None
    if args.scale:
        roi = None

        # Priority: explicit arg > saved config > interactive selection
        if args.scale_roi:
            roi = tuple(int(v) for v in args.scale_roi.split(','))
            assert len(roi) == 4, "--scale-roi must be x1,y1,x2,y2"
        elif ROI_CONFIG.exists():
            roi = tuple(json.load(open(ROI_CONFIG)))
            print(f"Scale ROI loaded from {ROI_CONFIG}: {roi}")

        weight_reader = WeightReader(roi=roi)

        # If still no ROI, try interactive selection (needs display + mouse)
        if roi is None:
            ok, first_frame = cap.read()
            if ok:
                selected = WeightReader.select_roi_interactive(first_frame)
                if selected:
                    weight_reader.set_roi(*selected)
                    json.dump(list(selected), open(ROI_CONFIG, "w"))
                    print(f"Scale ROI set and saved: {selected}")
                else:
                    print("No ROI selected — weight reading disabled.")
                    weight_reader = None
    # ─────────────────────────────────────────────────────────────────

    controls = "Controls: q=quit  s=screenshot  p=pause  SPACE=send to API"
    if weight_reader:
        controls += "  r=reselect scale ROI"
    print(f"{controls}\n")

    window = 'Fruit & Vegetable Detection'
    fps = 0.0
    frame_count = 0
    t_start = time.perf_counter()
    paused = False

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed.")
                    break

                results = model(frame, conf=args.conf, verbose=False)
                annotated = results[0].plot()

                # FPS (smoothed over 10 frames)
                frame_count += 1
                if frame_count % 10 == 0:
                    now = time.perf_counter()
                    fps = 10.0 / (now - t_start)
                    t_start = now

                # Detection summary
                cls_ids = results[0].boxes.cls.int().tolist()
                confs = results[0].boxes.conf.tolist()
                names = results[0].names
                counts = Counter(names[c] for c in cls_ids)

                # Track top item and its best confidence
                top_item = counts.most_common(1)[0][0] if counts else None
                top_conf = 0.0
                if top_item:
                    top_conf = max(
                        c for cid, c in zip(cls_ids, confs)
                        if names[cid] == top_item
                    )

                info = f"FPS: {fps:.1f} | {len(cls_ids)} detections"
                cv2.putText(annotated, info, (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                if counts:
                    summary = ', '.join(f"{k}({v})" for k, v in counts.most_common())
                    cv2.putText(annotated, summary[:90], (12, 58),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

                # ── Write state for GPIO button (button_listener.py) ─────
                if frame_count % 5 == 0:
                    _w = weight_reader._last_weight if weight_reader else 0
                    _state = {
                        "item": top_item.title() if top_item else "",
                        "weight": _w or 0,
                        "confidence": round(top_conf, 4),
                    }
                    try:
                        with open("/tmp/fruit_detection.json", "w") as _f:
                            json.dump(_state, _f)
                    except OSError:
                        pass
                # ─────────────────────────────────────────────────────────

                # ── Read weight from scale display ───────────────
                if weight_reader:
                    # Read every 5th frame to save CPU (OCR is slow)
                    weight = None
                    if frame_count % 5 == 0:
                        weight = weight_reader.read(frame)
                    else:
                        weight = weight_reader._last_weight

                    weight_reader.draw_overlay(annotated, weight, item_name=top_item)

                    # Print combined result periodically
                    if weight and frame_count % 30 == 0 and top_item:
                        print(f"  Item: {top_item}  |  Weight: {weight} g")
                # ─────────────────────────────────────────────────

                cv2.imshow(window, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print("Paused" if paused else "Resumed")
            elif key == ord('s') and not paused:
                fname = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(fname, annotated)
                print(f"Saved: {fname}")
            elif key == ord(' ') and not paused:
                # Send current detection to API
                if top_item:
                    w = weight_reader._last_weight if weight_reader else None
                    payload = {
                        "item": top_item.title(),
                        "weight": w if w else 0,
                        "confidence": round(top_conf, 4),
                    }
                    try:
                        resp = http_requests.post(
                            f"{args.api_url}/detect", json=payload, timeout=2
                        )
                        print(f"  >> Sent: {payload['item']} | {payload['weight']} g | "
                              f"conf {payload['confidence']} — {resp.json()}")
                    except Exception as e:
                        print(f"  >> API error: {e}")
                else:
                    print("  >> No detection to send.")
            elif key == ord('r') and weight_reader and not paused:
                selected = WeightReader.select_roi_interactive(frame)
                if selected:
                    weight_reader.set_roi(*selected)
                    json.dump(list(selected), open(ROI_CONFIG, "w"))
                    print(f"Scale ROI updated and saved: {selected}")

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Done.")


def parse_args():
    p = argparse.ArgumentParser(description="Real-time fruit/veg detection")
    p.add_argument('--model',  default=None, help="Path to .pt weights")
    p.add_argument('--conf',   type=float, default=0.45, help="Confidence threshold")
    p.add_argument('--camera', type=int, default=0, help="Camera index")
    p.add_argument('--scale',  action='store_true',
                   help="Enable weight reading from digital scale display")
    p.add_argument('--scale-roi', default=None,
                   help="Scale display ROI as x1,y1,x2,y2 (e.g. 400,500,700,600). "
                        "If omitted with --scale, you'll draw it interactively.")
    p.add_argument('--api-url', default='http://localhost:8000',
                   help="API server URL (default: http://localhost:8000)")
    return p.parse_args()


if __name__ == '__main__':
    run(parse_args())
