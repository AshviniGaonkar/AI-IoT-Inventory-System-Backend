"""
Test YOLO detection + OCR weight reading on a folder of static photos.

Usage:
    & ".venv/Scripts/python.exe" test_photos.py --model "runs/detect/runs/train/fruit_veg_detector3/weights/best.pt" --photos phone_photos

For each photo you will be shown the image and asked to draw a box around
the scale display. Results are saved to photo_results.txt.
"""

import argparse
import csv
import sys
from pathlib import Path
from collections import Counter

import cv2
from ultralytics import YOLO

from weight_reader import WeightReader


SUPPORTED = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def process_photos(args):
    photo_dir = Path(args.photos)
    if not photo_dir.exists():
        sys.exit(f"Folder not found: {photo_dir}")

    photos = sorted(p for p in photo_dir.iterdir() if p.suffix.lower() in SUPPORTED)
    if not photos:
        sys.exit(f"No images found in {photo_dir}")

    print(f"Found {len(photos)} photos in '{photo_dir}'")
    print("For each photo: draw a box around the scale display, then press ENTER.")
    print("Press ESC or close the window to skip OCR for that photo.\n")

    model = YOLO(args.model)
    weight_reader = WeightReader()

    results_out = []

    for i, photo_path in enumerate(photos):
        print(f"[{i+1}/{len(photos)}] {photo_path.name}")
        frame = cv2.imread(str(photo_path))
        if frame is None:
            print(f"  Could not read image, skipping.")
            continue

        # ── YOLO detection ───────────────────────────────────────────
        yolo_results = model(frame, conf=args.conf, verbose=False)
        annotated = yolo_results[0].plot()

        cls_ids = yolo_results[0].boxes.cls.int().tolist()
        confs   = yolo_results[0].boxes.conf.tolist()
        names   = yolo_results[0].names
        counts  = Counter(names[c] for c in cls_ids)

        top_item = counts.most_common(1)[0][0] if counts else None
        top_conf = 0.0
        if top_item:
            top_conf = max(c for cid, c in zip(cls_ids, confs) if names[cid] == top_item)

        # ── ROI selection & OCR ──────────────────────────────────────
        # Show annotated frame and ask user to draw ROI around display
        display_frame = annotated.copy()
        h, w = display_frame.shape[:2]
        # Scale down for display if image is very large
        scale = min(1.0, 1280 / w, 800 / h)
        show = cv2.resize(display_frame, (int(w * scale), int(h * scale)))
        cv2.putText(show, "Draw ROI around scale display, press ENTER. ESC to skip.",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        roi_raw = cv2.selectROI(f"Photo {i+1}/{len(photos)}", show,
                                fromCenter=False, showCrosshair=True)
        cv2.destroyAllWindows()

        weight = None
        if roi_raw[2] > 0 and roi_raw[3] > 0:
            # Scale ROI back to original image coordinates
            rx, ry, rw, rh = roi_raw
            x1 = int(rx / scale)
            y1 = int(ry / scale)
            x2 = int((rx + rw) / scale)
            y2 = int((ry + rh) / scale)
            weight_reader.set_roi(x1, y1, x2, y2)
            weight = weight_reader.read(frame)
        else:
            print("  ROI skipped — no weight reading.")

        # ── Print result ─────────────────────────────────────────────
        all_detections = ', '.join(f"{k}({v})" for k, v in counts.most_common()) or 'none'
        print(f"  Detections : {all_detections}")
        print(f"  Top item   : {top_item} (conf {top_conf:.2f})" if top_item else "  Top item   : none")
        print(f"  Weight     : {weight} g" if weight else "  Weight     : unreadable")
        print()

        results_out.append({
            'photo':       photo_path.name,
            'top_item':    top_item.title() if top_item else '',
            'confidence':  round(top_conf, 4),
            'weight_g':    weight if weight else '',
            'all_detections': all_detections,
        })

        # Save annotated image with weight label
        if weight and top_item:
            label = f"{top_item.title()}: {weight} g  (conf {top_conf:.2f})"
            cv2.putText(annotated, label, (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        out_path = photo_dir / f"_result_{photo_path.stem}.jpg"
        cv2.imwrite(str(out_path), annotated)

    # ── Save results to file ─────────────────────────────────────────
    out_csv  = Path('photo_results.csv')
    out_txt  = Path('photo_results.txt')

    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['photo', 'top_item', 'confidence', 'weight_g', 'all_detections'])
        writer.writeheader()
        writer.writerows(results_out)

    with open(out_txt, 'w') as f:
        f.write(f"Detection Results — {len(results_out)} photos\n")
        f.write("=" * 60 + "\n\n")
        for r in results_out:
            f.write(f"Photo      : {r['photo']}\n")
            f.write(f"Item       : {r['top_item']} (conf {r['confidence']})\n")
            f.write(f"Weight     : {r['weight_g']} g\n")
            f.write(f"All items  : {r['all_detections']}\n")
            f.write("-" * 40 + "\n")

    print(f"Results saved to {out_txt} and {out_csv}")
    print(f"Annotated images saved as _result_*.jpg inside '{photo_dir}'")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model',  required=True, help="Path to trained .pt weights")
    p.add_argument('--photos', default='phone_photos', help="Folder of phone photos")
    p.add_argument('--conf',   type=float, default=0.45, help="YOLO confidence threshold")
    return p.parse_args()


if __name__ == '__main__':
    process_photos(parse_args())
