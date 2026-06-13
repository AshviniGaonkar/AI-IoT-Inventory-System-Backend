"""
Auto-label images using a trained YOLOv8 model.
Runs inference on unlabeled images and writes YOLO-format .txt labels.
"""

import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def auto_label(model_path, source_dir, output_dir, confidence=0.4):
    model = YOLO(model_path)

    src = Path(source_dir)
    img_out = Path(output_dir) / 'images'
    lbl_out = Path(output_dir) / 'labels'
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    images = [f for f in src.rglob('*') if f.suffix.lower() in IMG_EXTENSIONS]
    print(f"Found {len(images)} images in {src}")

    labeled = 0
    for i, img_path in enumerate(images, 1):
        results = model(str(img_path), conf=confidence, verbose=False)
        boxes = results[0].boxes

        if len(boxes) == 0:
            continue

        # Copy original (no lossy re-encoding)
        shutil.copy2(img_path, img_out / img_path.name)

        # YOLO-format labels
        with open(lbl_out / f"{img_path.stem}.txt", 'w') as f:
            for box in boxes:
                cls = int(box.cls[0])
                x, y, w, h = box.xywhn[0].tolist()
                f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

        labeled += 1
        if i % 50 == 0:
            print(f"  [{i}/{len(images)}] {labeled} labeled so far")

    print(f"Done. Labeled {labeled}/{len(images)} images -> {output_dir}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Auto-label images with a trained YOLO model")
    p.add_argument('--model',  default='runs/train/fruit_veg_detector/weights/best.pt')
    p.add_argument('--source', default='dataset')
    p.add_argument('--output', default='dataset_converted')
    p.add_argument('--conf',   type=float, default=0.4)
    args = p.parse_args()
    auto_label(args.model, args.source, args.output, args.conf)
