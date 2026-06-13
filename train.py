"""
YOLOv8 Fruit & Vegetable Detection — Training Script
Tuned for: RTX 4060 (8 GB VRAM) + 24 GB RAM
"""

import argparse
import torch
from pathlib import Path
from ultralytics import YOLO

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def gpu_banner():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info()
        print(f"  GPU : {name}")
        print(f"  VRAM: {free >> 20} / {total >> 20} MiB free")
        print(f"  CUDA: {torch.version.cuda}")
    else:
        print("  GPU : unavailable — will train on CPU")


def count_images(dataset_root):
    root = Path(dataset_root)
    out = {}
    for tag, folder in [('train', 'train'), ('val', 'valid'), ('test', 'test')]:
        d = root / folder / 'images'
        out[tag] = sum(1 for f in d.iterdir() if f.suffix.lower() in IMG_EXTENSIONS) if d.exists() else 0
    return out


def train(args):
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    use_gpu = torch.cuda.is_available()
    device = '0' if use_gpu else 'cpu'

    print("=" * 58)
    print("  YOLOv8 Fruit & Vegetable Detector — Training")
    print("=" * 58)
    gpu_banner()

    counts = count_images(data_yaml.parent)
    print(f"  Data : {counts['train']} train / {counts['val']} val / {counts['test']} test")
    print(f"  Model: yolov8{args.model} | Epochs: {args.epochs} | Img: {args.imgsz} | Batch: {args.batch}")
    print("=" * 58, "\n")

    if use_gpu:
        torch.backends.cudnn.benchmark = False

    model = YOLO(f'yolov8{args.model}.pt')

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=device,
        amp=use_gpu,
        name='fruit_veg_detector',
        project=args.save_dir,

        # --- Performance (24 GB RAM + RTX 4060 8 GB) ---
        workers=2,              # reduced to avoid CUDA pin_memory error on RTX 5070 Ti
        cache='disk',           # RAM can't hold all images; disk cache avoids repeated decoding
        close_mosaic=10,
        cos_lr=True,
        nbs=64,                 # nominal batch size for LR scaling

        # --- Augmentation (aggressive color jitter to fix apple/tomato confusion) ---
        hsv_h=0.02,             # hue shift
        hsv_s=0.9,              # high saturation jitter — forces shape learning
        hsv_v=0.5,              # brightness jitter
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,             # blends images — helps distinguish similar-looking classes

        # --- Optimizer ---
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,

        # --- Bookkeeping ---
        pretrained=True,
        val=True,
        save=True,
        save_period=-1,
        plots=True,
        verbose=True,
        seed=42,
    )

    best = results.save_dir / 'weights' / 'best.pt'
    print(f"\nDone. Best weights -> {best}")
    print("Run detection:  python detect.py")
    return results


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv8 fruit/veg detector")
    p.add_argument('--model',    default='n', choices=['n', 's', 'm', 'l', 'x'],
                   help="YOLOv8 size (default: n — fastest, good with 640px)")
    p.add_argument('--epochs',   type=int, default=100)
    p.add_argument('--imgsz',    type=int, default=640,
                   help="Image size (640 lets the model see shape detail)")
    p.add_argument('--batch',    type=int, default=32,
                   help="Batch size (32 fits with yolov8n at 640px on 8GB VRAM)")
    p.add_argument('--patience', type=int, default=25,
                   help="Early-stop patience (give it room to converge)")
    p.add_argument('--data',     default='dataset/data.yaml')
    p.add_argument('--save-dir', default='runs/train')
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
