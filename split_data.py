"""
Split a flat images/labels folder into train/val/test splits.
Output matches YOLO's expected structure.
"""

import argparse
import random
import shutil
from pathlib import Path

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def split_dataset(source, dest, train_ratio=0.8, val_ratio=0.1, seed=42):
    src_images = Path(source) / 'images'
    src_labels = Path(source) / 'labels'

    if not src_images.exists():
        raise FileNotFoundError(f"No images folder at {src_images}")

    images = [f for f in src_images.iterdir() if f.suffix.lower() in IMG_EXTENSIONS]
    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        'train': images[:n_train],
        'val':   images[n_train:n_train + n_val],
        'test':  images[n_train + n_val:],
    }

    for split_name, file_list in splits.items():
        img_dir = Path(dest) / split_name / 'images'
        lbl_dir = Path(dest) / split_name / 'labels'
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in file_list:
            shutil.copy2(img_path, img_dir / img_path.name)
            label_path = src_labels / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy2(label_path, lbl_dir / label_path.name)

    print(f"Split {n} images: {len(splits['train'])} train / "
          f"{len(splits['val'])} val / {len(splits['test'])} test -> {dest}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Split dataset into train/val/test")
    p.add_argument('--source',      default='dataset_converted')
    p.add_argument('--dest',        default='dataset_final')
    p.add_argument('--train-ratio', type=float, default=0.8)
    p.add_argument('--val-ratio',   type=float, default=0.1)
    args = p.parse_args()
    split_dataset(args.source, args.dest, args.train_ratio, args.val_ratio)
