# dataset.py
import os
from glob import glob
from typing import List, Dict, Tuple

import torch
from torch.utils.data import Dataset
import cv2
import numpy as np


class MacaqueDataset(Dataset):
    """
    PyTorch Dataset for the macaque detection task.

    Expects a root directory that contains subfolders like:
        0_100/, 1_100/, ..., 9_100/
    Each subfolder must contain:
        images/           - .jpg images
        labels_with_ids/  - .txt files with YOLO-like annotations

    Each label line:
        <class_id> <track_id> <x_center> <y_center> <width> <height>
    where coordinates are normalized to [0, 1] relative to image width/height.
    """

    def __init__(self, root_dir: str, transforms=None):
        self.root_dir = root_dir
        self.transforms = transforms

        # Collect all image paths from subfolders
        pattern = os.path.join(root_dir, "*", "images", "*.jpg")
        self.image_paths = sorted(glob(pattern))
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {pattern}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_image(self, path: str) -> Tuple[np.ndarray, int, int]:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image {path}")
        # Convert BGR (OpenCV) to RGB (PyTorch convention)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        return img, h, w

    def _load_boxes(self, label_path: str, img_w: int, img_h: int) -> np.ndarray:
        """
        Load YOLO-style normalized boxes and convert to absolute [xmin, ymin, xmax, ymax].
        """
        if not os.path.exists(label_path):
            # No objects in this image
            return np.zeros((0, 4), dtype=np.float32)

        boxes: List[List[float]] = []
        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 6:
                    continue
                class_id, track_id, xc, yc, w, h = parts
                xc = float(xc) * img_w
                yc = float(yc) * img_h
                bw = float(w) * img_w
                bh = float(h) * img_h

                xmin = xc - bw / 2.0
                ymin = yc - bh / 2.0
                xmax = xc + bw / 2.0
                ymax = yc + bh / 2.0

                boxes.append([xmin, ymin, xmax, ymax])

        if len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        return np.array(boxes, dtype=np.float32)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]

        # Derive label path
        seq_dir = os.path.dirname(os.path.dirname(img_path))  # .../<seq>/
        labels_dir = os.path.join(seq_dir, "labels_with_ids")
        base = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_dir, base + ".txt")

        # Load image and boxes
        img, h, w = self._load_image(img_path)
        boxes_np = self._load_boxes(label_path, w, h)

        # Convert image to tensor [C, H, W] in [0,1]
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        # Build target dict for Faster R-CNN
        num_objs = boxes_np.shape[0]
        boxes = torch.as_tensor(boxes_np, dtype=torch.float32)

        # Faster R-CNN expects labels starting from 1; 1 == macaque
        labels = torch.ones((num_objs,), dtype=torch.int64)

        image_id = torch.tensor([idx])
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)

        target: Dict[str, torch.Tensor] = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd,
        }

        if self.transforms is not None:
            img_tensor = self.transforms(img_tensor)

        return img_tensor, target

