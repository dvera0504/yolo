import os
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, read_image, write_png
from torchvision.transforms.v2 import functional as F
from torchvision.utils import draw_bounding_boxes

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
ROOT = "datasets"


class Asteroid(torch.utils.data.Dataset):
    """
    YOLO-format object detection dataset (bounding boxes only).

    Expected layout:
        root/
            images/train/*.jpg (or .png, .jpeg, .bmp)
            labels/train/*.txt   (same file stem as the image)

    Each label line is:  class_id x_center y_center width height
    where all values are normalized to [0, 1] by image width/height.

    Targets follow the torchvision detection format:
        boxes    FloatTensor[N, 4] in XYXY absolute pixels
        labels   Int64Tensor[N]    class_id + 1 (0 is reserved for background)
    """

    def __init__(self, root, split="train", transforms=None):
        self.root = root
        self.split = split
        self.transforms = transforms

        self.img_dir = os.path.join(root, "images", split)
        self.label_dir = os.path.join(root, "labels", split)


        self.imgs = sorted(
            f for f in os.listdir(self.img_dir) if f.lower().endswith(IMAGE_EXTS)
        )

     def __getitem__(self, idx):
        img_name = self.imgs[idx]
        label_name = os.path.splitext(img_name)[0] + ".txt"

        img = read_image(os.path.join(self.img_dir, img_name), mode=ImageReadMode.RGB)
        img = tv_tensors.Image(img)
        _, h, w = img.shape

        # Parse "class cx cy w h" lines; a missing file means no objects
        label_path = os.path.join(self.label_dir, label_name)
        rows = []
        if os.path.exists(label_path):
            with open(label_path) as f:
                rows = [[float(v) for v in line.split()] for line in f if line.strip()]
        data = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)

        labels = data[:, 0].long() + 1  # 0 is reserved for background

        # Normalized cx, cy, w, h -> pixels
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        boxes = data[:, 1:] * scale

        target = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes, format="CXCYWH", canvas_size=F.get_size(img)
            ),
            "labels": labels,
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.imgs)



