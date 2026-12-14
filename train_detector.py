"""YOLOv3-style single-class (asteroid) detector trained from scratch.

Run:  python train_detector.py
Outputs (plots, metrics, checkpoints, test visualisations) go to ./runs/
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

import matplotlib

matplotlib.use("Agg")  # write figures to files instead of blocking on plt.show()
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from tqdm import tqdm

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = PROJECT_ROOT / "datasets"          # csv paths are relative to this
OUT_DIR = PROJECT_ROOT / "runs"

SEED = 7
SUBSET_FRACTION = 0.05      # use only 5% of every split
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", 256))  # multiple of 32; 256 keeps CPU training tractable
NUM_WORKERS = 4

CONF_THRESHOLD = 0.5        # for precision/recall/F1 and the visualisations
NMS_IOU_THRESHOLD = 0.45
MAP_IOU_THRESHOLD = 0.5
NUM_VIS_IMAGES = 32         # test images to draw

device = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = device == "cuda"

class_labels = ["asteroid"]
NUM_CLASSES = len(class_labels)

# Anchor boxes (normalised 0-1) for the 3 scales, coarse -> fine, as in YOLOv3
ANCHORS = [
    [(0.28, 0.22), (0.38, 0.48), (0.9, 0.78)],
    [(0.07, 0.15), (0.15, 0.11), (0.14, 0.29)],
    [(0.02, 0.03), (0.04, 0.07), (0.08, 0.06)],
]
GRID_SIZES = [IMAGE_SIZE // 32, IMAGE_SIZE // 16, IMAGE_SIZE // 8]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Box utilities
# --------------------------------------------------------------------------- #
def iou(box1, box2, is_pred=True):
    """IoU of [x, y, w, h] boxes (is_pred=True) or of [w, h] shapes only."""
    if is_pred:
        b1_x1 = box1[..., 0:1] - box1[..., 2:3] / 2
        b1_y1 = box1[..., 1:2] - box1[..., 3:4] / 2
        b1_x2 = box1[..., 0:1] + box1[..., 2:3] / 2
        b1_y2 = box1[..., 1:2] + box1[..., 3:4] / 2

        b2_x1 = box2[..., 0:1] - box2[..., 2:3] / 2
        b2_y1 = box2[..., 1:2] - box2[..., 3:4] / 2
        b2_x2 = box2[..., 0:1] + box2[..., 2:3] / 2
        b2_y2 = box2[..., 1:2] + box2[..., 3:4] / 2

        x1 = torch.max(b1_x1, b2_x1)
        y1 = torch.max(b1_y1, b2_y1)
        x2 = torch.min(b1_x2, b2_x2)
        y2 = torch.min(b1_y2, b2_y2)
        intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

        box1_area = abs((b1_x2 - b1_x1) * (b1_y2 - b1_y1))
        box2_area = abs((b2_x2 - b2_x1) * (b2_y2 - b2_y1))
        union = box1_area + box2_area - intersection
        return intersection / (union + 1e-6)

    intersection_area = torch.min(box1[..., 0], box2[..., 0]) * \
        torch.min(box1[..., 1], box2[..., 1])
    box1_area = box1[..., 0] * box1[..., 1]
    box2_area = box2[..., 0] * box2[..., 1]
    union_area = box1_area + box2_area - intersection_area
    return intersection_area / (union_area + 1e-6)


def iou_matrix(a, b):
    """Pairwise IoU between [N,4] and [M,4] boxes in (x, y, w, h) format."""
    a_x1, a_y1 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2
    a_x2, a_y2 = a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    b_x1, b_y1 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2
    b_x2, b_y2 = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = (torch.min(a_x2[:, None], b_x2[None]) - torch.max(a_x1[:, None], b_x1[None])).clamp(0)
    ih = (torch.min(a_y2[:, None], b_y2[None]) - torch.max(a_y1[:, None], b_y1[None])).clamp(0)
    inter = iw * ih
    area_a = (a[:, 2] * a[:, 3])[:, None]
    area_b = (b[:, 2] * b[:, 3])[None]
    return inter / (area_a + area_b - inter + 1e-6)


def nms(bboxes, iou_threshold, threshold, max_det=100, pre_nms_topk=1000):
    """Greedy per-class NMS.

    bboxes: tensor [N, 6] = (class, score, x, y, w, h). Returns tensor [K, 6].
    """
    bboxes = bboxes[bboxes[:, 1] > threshold]
    if bboxes.numel() == 0:
        return bboxes
    bboxes = bboxes[bboxes[:, 1].argsort(descending=True)][:pre_nms_topk]
    keep = []
    suppressed = torch.zeros(len(bboxes), dtype=torch.bool)
    ious = iou_matrix(bboxes[:, 2:], bboxes[:, 2:])
    same_class = bboxes[:, 0][:, None] == bboxes[:, 0][None]
    for i in range(len(bboxes)):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= max_det:
            break
        suppressed |= (ious[i] > iou_threshold) & same_class[i]
    return bboxes[keep]


def convert_cells_to_bboxes(predictions, anchors, s, is_predictions=True):
    """Convert one scale's grid output to [B, A*S*S, 6] = (class, score, x, y, w, h)."""
    predictions = predictions.clone().float()
    batch_size = predictions.shape[0]
    num_anchors = len(anchors)
    box_predictions = predictions[..., 1:5]

    if is_predictions:
        anchors = anchors.reshape(1, len(anchors), 1, 1, 2)
        box_predictions[..., 0:2] = torch.sigmoid(box_predictions[..., 0:2])
        box_predictions[..., 2:] = torch.exp(box_predictions[..., 2:]) * anchors
        scores = torch.sigmoid(predictions[..., 0:1])
        best_class = torch.argmax(predictions[..., 5:], dim=-1).unsqueeze(-1).float()
    else:
        scores = predictions[..., 0:1]
        best_class = predictions[..., 5:6]

    cell_indices = (
        torch.arange(s)
        .repeat(batch_size, num_anchors, s, 1)
        .unsqueeze(-1)
        .to(predictions.device)
    )
    x = 1 / s * (box_predictions[..., 0:1] + cell_indices)
    y = 1 / s * (box_predictions[..., 1:2] + cell_indices.permute(0, 1, 3, 2, 4))
    width_height = 1 / s * box_predictions[..., 2:4]

    return torch.cat((best_class, scores, x, y, width_height), dim=-1).reshape(
        batch_size, num_anchors * s * s, 6
    )


def decode_predictions(outputs, scaled_anchors, conf_threshold, iou_threshold):
    """Model outputs (3 scales) -> list (per image) of [K, 6] tensors after NMS."""
    per_scale = [
        convert_cells_to_bboxes(out, scaled_anchors[i], s=out.shape[2])
        for i, out in enumerate(outputs)
    ]
    all_boxes = torch.cat(per_scale, dim=1).cpu()
    return [nms(b, iou_threshold, conf_threshold) for b in all_boxes]


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(model, optimizer, filename):
    torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict()}, filename)


def load_checkpoint(checkpoint_file, model, optimizer=None):
    checkpoint = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class Dataset(torch.utils.data.Dataset):
    def __init__(self, label_list, root_dir, anchors, image_size=416,
                 grid_sizes=(13, 26, 52), num_classes=1, transform=None):
        self.label_list = label_list.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.transform = transform
        self.grid_sizes = grid_sizes
        self.anchors = torch.tensor(anchors[0] + anchors[1] + anchors[2])
        self.num_anchors = self.anchors.shape[0]
        self.num_anchors_per_scale = self.num_anchors // 3
        self.num_classes = num_classes
        self.ignore_iou_thresh = 0.5

    def __len__(self):
        return len(self.label_list)

    def __getitem__(self, idx):
        img_rel, label_rel = self.label_list.iloc[idx, 0], self.label_list.iloc[idx, 1]
        label_path = self.root_dir / label_rel
        img_path = self.root_dir / img_rel

        # YOLO label rows: class x y w h
        if label_path.exists() and label_path.stat().st_size > 0:
            raw = np.loadtxt(fname=label_path, delimiter=" ", ndmin=2)
        else:
            raw = np.zeros((0, 5))
        class_ids = raw[:, 0].astype(int).tolist()
        boxes = np.clip(raw[:, 1:5], 0.0, 1.0).tolist()

        image = np.array(Image.open(img_path).convert("RGB"))

        if self.transform:
            augs = self.transform(image=image, bboxes=boxes, class_labels=class_ids)
            image = augs["image"]
            boxes = [list(map(float, b)) for b in augs["bboxes"]]
            class_ids = list(augs["class_labels"])

        bboxes = [b + [c] for b, c in zip(boxes, class_ids)]  # x, y, w, h, class

        # target per scale: [objectness, x, y, w, h, class]
        targets = [torch.zeros((self.num_anchors_per_scale, s, s, 6)) for s in self.grid_sizes]

        for box in bboxes:
            iou_anchors = iou(torch.tensor(box[2:4]), self.anchors, is_pred=False)
            anchor_indices = iou_anchors.argsort(descending=True, dim=0)
            x, y, width, height, class_label = box

            has_anchor = [False] * 3
            for anchor_idx in anchor_indices:
                scale_idx = int(anchor_idx // self.num_anchors_per_scale)
                anchor_on_scale = int(anchor_idx % self.num_anchors_per_scale)
                s = self.grid_sizes[scale_idx]
                # clamp so a box centred exactly on the border stays in the grid
                i, j = min(int(s * y), s - 1), min(int(s * x), s - 1)
                anchor_taken = targets[scale_idx][anchor_on_scale, i, j, 0]

                if not anchor_taken and not has_anchor[scale_idx]:
                    targets[scale_idx][anchor_on_scale, i, j, 0] = 1
                    x_cell, y_cell = s * x - j, s * y - i
                    width_cell, height_cell = width * s, height * s
                    targets[scale_idx][anchor_on_scale, i, j, 1:5] = torch.tensor(
                        [x_cell, y_cell, width_cell, height_cell])
                    targets[scale_idx][anchor_on_scale, i, j, 5] = int(class_label)
                    has_anchor[scale_idx] = True
                elif not anchor_taken and iou_anchors[anchor_idx] > self.ignore_iou_thresh:
                    targets[scale_idx][anchor_on_scale, i, j, 0] = -1

        gt = torch.tensor([[c] + b for b, c in zip(boxes, class_ids)], dtype=torch.float32).reshape(-1, 5)
        return image, tuple(targets), gt


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    targets = tuple(torch.stack([b[1][k] for b in batch]) for k in range(3))
    gts = [b[2] for b in batch]
    return images, targets, gts


def build_transforms(image_size):
    bbox_params = A.BboxParams(format="yolo", min_visibility=0.4,
                               label_fields=["class_labels"], clip=True)
    train_transform = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size,
                      border_mode=cv2.BORDER_CONSTANT),
        A.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255),
        ToTensorV2(),
    ], bbox_params=bbox_params)
    test_transform = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size,
                      border_mode=cv2.BORDER_CONSTANT),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255),
        ToTensorV2(),
    ], bbox_params=bbox_params)
    return train_transform, test_transform


def load_split(name, fraction, seed):
    df = pd.read_csv(DATA_ROOT / f"{name}.csv")
    n = max(1, int(round(len(df) * fraction)))
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_batch_norm=True, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=not use_batch_norm, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.1)
        self.use_batch_norm = use_batch_norm

    def forward(self, x):
        x = self.conv(x)
        if self.use_batch_norm:
            return self.activation(self.bn(x))
        return x


class ResidualBlock(nn.Module):
    def __init__(self, channels, use_residual=True, num_repeats=1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels // 2, kernel_size=1),
                nn.BatchNorm2d(channels // 2),
                nn.LeakyReLU(0.1),
                nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.LeakyReLU(0.1),
            )
            for _ in range(num_repeats)
        ])
        self.use_residual = use_residual
        self.num_repeats = num_repeats

    def forward(self, x):
        for layer in self.layers:
            x = layer(x) + x if self.use_residual else layer(x)
        return x


class ScalePrediction(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.pred = nn.Sequential(
            nn.Conv2d(in_channels, 2 * in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(2 * in_channels),
            nn.LeakyReLU(0.1),
            nn.Conv2d(2 * in_channels, (num_classes + 5) * 3, kernel_size=1),
        )
        self.num_classes = num_classes

    def forward(self, x):
        output = self.pred(x)
        output = output.view(x.size(0), 3, self.num_classes + 5, x.size(2), x.size(3))
        return output.permute(0, 1, 3, 4, 2)


class YOLOv3(nn.Module):
    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()
        self.num_classes = num_classes
        self.layers = nn.ModuleList([
            CNNBlock(in_channels, 32, kernel_size=3, stride=1, padding=1),
            CNNBlock(32, 64, kernel_size=3, stride=2, padding=1),
            ResidualBlock(64, num_repeats=1),
            CNNBlock(64, 128, kernel_size=3, stride=2, padding=1),
            ResidualBlock(128, num_repeats=2),
            CNNBlock(128, 256, kernel_size=3, stride=2, padding=1),
            ResidualBlock(256, num_repeats=8),
            CNNBlock(256, 512, kernel_size=3, stride=2, padding=1),
            ResidualBlock(512, num_repeats=8),
            CNNBlock(512, 1024, kernel_size=3, stride=2, padding=1),
            ResidualBlock(1024, num_repeats=4),
            CNNBlock(1024, 512, kernel_size=1, stride=1, padding=0),
            CNNBlock(512, 1024, kernel_size=3, stride=1, padding=1),
            ResidualBlock(1024, use_residual=False, num_repeats=1),
            CNNBlock(1024, 512, kernel_size=1, stride=1, padding=0),
            ScalePrediction(512, num_classes=num_classes),
            CNNBlock(512, 256, kernel_size=1, stride=1, padding=0),
            nn.Upsample(scale_factor=2),
            CNNBlock(768, 256, kernel_size=1, stride=1, padding=0),
            CNNBlock(256, 512, kernel_size=3, stride=1, padding=1),
            ResidualBlock(512, use_residual=False, num_repeats=1),
            CNNBlock(512, 256, kernel_size=1, stride=1, padding=0),
            ScalePrediction(256, num_classes=num_classes),
            CNNBlock(256, 128, kernel_size=1, stride=1, padding=0),
            nn.Upsample(scale_factor=2),
            CNNBlock(384, 128, kernel_size=1, stride=1, padding=0),
            CNNBlock(128, 256, kernel_size=3, stride=1, padding=1),
            ResidualBlock(256, use_residual=False, num_repeats=1),
            CNNBlock(256, 128, kernel_size=1, stride=1, padding=0),
            ScalePrediction(128, num_classes=num_classes),
        ])

    def forward(self, x):
        outputs = []
        route_connections = []
        for layer in self.layers:
            if isinstance(layer, ScalePrediction):
                outputs.append(layer(x))
                continue
            x = layer(x)
            if isinstance(layer, ResidualBlock) and layer.num_repeats == 8:
                route_connections.append(x)
            elif isinstance(layer, nn.Upsample):
                x = torch.cat([x, route_connections[-1]], dim=1)
                route_connections.pop()
        return outputs


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
class YOLOLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.cross_entropy = nn.CrossEntropyLoss()
        self.sigmoid = nn.Sigmoid()

    def forward(self, pred, target, anchors):
        pred = pred.float()
        obj = target[..., 0] == 1
        no_obj = target[..., 0] == 0

        no_object_loss = self.bce(pred[..., 0:1][no_obj], target[..., 0:1][no_obj])
        if not obj.any():  # no objects at this scale in the batch
            return no_object_loss

        anchors = anchors.reshape(1, 3, 1, 1, 2)
        box_preds = torch.cat([self.sigmoid(pred[..., 1:3]),
                               torch.exp(pred[..., 3:5]) * anchors], dim=-1)
        ious = iou(box_preds[obj], target[..., 1:5][obj]).detach()
        object_loss = self.mse(self.sigmoid(pred[..., 0:1][obj]), ious * target[..., 0:1][obj])

        # box loss: sigmoid(xy) vs cell offset, raw wh vs log(target / anchor)
        pred_xywh = torch.cat([self.sigmoid(pred[..., 1:3]), pred[..., 3:5]], dim=-1)
        target_xywh = torch.cat([target[..., 1:3],
                                 torch.log(1e-6 + target[..., 3:5] / anchors)], dim=-1)
        box_loss = self.mse(pred_xywh[obj], target_xywh[obj])

        class_loss = self.cross_entropy(pred[..., 5:][obj], target[..., 5][obj].long())

        return box_loss + object_loss + no_object_loss + class_loss


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def compute_loss(model, loss_fn, x, y, scaled_anchors):
    with torch.autocast(device_type=device, enabled=USE_AMP):
        outputs = model(x)
    loss = sum(loss_fn(outputs[k], y[k], scaled_anchors[k]) for k in range(3))
    return loss, outputs


def training_loop(loader, model, optimizer, loss_fn, scaler, scaled_anchors, epoch):
    model.train()
    progress_bar = tqdm(loader, leave=True, desc=f"Epoch {epoch}/{EPOCHS} [train]")
    losses = []
    for x, y, _ in progress_bar:
        x = x.to(device)
        y = [t.to(device) for t in y]
        loss, _ = compute_loss(model, loss_fn, x, y, scaled_anchors)
        losses.append(loss.item())

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        progress_bar.set_postfix(loss=f"{np.mean(losses):.4f}")
    return float(np.mean(losses))


def average_precision(recall, precision):
    """All-point interpolated AP (VOC 2010+ / COCO style)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def match_detections(preds, gts, iou_thr):
    """Per-detection TP flags at iou_thr. preds/gts are lists of tensors per image."""
    scores, tps, n_gt = [], [], 0
    for p, g in zip(preds, gts):
        n_gt += len(g)
        if len(p) == 0:
            continue
        order = p[:, 1].argsort(descending=True)
        p = p[order]
        scores.append(p[:, 1].numpy())
        tp = np.zeros(len(p), dtype=bool)
        if len(g):
            ious = iou_matrix(p[:, 2:6], g[:, 1:5])
            matched = np.zeros(len(g), dtype=bool)
            for d in range(len(p)):
                best = int(ious[d].argmax())
                if ious[d, best] >= iou_thr and not matched[best]:
                    matched[best] = True
                    tp[d] = True
        tps.append(tp)
    if not scores:
        return np.array([]), np.array([], dtype=bool), n_gt
    return np.concatenate(scores), np.concatenate(tps), n_gt


def detection_metrics(preds, gts, conf_threshold=CONF_THRESHOLD):
    """mAP@0.5, mAP@0.5:0.95, P/R/F1 at conf_threshold, mean IoU of TPs, PR curve."""
    out = {}
    aps = []
    pr_curve = None
    for thr in np.arange(0.5, 0.96, 0.05):
        scores, tp, n_gt = match_detections(preds, gts, thr)
        if len(scores) == 0 or n_gt == 0:
            aps.append(0.0)
            continue
        order = np.argsort(-scores)
        tp_s = tp[order]
        ctp = np.cumsum(tp_s)
        cfp = np.cumsum(~tp_s)
        rec = ctp / n_gt
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        aps.append(average_precision(rec, prec))
        if abs(thr - 0.5) < 1e-6:
            pr_curve = (rec, prec, scores[order])
    out["mAP@0.5"] = aps[0]
    out["mAP@0.75"] = aps[5]
    out["mAP@0.5:0.95"] = float(np.mean(aps))

    # Operating point at conf_threshold, IoU 0.5
    kept = [p[p[:, 1] >= conf_threshold] for p in preds]
    scores, tp, n_gt = match_detections(kept, gts, MAP_IOU_THRESHOLD)
    n_tp = int(tp.sum())
    n_fp = int(len(tp) - n_tp)
    precision = n_tp / max(n_tp + n_fp, 1)
    recall = n_tp / max(n_gt, 1)
    out.update({
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "TP": n_tp, "FP": n_fp, "FN": n_gt - n_tp, "num_gt": n_gt,
    })

    # Mean IoU of the top-scoring prediction with its best GT, per image with GT
    best_ious = []
    for p, g in zip(preds, gts):
        if len(g) == 0:
            continue
        if len(p) == 0:
            best_ious.append(0.0)
            continue
        top = p[p[:, 1].argmax()][None, 2:6]
        best_ious.append(float(iou_matrix(top, g[:, 1:5]).max()))
    out["mean_IoU_top_pred"] = float(np.mean(best_ious)) if best_ious else 0.0
    return out, pr_curve


@torch.no_grad()
def evaluate(loader, model, loss_fn, scaled_anchors, desc="val", keep_images=0):
    model.eval()
    losses, all_preds, all_gts, images = [], [], [], []
    for x, y, gts in tqdm(loader, leave=False, desc=desc):
        x = x.to(device)
        y = [t.to(device) for t in y]
        loss, outputs = compute_loss(model, loss_fn, x, y, scaled_anchors)
        losses.append(loss.item())
        preds = decode_predictions(outputs, scaled_anchors, conf_threshold=0.01,
                                   iou_threshold=NMS_IOU_THRESHOLD)
        all_preds.extend(preds)
        all_gts.extend(gts)
        if len(images) < keep_images:
            images.extend(x.cpu()[: keep_images - len(images)])
    metrics, pr_curve = detection_metrics(all_preds, all_gts)
    metrics["loss"] = float(np.mean(losses))
    return metrics, pr_curve, all_preds, all_gts, images


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #
def draw_boxes(ax, boxes, w, h, color, label_fn, linestyle="-"):
    for box in boxes:
        bx, by, bw, bh = [float(v) for v in box[-4:]]
        rect = patches.Rectangle(((bx - bw / 2) * w, (by - bh / 2) * h), bw * w, bh * h,
                                 linewidth=2, edgecolor=color, facecolor="none",
                                 linestyle=linestyle)
        ax.add_patch(rect)
        ax.text((bx - bw / 2) * w, (by - bh / 2) * h, label_fn(box), color="white",
                fontsize=7, verticalalignment="bottom",
                bbox={"color": color, "pad": 1, "alpha": 0.8})


def plot_test_predictions(images, preds, gts, out_dir, per_fig=16, cols=4):
    """Green dashed = ground truth, red = prediction (score >= CONF_THRESHOLD)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f0 in range(0, len(images), per_fig):
        chunk = range(f0, min(f0 + per_fig, len(images)))
        rows = int(np.ceil(len(chunk) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, i in zip(axes, chunk):
            img = images[i].permute(1, 2, 0).numpy()
            h, w = img.shape[:2]
            ax.imshow(img)
            draw_boxes(ax, gts[i], w, h, "lime", lambda b: "GT", linestyle="--")
            p = preds[i][preds[i][:, 1] >= CONF_THRESHOLD] if len(preds[i]) else preds[i]
            if len(p) == 0 and len(preds[i]):  # show the best guess even if below threshold
                p = preds[i][:1]
                color = "orange"
            else:
                color = "red"
            draw_boxes(ax, p, w, h, color,
                       lambda b: f"{class_labels[int(b[0])]} {float(b[1]):.2f}")
            n_gt = len(gts[i])
            best = float(iou_matrix(p[:, 2:6], gts[i][:, 1:5]).max()) if len(p) and n_gt else 0.0
            ax.set_title(f"test #{i}  IoU={best:.2f}", fontsize=9)
        fig.suptitle("Test set: GT (green, dashed) vs prediction (red; orange = best guess "
                     f"below conf {CONF_THRESHOLD})", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / f"test_predictions_{f0 // per_fig + 1}.png", dpi=110)
        plt.close(fig)


def plot_history(history, out_dir):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(ep, [h["train_loss"] for h in history], "o-", label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], "o-", label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    for k in ["mAP@0.5", "mAP@0.5:0.95"]:
        axes[1].plot(ep, [h[f"val_{k}"] for h in history], "o-", label=k)
    axes[1].set_title("Validation mAP"); axes[1].set_xlabel("epoch"); axes[1].legend()
    axes[1].set_ylim(0, 1)
    for k in ["precision", "recall", "f1"]:
        axes[2].plot(ep, [h[f"val_{k}"] for h in history], "o-", label=k)
    axes[2].set_title(f"Validation P/R/F1 @ conf {CONF_THRESHOLD}, IoU 0.5")
    axes[2].set_xlabel("epoch"); axes[2].legend(); axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120)
    plt.close(fig)


def plot_test_summary(metrics, pr_curve, preds, gts, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    if pr_curve is not None:
        rec, prec, _ = pr_curve
        axes[0].plot(rec, prec)
        axes[0].fill_between(rec, prec, alpha=0.2)
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("recall"); axes[0].set_ylabel("precision")
    axes[0].set_title(f"Test PR curve @ IoU 0.5 (AP={metrics['mAP@0.5']:.3f})")

    ious = []
    for p, g in zip(preds, gts):
        if len(g) and len(p):
            ious.append(float(iou_matrix(p[p[:, 1].argmax()][None, 2:6], g[:, 1:5]).max()))
        elif len(g):
            ious.append(0.0)
    axes[1].hist(ious, bins=20, range=(0, 1), color="tab:blue", edgecolor="white")
    axes[1].axvline(0.5, color="red", linestyle="--", label="IoU 0.5")
    axes[1].set_title(f"IoU of top prediction vs GT (mean {np.mean(ious) if ious else 0:.3f})")
    axes[1].set_xlabel("IoU"); axes[1].legend()

    names = ["mAP@0.5", "mAP@0.75", "mAP@0.5:0.95", "precision", "recall", "f1",
             "mean_IoU_top_pred"]
    vals = [metrics[n] for n in names]
    bars = axes[2].barh(names, vals, color="tab:green")
    for b, v in zip(bars, vals):
        axes[2].text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center")
    axes[2].set_xlim(0, 1.1); axes[2].invert_yaxis()
    axes[2].set_title(f"Test metrics (TP={metrics['TP']}, FP={metrics['FP']}, FN={metrics['FN']})")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "test_metrics.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    seed_everything(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Device: {device}  image_size: {IMAGE_SIZE}  grids: {GRID_SIZES}")

    train_transform, test_transform = build_transforms(IMAGE_SIZE)
    splits = {name: load_split(name, SUBSET_FRACTION, SEED) for name in ["train", "val", "test"]}
    for name, df in splits.items():
        print(f"{name}: {len(df)} images ({SUBSET_FRACTION:.0%} subset)")

    def make_loader(name, transform, shuffle):
        ds = Dataset(splits[name], DATA_ROOT, anchors=ANCHORS, image_size=IMAGE_SIZE,
                     grid_sizes=GRID_SIZES, num_classes=NUM_CLASSES, transform=transform)
        return torch.utils.data.DataLoader(
            ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
            pin_memory=device == "cuda", collate_fn=collate_fn,
            persistent_workers=NUM_WORKERS > 0)

    train_loader = make_loader("train", train_transform, True)
    val_loader = make_loader("val", test_transform, False)
    test_loader = make_loader("test", test_transform, False)

    model = YOLOv3(num_classes=NUM_CLASSES).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LEARNING_RATE / 20)
    loss_fn = YOLOLoss()
    scaler = torch.amp.GradScaler(device, enabled=USE_AMP)

    # anchors in grid-cell units for each scale
    scaled_anchors = (
        torch.tensor(ANCHORS) * torch.tensor(GRID_SIZES).unsqueeze(1).unsqueeze(1).repeat(1, 3, 2)
    ).to(device)

    history, best_map = [], -1.0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss = training_loop(train_loader, model, optimizer, loss_fn, scaler,
                                   scaled_anchors, epoch)
        scheduler.step()
        val_metrics, _, _, _, _ = evaluate(val_loader, model, loss_fn, scaled_anchors)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_metrics["loss"],
               **{f"val_{k}": v for k, v in val_metrics.items() if k != "loss"},
               "time_s": time.time() - t0}
        history.append(row)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
              f"mAP@0.5={val_metrics['mAP@0.5']:.4f} mAP@0.5:0.95={val_metrics['mAP@0.5:0.95']:.4f} "
              f"P={val_metrics['precision']:.3f} R={val_metrics['recall']:.3f} "
              f"({row['time_s']:.0f}s)")

        save_checkpoint(model, optimizer, OUT_DIR / "last.pth.tar")
        if val_metrics["mAP@0.5"] > best_map:
            best_map = val_metrics["mAP@0.5"]
            save_checkpoint(model, optimizer, OUT_DIR / "best.pth.tar")
        pd.DataFrame(history).to_csv(OUT_DIR / "history.csv", index=False)
        plot_history(history, OUT_DIR)

    # ---- Test with the best checkpoint ----
    load_checkpoint(OUT_DIR / "best.pth.tar", model)
    test_metrics, pr_curve, preds, gts, images = evaluate(
        test_loader, model, loss_fn, scaled_anchors, desc="test", keep_images=NUM_VIS_IMAGES)
    print("\nTest metrics (best val checkpoint):")
    for k, v in test_metrics.items():
        print(f"  {k:>18}: {v:.4f}" if isinstance(v, float) else f"  {k:>18}: {v}")
    with open(OUT_DIR / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    plot_test_summary(test_metrics, pr_curve, preds, gts, OUT_DIR)
    plot_test_predictions(images, preds[: len(images)], gts[: len(images)], OUT_DIR)
    print(f"\nSaved plots, metrics and checkpoints to {OUT_DIR}")


if __name__ == "__main__":
    main()
