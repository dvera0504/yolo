"""Train a small, from-scratch grid object detector on YOLO-format labels.

Data is read from manifest CSVs (``<root>/<split>.csv`` with ``image_path,label_path``)
that ``prepare_dataset.py`` creates; they are generated automatically if missing.
"""
from __future__ import annotations

# --- Dependencies -----------------------------------------------------------------
# Install anything missing into the current interpreter before importing it.
import importlib.util
import subprocess
import sys

REQUIRED_PACKAGES = {"torch": "torch>=2.0", "PIL": "Pillow>=10.0", "numpy": "numpy>=1.26", "tqdm": "tqdm>=4.66"}
_missing = [spec for module, spec in REQUIRED_PACKAGES.items() if importlib.util.find_spec(module) is None]
if _missing:
    print(f"Installing missing packages: {', '.join(_missing)}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", *_missing])
# -----------------------------------------------------------------------------------

import csv
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from prepare_dataset import prepare


PROJECT_ROOT = Path(__file__).parent
DATASET_ROOTS = {"asteroid": PROJECT_ROOT / "asteroid", "coco8": PROJECT_ROOT / "archive(1)" / "coco8"}
NUM_CLASSES = {"asteroid": 1, "coco8": 80}
IMAGE_SIZE = 64
GRID = 4
EPOCHS = 40
# Most detections each image may keep. Every asteroid image contains exactly one object.
MAX_DETECTIONS = {"asteroid": 1, "coco8": 10}
SEED = 7


class DetectionDataset(Dataset):
    def __init__(self, split: str, dataset: str, image_size: int, grid: int):
        self.split, self.dataset = split, dataset
        self.image_size, self.grid = image_size, grid
        self.num_classes = NUM_CLASSES[dataset]
        root = DATASET_ROOTS[dataset]
        manifest = root / f"{split}.csv"
        if not manifest.exists():
            prepare(root, splits=(split,))
        self.images, self.annotations = [], {}
        with manifest.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path, label_path = root / row["image_path"], root / row["label_path"]
                entries = []
                if label_path.exists():  # a missing label file means "no objects"
                    for line in label_path.read_text().splitlines():
                        if line.strip():
                            cls, cx, cy, bw, bh = map(float, line.split()[:5])
                            entries.append((int(cls), cx, cy, bw, bh))
                self.annotations[path] = entries
                self.images.append(path)
        if not self.images:
            raise FileNotFoundError(f"No {dataset} images listed in {manifest}")
        # Decode and downsample once, then cache to disk so later runs skip JPEG decoding.
        cache_file = root / ".cache" / f"{split}_{image_size}px_{len(self.images)}.npy"
        if cache_file.exists():
            resized_images = list(np.load(cache_file))
        else:
            def load_pixels(path):
                with Image.open(path) as source:
                    return np.asarray(source.convert("RGB").resize((image_size, image_size)), dtype=np.uint8).copy()
            with ThreadPoolExecutor(max_workers=8) as pool:
                resized_images = list(tqdm(pool.map(load_pixels, self.images), total=len(self.images),
                                           desc=f"Decoding {dataset}/{split}", unit="image"))
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, np.stack(resized_images))
        self.pixel_cache, self.target_cache = [], []
        for path, pixels in zip(self.images, resized_images):
            self.pixel_cache.append(torch.from_numpy(pixels).permute(2, 0, 1))
            target = torch.zeros(grid, grid, 5 + self.num_classes, dtype=torch.float32)
            for cls, cx, cy, bw, bh in self.annotations[path]:
                gx, gy = min(int(cx * grid), grid - 1), min(int(cy * grid), grid - 1)
                target[gy, gx, 0] = 1.0
                target[gy, gx, 1:5] = torch.tensor([cx, cy, bw, bh])
                target[gy, gx, 5 + cls] = 1.0
            self.target_cache.append(target)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.pixel_cache[index], self.target_cache[index], self.images[index].name


class TinyGridDetector(nn.Module):
    """A small convolutional network producing one box per grid cell."""
    def __init__(self, num_classes: int, grid: int):
        super().__init__()
        self.num_classes, self.grid = num_classes, grid
        layers = []
        # Kept compact so the full asteroid split trains on CPU in a few minutes.
        channels = [3, 16, 32, 64, 64]
        for cin, cout in zip(channels[:-1], channels[1:]):
            layers.extend([nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                           nn.BatchNorm2d(cout), nn.LeakyReLU(0.1, inplace=True),
                           nn.MaxPool2d(2)])
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels[-1], 5 + num_classes, 1)

    def forward(self, x):
        raw = self.head(self.backbone(x))
        raw = nn.functional.adaptive_avg_pool2d(raw, (self.grid, self.grid)).permute(0, 2, 3, 1)
        return torch.cat([raw[..., :1], raw[..., 1:5].sigmoid(), raw[..., 5:]], dim=-1)


def detection_loss(pred, target):
    obj = target[..., 0]
    pos = obj.bool()
    obj_loss = nn.functional.binary_cross_entropy_with_logits(pred[..., 0], obj, pos_weight=torch.tensor(8.0, device=pred.device))
    if pos.any():
        box_loss = nn.functional.smooth_l1_loss(pred[..., 1:5][pos], target[..., 1:5][pos])
        cls_loss = nn.functional.binary_cross_entropy_with_logits(pred[..., 5:][pos], target[..., 5:][pos])
    else:
        box_loss = pred[..., 1:5].sum() * 0
        cls_loss = pred[..., 5:].sum() * 0
    return obj_loss + 5.0 * box_loss + cls_loss, (obj_loss, box_loss, cls_loss)


def box_iou(a, b):
    # boxes are normalized center-x, center-y, width, height
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    inter = max(0.0, min(ax2, bx2)-max(ax1, bx1)) * max(0.0, min(ay2, by2)-max(ay1, by1))
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.50, iou_threshold=0.50, max_detections=10):
    model.eval()
    tp = fp = fn = 0
    ious = []
    for images, targets, _ in loader:
        pred = model(images.to(device).float().div_(255.0)).cpu()
        for p, t in zip(pred, targets):
            gt = []
            for y, x in t[..., 0].nonzero().tolist():
                cls = int(t[y, x, 5:].argmax())
                gt.append((cls, t[y, x, 1:5].tolist()))
            candidates = []
            scores = p[..., 0].sigmoid().unsqueeze(-1) * p[..., 5:].sigmoid()
            vals, classes = scores.reshape(-1).topk(min(100, scores.numel()))
            for score, flat in zip(vals.tolist(), classes.tolist()):
                # scores flattened cell-major/class-minor
                cell, cls = divmod(flat, model.num_classes)
                y, x = divmod(cell, model.grid)
                if score < threshold:
                    break
                box = p[y, x, 1:5].tolist()
                # suppress duplicates by class and IoU
                if any(c == cls and box_iou(box, prev) > 0.5 for _, c, prev in candidates):
                    continue
                candidates.append((score, cls, box))
                if len(candidates) >= max_detections:
                    break
            matched = set()
            for _, cls, box in candidates:
                best = (-1.0, -1)
                for gi, (gcls, gbox) in enumerate(gt):
                    if gi not in matched and cls == gcls:
                        iou = box_iou(box, gbox)
                        if iou > best[0]:
                            best = (iou, gi)
                if best[0] >= iou_threshold:
                    tp += 1
                    matched.add(best[1])
                    ious.append(best[0])
                else:
                    fp += 1
            fn += len(gt) - len(matched)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision@0.5": precision, "recall@0.5": recall, "f1@0.5": f1,
            "mean_iou_matched": sum(ious) / len(ious) if ious else 0.0,
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "confidence_threshold": threshold, "max_detections": max_detections}


@torch.no_grad()
def save_prediction_images(model, dataset, device, output_dir, threshold=0.50, max_predictions=10, count=24):
    """Save original-size images with ground truth (green) and predicted (red) boxes.

    Predictions above ``threshold`` are drawn solid; if none pass, the single best guess
    is drawn in orange so every image shows what the model predicted.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    indices = random.Random(SEED).sample(range(len(dataset)), min(len(dataset), count))
    for index in indices:
        image_tensor, target, filename = dataset[index]
        image = Image.open(dataset.images[index]).convert("RGB")
        width, height = image.size
        line = max(2, width // 300)
        draw = ImageDraw.Draw(image)

        def to_pixels(box):
            cx, cy, bw, bh = box
            return ((cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height)

        for y, x in target[..., 0].nonzero().tolist():
            cls = int(target[y, x, 5:].argmax())
            coords = to_pixels(target[y, x, 1:5].tolist())
            draw.rectangle(coords, outline="lime", width=line)
            draw.text((coords[0] + 4, max(0, coords[1] - 14)), f"GT class {cls}", fill="lime")

        pred = model(image_tensor.unsqueeze(0).to(device).float().div_(255.0))[0].cpu()
        class_conf, class_id = pred[..., 5:].sigmoid().max(dim=-1)
        scores = pred[..., 0].sigmoid() * class_conf
        kept = []
        for flat in scores.flatten().argsort(descending=True).tolist():
            y, x = divmod(flat, model.grid)
            score, cls, box = float(scores[y, x]), int(class_id[y, x]), pred[y, x, 1:5].tolist()
            below = score < threshold
            if below and kept:
                break
            if any(c == cls and box_iou(box, b) > 0.5 for c, b, _ in kept):
                continue
            kept.append((cls, box, score))
            colour = "orange" if below else "red"
            coords = to_pixels(box)
            draw.rectangle(coords, outline=colour, width=line)
            label = f"Pred class {cls} {score:.2f}" + (" (below threshold)" if below else "")
            draw.text((coords[0] + 4, min(height - 14, coords[3] + 2)), label, fill=colour)
            if below or len(kept) >= max_predictions:
                break
        draw.rectangle((0, 0, 330, 22), fill="black")
        draw.text((6, 5), f"green = ground truth   red = prediction (conf >= {threshold:.2f})", fill="white")
        image.save(output_dir / filename)


def main():
    parser = argparse.ArgumentParser(description="Train a small object detector from scratch.")
    parser.add_argument("--dataset", choices=("asteroid", "coco8"), default="asteroid")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--grid", type=int, default=GRID)
    parser.add_argument("--preview-count", type=int, default=24)
    parser.add_argument("--max-detections", type=int, default=None,
                        help="Boxes kept per image (default: 1 for asteroid, 10 for coco8)")
    args = parser.parse_args()
    max_det = args.max_detections or MAX_DETECTIONS[args.dataset]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = DetectionDataset("train", args.dataset, args.image_size, args.grid)
    val_ds = DetectionDataset("val", args.dataset, args.image_size, args.grid)
    test_ds = None
    if (DATASET_ROOTS[args.dataset] / "images" / "test").is_dir():
        test_ds = DetectionDataset("test", args.dataset, args.image_size, args.grid)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = TinyGridDetector(train_ds.num_classes, args.grid).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Cosine decay smooths out the epoch-to-epoch swings in validation F1 late in training.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    best_f1, best_state, best_epoch = -1.0, None, 0
    history = []
    started = time.time()
    progress = tqdm(range(1, args.epochs + 1), desc="Training", unit="epoch")
    for epoch in progress:
        model.train()
        total = 0.0
        batch_progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch", leave=False)
        for images, targets, _ in batch_progress:
            images = images.to(device).float().div_(255.0)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = detection_loss(model(images), targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
            batch_progress.set_postfix(loss=f"{total / (batch_progress.n + 1):.4f}")
        row = {"epoch": epoch, "train_loss": total / len(train_loader)}
        row.update(evaluate(model, val_loader, device, max_detections=max_det))
        history.append(row)
        if row["f1@0.5"] > best_f1:  # keep the weights with the best validation F1
            best_f1, best_epoch = row["f1@0.5"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:02d}/{args.epochs} loss={row['train_loss']:.4f} "
              f"P={row['precision@0.5']:.3f} R={row['recall@0.5']:.3f} "
              f"F1={row['f1@0.5']:.3f} mIoU={row['mean_iou_matched']:.3f}", flush=True)
        progress.set_postfix(loss=f"{row['train_loss']:.4f}", val_f1=f"{row['f1@0.5']:.3f}")
    model.load_state_dict(best_state)
    print(f"Using weights from epoch {best_epoch} (best validation F1 {best_f1:.3f})", flush=True)
    run_dir = PROJECT_ROOT / "runs" / args.dataset
    run_dir.mkdir(parents=True, exist_ok=True)
    output_dir = PROJECT_ROOT / "outputs" / args.dataset
    test_metrics = None
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        test_metrics = evaluate(model, test_loader, device, max_detections=max_det)
        print("test: " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in test_metrics.items()), flush=True)
    for name, ds in (("val", val_ds), ("test", test_ds)):
        if ds is not None:
            save_prediction_images(model, ds, device, output_dir / f"{name}_predictions",
                                   max_predictions=max_det, count=args.preview_count)
    torch.save({"model_state_dict": model.cpu().state_dict(), "image_size": args.image_size,
                "grid": args.grid, "num_classes": train_ds.num_classes, "seed": SEED,
                "epoch": best_epoch, "max_detections": max_det}, run_dir / "detector.pt")
    with (run_dir / "training_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary = {"dataset": args.dataset, "device": str(device), "epochs": args.epochs, "batch_size": args.batch_size,
               "image_size": args.image_size, "grid": args.grid, "train_images": len(train_ds),
               "validation_images": len(val_ds), "training_seconds": round(time.time()-started, 2),
               "initial": history[0], "final": history[-1],
               "best_validation_f1": best_f1, "best_epoch": best_epoch, "max_detections": max_det,
               "test_images": len(test_ds) if test_ds is not None else 0, "test": test_metrics,
               "prediction_images": str(output_dir),
               "notes": "Single class: asteroid. Validation contains 4,853 labeled images." if args.dataset == "asteroid" else
                        "Metrics are on four validation images only; this is a pipeline sanity check, not a reliable estimate of generalization."}
    Path(run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved model, metrics and summary in {run_dir}; prediction images in {output_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
