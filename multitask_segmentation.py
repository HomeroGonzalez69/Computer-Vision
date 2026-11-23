#!/usr/bin/env python3
"""Train/infer a shared-backbone model with saliency and named-instance outputs.

The saliency branch is trained with DUTS binary salient-object masks. The instance
branch is a COCO-pretrained Mask R-CNN and is fine-tuned with COCO instance masks
and category IDs. Both branches share the ResNet-50-FPN backbone.

Dependencies (install in a Python environment with a compatible PyTorch/torchvision):
    pip install torch torchvision pillow numpy pycocotools

Example DUTS-TR layout:
    DUTS-TR/DUTS-TR-Image/*
    DUTS-TR/DUTS-TR-Mask/*

Example training:
    python multitask_segmentation.py train \
        --duts-root /data/DUTS/DUTS-TR \
        --coco-images /data/coco/train2017 \
        --coco-annotations /data/coco/annotations/instances_train2017.json \
        --output checkpoints/multitask.pt --duts-epochs 10 --coco-epochs 1

Example inference:
    python multitask_segmentation.py predict image.jpg \
        --checkpoint checkpoints/multitask.pt --output predictions/image

The DUTS authors state that their ground-truth annotations are all rights reserved.
Check source dataset terms before using or redistributing data or derived weights.
COCO images and annotations also have separate terms; see https://cocodataset.org/.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn


class SaliencyHead(nn.Module):
    """Decode stride-4 FPN features into one full-resolution foreground logit map."""

    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 128, 3, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, feature: Tensor, output_size: tuple[int, int]) -> Tensor:
        logits = self.layers(feature)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class MultiTaskSegmenter(nn.Module):
    """Shared ResNet-FPN; a DUTS saliency head plus a COCO Mask R-CNN head."""

    def __init__(self, pretrained_coco: bool = True) -> None:
        super().__init__()
        if pretrained_coco:
            self.detector = maskrcnn_resnet50_fpn(
                weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT,
                weights_backbone=None,
            )
        else:
            self.detector = maskrcnn_resnet50_fpn(
                weights=None, weights_backbone=None, num_classes=91,
            )
        self.saliency_head = SaliencyHead()

    def forward_saliency(self, images: list[Tensor]) -> Tensor:
        """Return Bx1xHxW logits for same-sized float RGB tensors in [0, 1]."""
        if not images:
            raise ValueError("forward_saliency requires at least one image")
        batch = torch.stack([
            self.detector.transform.normalize(image) for image in images
        ])
        features = self.detector.backbone(batch)
        return self.saliency_head(features["0"], (batch.shape[-2], batch.shape[-1]))


def pil_rgb_tensor(image: Image.Image) -> Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def resize_pair(image: Image.Image, mask: Image.Image, short_side: int = 512,
                max_side: int = 768) -> tuple[Tensor, Tensor]:
    w, h = image.size
    scale = min(short_side / min(w, h), max_side / max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    image = image.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    mask = mask.convert("L").resize((nw, nh), Image.Resampling.NEAREST)
    image_t = pil_rgb_tensor(image)
    mask_t = torch.from_numpy((np.asarray(mask) >= 128).astype(np.float32)).unsqueeze(0)
    return image_t, mask_t


class DUTSDataset(Dataset):
    """Read DUTS-TR image/mask pairs, matching by filename stem."""

    def __init__(self, root: Path) -> None:
        root = root.expanduser().resolve()
        image_dir = root / "DUTS-TR-Image"
        mask_dir = root / "DUTS-TR-Mask"
        if not image_dir.is_dir() or not mask_dir.is_dir():
            candidates = [p for p in root.rglob("DUTS-TR-Image") if p.is_dir()]
            candidates = [p for p in candidates if "TE" not in str(p).upper()]
            if not candidates:
                raise FileNotFoundError(
                    f"Could not find DUTS-TR-Image and DUTS-TR-Mask under {root}"
                )
            image_dir = candidates[0]
            mask_dir = image_dir.parent / "DUTS-TR-Mask"
        mask_by_stem = {p.stem: p for p in mask_dir.iterdir() if p.is_file()}
        self.pairs = [
            (p, mask_by_stem[p.stem])
            for p in image_dir.iterdir()
            if p.is_file() and p.stem in mask_by_stem
        ]
        if not self.pairs:
            raise RuntimeError(f"No matching image/mask pairs found in {image_dir}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            return resize_pair(image, mask)


def collate_duts(batch: list[tuple[Tensor, Tensor]]) -> tuple[list[Tensor], Tensor]:
    images, masks = zip(*batch)
    height = math.ceil(max(x.shape[-2] for x in images) / 32) * 32
    width = math.ceil(max(x.shape[-1] for x in images) / 32) * 32
    image_batch = images[0].new_zeros((len(images), 3, height, width))
    mask_batch = images[0].new_zeros((len(images), 1, height, width))
    padded_images: list[Tensor] = []
    for i, (image, mask) in enumerate(zip(images, masks)):
        h, w = image.shape[-2:]
        image_batch[i, :, :h, :w] = image
        mask_batch[i, :, :h, :w] = mask
        padded_images.append(image_batch[i])
    return padded_images, mask_batch


class COCODetectionDataset(Dataset):
    """Convert COCO polygon/RLE annotations into torchvision Mask R-CNN targets."""

    def __init__(self, image_dir: Path, annotations_file: Path) -> None:
        try:
            from pycocotools.coco import COCO
            from pycocotools import mask as mask_utils
        except ImportError as exc:
            raise RuntimeError("COCO training requires pycocotools: pip install pycocotools") from exc
        self.api = COCO(str(annotations_file))
        self.mask_utils = mask_utils
        self.image_dir = image_dir.expanduser().resolve()
        self.ids = sorted(self.api.getImgIds())
        cats = self.api.loadCats(self.api.getCatIds())
        # torchvision's COCO-pretrained Mask R-CNN uses original COCO category IDs.
        self.category_names = {int(c["id"]): c["name"] for c in cats}
        if self.category_names and max(self.category_names) > 90:
            raise ValueError("Expected standard COCO category IDs (maximum 90)")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        image_id = self.ids[index]
        info = self.api.loadImgs([image_id])[0]
        image_path = self.image_dir / info["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        w, h = image.size
        boxes, labels, masks, areas, crowd = [], [], [], [], []
        annotations = self.api.loadAnns(self.api.getAnnIds(imgIds=[image_id]))
        for ann in annotations:
            if ann.get("iscrowd", 0):
                continue
            x, y, bw, bh = ann["bbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            seg = ann.get("segmentation")
            if not seg:
                continue
            try:
                if isinstance(seg, list):
                    rles = self.mask_utils.frPyObjects(seg, h, w)
                    rle = self.mask_utils.merge(rles)
                else:
                    rle = seg
                decoded = self.mask_utils.decode(rle)
                if decoded.ndim == 3:
                    decoded = np.any(decoded, axis=2)
            except Exception:
                continue
            if not np.any(decoded):
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(int(ann["category_id"]))
            masks.append(decoded.astype(np.uint8))
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
            crowd.append(0)
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.as_tensor(np.stack(masks) if masks else np.zeros((0, h, w), np.uint8), dtype=torch.uint8),
            "image_id": torch.tensor([image_id]),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(crowd, dtype=torch.int64),
        }
        return pil_rgb_tensor(image), target


def collate_coco(batch: list[tuple[Tensor, dict[str, Tensor]]]) -> tuple[list[Tensor], list[dict[str, Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def saliency_loss(logits: Tensor, masks: Tensor) -> Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * masks).sum(dims)
    denom = probs.sum(dims) + masks.sum(dims)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denom + 1.0)).mean()
    return bce + dice


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path: Path, model: MultiTaskSegmenter,
                    category_names: dict[int, str], epoch: int, phase: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "category_names": category_names,
        "epoch": epoch,
        "phase": phase,
    }, path)


@torch.inference_mode()
def evaluate_saliency(model: MultiTaskSegmenter, loader: DataLoader,
                      device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_total = 0.0
    intersection = 0.0
    union = 0.0
    for images, masks in loader:
        images = [im.to(device) for im in images]
        masks = masks.to(device)
        logits = model.forward_saliency(images)
        loss_total += float(saliency_loss(logits, masks))
        predicted = torch.sigmoid(logits) >= 0.5
        truth = masks >= 0.5
        intersection += float((predicted & truth).sum())
        union += float((predicted | truth).sum())
    return loss_total / max(1, len(loader)), intersection / max(1.0, union)


def train(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    duts = DUTSDataset(args.duts_root)
    coco = COCODetectionDataset(args.coco_images, args.coco_annotations)
    validation_size = max(1, round(len(duts) * args.val_fraction))
    training_size = len(duts) - validation_size
    if training_size < 1:
        raise ValueError("DUTS training set needs at least two matched image/mask pairs")
    if args.duts_replay_interval < 1:
        raise ValueError("--duts-replay-interval must be at least 1")
    duts_train, duts_val = torch.utils.data.random_split(
        duts, [training_size, validation_size],
        generator=torch.Generator().manual_seed(42),
    )
    duts_loader = DataLoader(
        duts_train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        collate_fn=collate_duts, pin_memory=device.type == "cuda",
    )
    duts_val_loader = DataLoader(
        duts_val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=collate_duts, pin_memory=device.type == "cuda",
    )
    coco_loader = DataLoader(
        coco, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        collate_fn=collate_coco, pin_memory=device.type == "cuda",
    )

    model = MultiTaskSegmenter(pretrained_coco=args.resume is None).to(device)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    output = Path(args.output).expanduser()
    global_epoch = 0

    # Stage 1: DUTS supervision updates the shared backbone and binary saliency head.
    for epoch in range(args.duts_epochs):
        model.train()
        running = 0.0
        for images, masks in duts_loader:
            images = [im.to(device) for im in images]
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_saliency(images)
            loss = saliency_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        global_epoch += 1
        val_loss, val_iou = evaluate_saliency(model, duts_val_loader, device)
        print(f"DUTS epoch {epoch + 1}/{args.duts_epochs}: "
              f"train_loss={running / max(1, len(duts_loader)):.4f} "
              f"val_loss={val_loss:.4f} val_IoU={val_iou:.4f}")
        save_checkpoint(output, model, coco.category_names, global_epoch, "duts")

    # Stage 2: COCO labels update the shared backbone and named instance-segmentation head.
    for epoch in range(args.coco_epochs):
        model.train()
        running = 0.0
        replay_iter = iter(duts_loader)
        for batch_index, (images, targets) in enumerate(coco_loader):
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            losses = model.detector(images, targets)
            loss = sum(losses.values())
            # Replay DUTS examples during COCO fine-tuning so the shared backbone
            # keeps serving the salient-foreground head instead of forgetting it.
            if (batch_index % args.duts_replay_interval) == 0:
                try:
                    saliency_images, saliency_masks = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(duts_loader)
                    saliency_images, saliency_masks = next(replay_iter)
                saliency_images = [im.to(device) for im in saliency_images]
                saliency_masks = saliency_masks.to(device)
                saliency_logits = model.forward_saliency(saliency_images)
                loss = loss + args.duts_replay_weight * saliency_loss(saliency_logits, saliency_masks)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        global_epoch += 1
        val_loss, val_iou = evaluate_saliency(model, duts_val_loader, device)
        print(f"COCO epoch {epoch + 1}/{args.coco_epochs}: "
              f"instance_plus_replay_loss={running / max(1, len(coco_loader)):.4f} "
              f"DUTS_val_loss={val_loss:.4f} DUTS_val_IoU={val_iou:.4f}")
        save_checkpoint(output, model, coco.category_names, global_epoch, "coco")
    print(f"Saved checkpoint: {output.resolve()}")


def resized_for_saliency(image: Image.Image, short_side: int = 512,
                         max_side: int = 768) -> Tensor:
    w, h = image.size
    scale = min(short_side / min(w, h), max_side / max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    tensor = pil_rgb_tensor(image.resize((nw, nh), Image.Resampling.BILINEAR))
    padded_h, padded_w = math.ceil(nh / 32) * 32, math.ceil(nw / 32) * 32
    padded = tensor.new_zeros((3, padded_h, padded_w))
    padded[:, :nh, :nw] = tensor
    return padded


@torch.inference_mode()
def predict(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = MultiTaskSegmenter(pretrained_coco=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    names = {int(k): v for k, v in checkpoint.get("category_names", {}).items()}
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    original_tensor = pil_rgb_tensor(image).to(device)
    saliency_input = resized_for_saliency(image).to(device)
    logits = model.forward_saliency([saliency_input])[0, 0]
    prob = torch.sigmoid(logits)
    h, w = image.height, image.width
    prob = F.interpolate(prob[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    probability_u8 = (prob.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    binary_u8 = (probability_u8 >= int(args.saliency_threshold * 255)).astype(np.uint8) * 255
    Image.fromarray(probability_u8).save(output / "saliency_probability.png")
    Image.fromarray(binary_u8).save(output / "salient_object_mask.png")

    detections = model.detector([original_tensor])[0]
    instance_dir = output / "instances"
    instance_dir.mkdir(exist_ok=True)
    results: list[dict[str, Any]] = []
    keep = torch.where(detections["scores"].cpu() >= args.score_threshold)[0]
    for output_index, i in enumerate(keep.tolist()):
        category_id = int(detections["labels"][i].cpu())
        label = names.get(category_id, f"category_{category_id}")
        safe_label = "".join(ch.lower() if ch.isalnum() else "_" for ch in label).strip("_")
        mask = (detections["masks"][i, 0].cpu().numpy() >= 0.5).astype(np.uint8) * 255
        mask_name = f"{output_index:03d}_{safe_label or 'object'}.png"
        Image.fromarray(mask).save(instance_dir / mask_name)
        results.append({
            "category_id": category_id,
            "label": label,
            "score": float(detections["scores"][i].cpu()),
            "box_xyxy": [float(v) for v in detections["boxes"][i].cpu().tolist()],
            "mask": f"instances/{mask_name}",
        })
    (output / "instances.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved salient_object_mask.png and {len(results)} named instance masks to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train sequentially on DUTS and COCO")
    train_parser.add_argument("--duts-root", type=Path, required=True)
    train_parser.add_argument("--coco-images", type=Path, required=True)
    train_parser.add_argument("--coco-annotations", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--resume", type=Path)
    train_parser.add_argument("--duts-epochs", type=int, default=10)
    train_parser.add_argument("--coco-epochs", type=int, default=1)
    train_parser.add_argument("--val-fraction", type=float, default=0.1,
                              help="DUTS-TR fraction held out for validation")
    train_parser.add_argument("--duts-replay-interval", type=int, default=4,
                              help="apply a DUTS replay loss every N COCO batches")
    train_parser.add_argument("--duts-replay-weight", type=float, default=0.5)
    train_parser.add_argument("--batch-size", type=int, default=2)
    train_parser.add_argument("--workers", type=int, default=0)
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    train_parser.set_defaults(func=train)

    pred_parser = commands.add_parser("predict", help="write saliency mask and named COCO instance masks")
    pred_parser.add_argument("image", type=Path)
    pred_parser.add_argument("--checkpoint", type=Path, required=True)
    pred_parser.add_argument("--output", type=Path, required=True)
    pred_parser.add_argument("--score-threshold", type=float, default=0.5)
    pred_parser.add_argument("--saliency-threshold", type=float, default=0.5)
    pred_parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    pred_parser.set_defaults(func=predict)

    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    args.func(args)


if __name__ == "__main__":
    main()
