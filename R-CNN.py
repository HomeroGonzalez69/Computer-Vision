"""
This project is for my Intro To AI Class it involved training a shared backbone model
utilizing saliency and named instance outputs. 

The saliency part of the model is trained with DUTS binary saliency object masks.
The instance branch of the program is a COCO-pretrained Mask R-CNN, it is fine tuned with COCO
instance masks and category ID's

Dependencies:
    torch/torchvision/pillow/numpy/pycocotools

    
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
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.roi_heads import (
    RoIHeads, maskrcnn_inference, maskrcnn_loss,
)


class SaliencyHead(nn.Module):
    """
        When initiallized a small convolutional decoder is built that turns 
        image features into one foreground score per pixel
        This helps extract the saliency of the objects in the image
    """
    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 128, 3, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.ReLu(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.ReLu(inplace=True),
            nn.Conv2d(64,32,3, padding =1, bias=False),
            nn.Conv2d(32, 1, 1)
        )
        """
        Runs the convolutions from the initialization and resizs the output to the dimensions that were requested.
        It returns the logits as raw values and a later function will apply sigmoid to them.
        """
    def forward(self, feature: Tensor, output_size: tuple[int, int]) -> Tensor:
        logits = self.layers(feature)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)

class MultiTaskSegmenter(nn.Module):
    """
    Shared ResNet-FPN, with a DUTS saliency head and a COCO Mask R-CNN head
    
    When initialized it creates a ResNet-50/FPN mask and a seperate saliency head
    If a pretrained model is reqiested it will request those weights
    """
    def __init__(self, pretrained_coco: bool = True, num_classes: int = 91) -> None:
        super().__init__()
        if pretrained_coco:
            self.detector = maskrcnn_resnet50_fpn(
                weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT,
                weights_backbone=None
            )
        else:
            self.detector = maskrcnn_resnet50_fpn(
                weights=None, weights_backbone=None, num_classes=num_classes,
            )
        self.saliency_head = SaliencyHead()

    """
    Normalizes and batches images. runs the shared backbone and feeds its stride-4 feature map to the saliency head
    """ 
    def forward_saliency(self, images: list[Tensor]) -> Tensor:
        """Returns logits for the floats in [0, 1], expects [3,H,W]"""
        if not images:
            raise ValueError("forward_saliency needs at least one image")
        batch = torch.stack([
            self.detector.transform.normalize(image) for image in images
        ])
        features = self.detector.backbone(batch)
        return self.saliency_head(features["0"], (batch.shape[-2], batch.shape[-1]))


#computes two fast R-CNN for LVIS training: Classification loss: classifys each sampled region of intrest
#RoI as background or an object category. Box regression loss: refines the predicted box for each positive ROI
# A key details is that LVIS images may not be completely labeled, if a category is unannotated it doesnt mean the the 
#category is missing the function might mask out categories that arent reliable
def federated_fastrcnn_loss(
        class_logits: Tensor, box_regression: Tensor, labels: list[Tensor], regression_targets: list[Tensor],
        known_category_masks: list[Tensor], not_exhaustive_masks: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Classifies only LVIS categories that have supervised labels"""
    #the detector provides targets as lists with one tensor per image. torch.cat joins each list into a single
    #tensor per image. This is so a single tensor lines up with the predictions which are also one batcj
    labels_cat = torch.cat(labels, dim=0)
    regression_targets_cat = torch.cat(regression_targets, dim=0)
    row_masks=[] # list that holds class validity mask per image.
    #processes the targets for an image together and zip pairs the RoI labels with its known categories
    #and not exhaustive masks
    for image_labels, known_mask, not_exhaustive_mask in zip(labels, known_category_masks, not_exhaustive_masks):
        #makes a copy of the known category mask
        known_mask = known_mask.to(device=class_logits.device, dtype=torch.bool).clone()
        not_exhaustive_mask = not_exhaustive_mask.to(device=class_logits.device, dtype=torch.bool)

    #marks the non exhaustive categories as invalid for classification loss
        known_mask[not_exhaustive_mask] = False
        #keeps the background mask as valid for classification loss
        known_mask[0] = True
        #makes a writable copy of the mask for every sampled RoI
        per_roi = known_mask.unsqueeze(0).expand(len(image_labels), -1).clone()
        # the background label is set to true, restoring each sampled label will handle all background
        # and empty batches without needing a GPU readback
        per_roi.scatter_(1, image_labels.unsqueeze(1), True)
        row_masks.append(per_roi)
    #joins the per image masks into one tensor whos rows correspond to the rows in class logits
    valid_logits = torch.cat(row_masks, dim=0)
    #checks that training is going smoothly
    if valid_logits.shape != class_logits.shape:
        raise RuntimeError(
            f"The supplied LVIS supervision mask shape does not match {tuple(valid_logits.shape)}"
            f"classification logits {tuple(class_logits.shape)}"
        )
    #replaces invalid class scores with numbers ~0 so that they dont compete with valid classes
    masked_logits = class_logits.masked_fill(~valid_logits, torch.finfo(class_logits.dtype).min)
    #computes classification for all sampled RoI
    classification_loss = F.cross_entropy(masked_logits, labels_cat)

    positive_indicies = torch.where(labels_cat > 0)[0]
    positive_labels = labels_cat[positive_indicies]
    #reshapes the predictions and lets PyTorch infer the rumber of RoIs
    box_regression = box_regression.reshape(-1, box_regression.shape[-1] // 4, 4)
    #for each pos RoI four box adjustments will be selected to get closer to the real target
    box_loss = F.smooth_l1_loss(box_regression[positive_indicies, positive_labels], regression_targets_cat[positive_indicies],
                                beta=1/9, reduction="sum") / max(1, labels_cat.numel())
    return classification_loss, box_loss


#customizes the RoI heads for LVIS training, they take the region proposals from the detector
# and classify refine and create masks for them. 
class FederatedRoIHeads(RoIHeads):
    """Torchvision RoIHeads with per-image LVIS federated classification loss."""
    """
    Replaces Torchvisions ROI head with one that uses LVIS aware classificiation loss. It will still use the detector box and mask components.
    """
    #defines the detectors RoI head pass
    def forward(self, features, proposals, image_shapes, targets=None):
        #raises error instead of hiding incomplete keypoint results
        if self.has_keypoint():
            raise NotImplementedError("FederatedRoIHeads currently supports Mask R-CNN only")
        #makes sure all submitted data is in the correct format
        if targets is not None:
            for target in targets:
                if target["boxes"].dtype not in (torch.float, torch.double, torch.half):
                    raise TypeError("target boxes must be floating point")
                if target["labels"].dtype != torch.int64:
                    raise TypeError("target labels must be int64")

        #checks to see if the module is in training mode, if it is the ground truth boxes must be passed
        if self.training:
            if targets is None:
                raise ValueError("targets are required while training")
            proposals, matched_idxs, labels, regression_targets = self.select_training_samples(
                proposals, targets
            )
        else:
            #during inference the detector will predict labels and boxes from the image
            matched_idxs = labels = regression_targets = None

        #RoI pooling is used to extract a fix length feature region for each proposal
        #Fixed length vectors are required for other layers
        box_features = self.box_roi_pool(features, proposals, image_shapes)

        #Raw scores for the background and each object category + predicted box coordinate adjustments
        box_features = self.box_head(box_features)
        class_logits, box_regression = self.box_predictor(box_features)
        results = []
        losses = {} #training losses
        if self.training:
            if labels is None or regression_targets is None:
                raise ValueError("training labels and box targets cannot be None")

            #Computes classification and box regression losses
            loss_classifier, loss_box_reg = federated_fastrcnn_loss(
                class_logits, box_regression, labels, regression_targets,
                [target["known_category_mask"] for target in targets],
                [target["not_exhaustive_mask"] for target in targets],
            )
            #stores two losses in a dictionary and the larger training can combine with other Mask R-CNN for backpropogation
            losses = {"loss_classifier": loss_classifier, "loss_box_reg": loss_box_reg}
        else:
            #The inherited method turns class and box predictions into detections. Applies the detectors infrence processing
            boxes, scores, predicted_labels = self.postprocess_detections(
                class_logits, box_regression, proposals, image_shapes
            )
            #adds a result dictionary to each image so it will have the predictions, Ids and confidence scores.
            for boxes_i, scores_i, labels_i in zip(boxes, scores, predicted_labels):
                results.append({"boxes": boxes_i, "labels": labels_i, "scores": scores_i})

        #checks to see if the the RoI head has the required R-CNN mask components
        if self.has_mask():
            #only foreground objects recieve masks
            if self.training:
                #checks to make sure that ground truths and labels are available
                if matched_idxs is None or labels is None:
                    raise ValueError("matched indices and labels are required for mask training")
                mask_proposals, positive_matched = [], []

                #goes through each image in the batch and finds the foreground objects in the sampled images 
                #keeps the ground truth object index matched to the positive proposals to find the correct ground truth mask
                for image_index in range(len(proposals)):
                    positive = torch.where(labels[image_index] > 0)[0]
                    mask_proposals.append(proposals[image_index][positive])
                    positive_matched.append(matched_idxs[image_index][positive])
            #if no ground truths are found postive is auto none
            else:
                mask_proposals = [result["boxes"] for result in results]
                positive_matched = None

            #checks to make sure that RoI pooling is there
            if self.mask_roi_pool is None:
                raise RuntimeError("Mask R-CNN requires mask_roi_pool")

            #extracts features for the selected proposal boxes from the FPN maps, then passes those features through a mask head
            mask_features = self.mask_roi_pool(features, mask_proposals, image_shapes)
            mask_features = self.mask_head(mask_features)
            mask_logits = self.mask_predictor(mask_features)
            if self.training:
                if targets is None or positive_matched is None:
                    raise ValueError("targets and matched indices are required for mask training")
                #computes the Mask R-CNN mask loss using the predicted logits, the proposal boxes and the associated ground truths
                losses["loss_mask"] = maskrcnn_loss(
                    mask_logits, mask_proposals,
                    [target["masks"] for target in targets],
                    [target["labels"] for target in targets],
                    positive_matched,
                )
                #if not training the model will output the created masks and the corresponding probababilities
            else:
                mask_probs = maskrcnn_inference(
                    mask_logits, [result["labels"] for result in results]
                )
                for result, masks in zip(results, mask_probs):
                    result["masks"] = masks
        return results, losses



#Swaps the detectors standard ROI heads for Federated ones carrying over the existing trained layers and thresholds
def install_federated_roi_heads(model: MultiTaskSegmenter) -> None:
    """Swap in the LVIS-aware loss while reusing the existing weights"""
    
    #takes the current RoI head and holds the box and mask components
    old = model.detector.roi_heads

    #if this model already has the custom heads then the function returns
    if isinstance(old, FederatedRoIHeads):
        return
        
    if old.has_keypoint():
        raise NotImplementedError("FederatedRoIHeads currently supports Mask R-CNN only")
    #if not then the new heads are implemented, this change replaces the loss behavior with LVIS aware class loss

    model.detector.roi_heads = FederatedRoIHeads(
        box_roi_pool=old.box_roi_pool,
        box_head=old.box_head,
        box_predictor=old.box_predictor,
        fg_iou_thresh=old.proposal_matcher.high_threshold,
        bg_iou_thresh=old.proposal_matcher.low_threshold,
        batch_size_per_image=old.fg_bg_sampler.batch_size_per_image,
        positive_fraction=old.fg_bg_sampler.positive_fraction,
        bbox_reg_weights=old.box_coder.weights,
        score_thresh=old.score_thresh,
        nms_thresh=old.nms_thresh,
        detections_per_img=old.detections_per_img,
        mask_roi_pool=old.mask_roi_pool,
        mask_head=old.mask_head,
        mask_predictor=old.mask_predictor,
    )

"""
converts a pillow image to RGB tensor values 0->1
"""
def pil_rgb_tensor(image: Image.Image) -> Tensor:
    #takes the lazy pillow iamge and converts it to a three channel RGB, with its own writable storage
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    #converts the array to a tensor
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)

"""
Resizes an image and its mask together by using bilinear interpolation for the image and nearest neighbor interpolation for the mask so mask labels stay discrete
"""
def resize_pair(image: Image.Image, mask: Image.Image, short_side: int = 512,
                max_side: int = 768) -> tuple[Tensor, Tensor]:
    #takes original width and height
    w, h = image.size
    #normalizes scale to roughly 512/768
    scale = min(short_side / min(w, h), max_side / max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))

    #converts to RGB and resizes using bilinear interpolation
    image = image.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    #allows edges to stay discrete by using nearest
    mask = mask.convert("L").resize((nw, nh), Image.Resampling.NEAREST)

    #converts to [3,H,W] [0,1]
    image_t = pil_rgb_tensor(image)
    mask_t = torch.from_numpy((np.asarray(mask) >= 128).astype(np.float32)).unsqueeze(0)
    return image_t, mask_t

#inherits from PyTorch dataset
class DUTSDataset(Dataset):
    """Read DUTS-TR image/mask pairs, matching by filename stem."""

    #finds a natching DUTS image/mask file, reports the number of pairs, and loads one resized pair at a time
    def __init__(self, root: Path) -> None:
        #converts to an absolute path
        root = root.expanduser().resolve()
        image_dir = root / "DUTS-TR-Image"
        mask_dir = root / "DUTS-TR-Mask"

        #checks for expected directories
        if not image_dir.is_dir() or not mask_dir.is_dir():
            #searches for candidate folders
            candidates = [p for p in root.rglob("DUTS-TR-Image") if p.is_dir()]
            candidates = [p for p in candidates if "TE" not in str(p).upper()]
            if not candidates:
                raise FileNotFoundError(
                    f"Could not find DUTS-TR-Image and DUTS-TR-Mask under {root}"
                )
            image_dir = candidates[0]
            mask_dir = image_dir.parent / "DUTS-TR-Mask"

        #uses the first discovered image directory
        mask_by_stem = {p.stem: p for p in mask_dir.iterdir() if p.is_file()}

        #builds a lookup table from each mask in the file
        self.pairs = [
            (p, mask_by_stem[p.stem])
            for p in image_dir.iterdir()
            if p.is_file() and p.stem in mask_by_stem
        ]
        #if the file doesnt have a matching mask then its skipped
        if not self.pairs:
            raise RuntimeError(f"No matching image/mask pairs found in {image_dir}")


    def __len__(self) -> int:
        return len(self.pairs)

    #tells pytorch how many samples are in the dataset
    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            return resize_pair(image, mask)

#similar to DUTSDataset but defaults to TE split
class PairedSaliencyDataset(Dataset):
    """Read a DUTS-TE style directory without mixing it into training."""

    #loads paired images and masks from a specified DUTS split, usually the held out test split

    def __init__(self, root: Path, split: str = "TE") -> None:
        root = root.expanduser().resolve()
        image_dir = root / f"DUTS-{split}-Image"
        mask_dir = root / f"DUTS-{split}-Mask"
        if not image_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(
                f"Expected {image_dir} and {mask_dir}; pass the DUTS-{split} directory"
            )
        masks = {p.stem: p for p in mask_dir.iterdir() if p.is_file()}
        self.pairs = sorted(
            ((p, masks[p.stem]) for p in image_dir.iterdir()
             if p.is_file() and p.stem in masks),
            key=lambda pair: pair[0].name,
        )
        if not self.pairs:
            raise RuntimeError(f"No paired saliency images found in {root}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            return resize_pair(image, mask)

"""
wraps a saliency dataset and applies random horizontal flips and mild brightness, contrast, and sauration changes during training
to help expand the dataset and give the model more to learn from
"""
class AugmentedSaliencySubset(Dataset):
    """Apply mild independent lighting/color/flip augmentation to training pairs."""

    #stores the wrapped dataset, no need to duplicate images on disk
    def __init__(self, subset: Dataset) -> None:
        self.subset = subset

    #reports same num as wrapped dataset
    def __len__(self) -> int:
        return len(self.subset)

    #Fetches one image/mask pair
    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image, mask = self.subset[index]

        #flips both image and masks horizontally hald the time
        if random.random() < 0.5:
            image, mask = image.flip(-1), mask.flip(-1)
        x = image

        #applies small brighness, contrast, and saturation changes
        brightness = random.uniform(0.85, 1.15)
        contrast = random.uniform(0.85, 1.15)
        saturation = random.uniform(0.85, 1.15)

        #applies the changes
        x = x * brightness
        mean = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean) * contrast + mean
        gray = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
        x = gray + (x - gray) * saturation

        #makes sure the values are clamped
        return x.clamp_(0, 1), mask

"""
Pads saliency images and masks in a batch to a common size divisible by 32
"""
def collate_duts(batch: list[tuple[Tensor, Tensor]]) -> tuple[list[Tensor], Tensor]:
    #seperates into pairs
    images, masks = zip(*batch)

    #Finds the largest images in the batch and each are put into batches of 32
    #this helps the CNN Feature Pyrimid work efficently
    height = math.ceil(max(x.shape[-2] for x in images) / 32) * 32
    width = math.ceil(max(x.shape[-1] for x in images) / 32) * 32

    #adds padding
    image_batch = images[0].new_zeros((len(images), 3, height, width))
    mask_batch = images[0].new_zeros((len(images), 1, height, width))
    padded_images: list[Tensor] = []

    #copies each sample into the top left of its padded batch.
    for i, (image, mask) in enumerate(zip(images, masks)):
        h, w = image.shape[-2:]
        image_batch[i, :, :h, :w] = image
        mask_batch[i, :, :h, :w] = mask
        padded_images.append(image_batch[i])

    #returns the padded images as a list and masks as a tensor
    return padded_images, mask_batch

"""
Indexes available COCO images and annotations, then decodes one images instance mask, boxes, and labels into 
the format that the R-CNN can train on
"""
class COCODetectionDataset(Dataset):
    """Convert COCO polygon/RLE annotations into torchvision Mask R-CNN targets."""

    #imports pycocotools
    def __init__(self, image_dir: Path, annotations_file: Path,
                 max_images: int = 0, seed: int = 42) -> None:
        try:
            from pycocotools.coco import COCO
        except ImportError as exc:
            raise RuntimeError("COCO training requires pycocotools: pip install pycocotools") from exc
        
        #loads the annotation index and resolve the image directory
        self.api = COCO(str(annotations_file))
        self.image_dir = image_dir.expanduser().resolve()
        available = set(self.image_dir.glob("*.jpg")) | set(self.image_dir.glob("*.jpeg"))
        self.ids = []

        #loads the category ids and names
        for image_id in sorted(self.api.getImgIds()):
            info = self.api.loadImgs([image_id])[0]
            filename = info.get("file_name") or f"{int(image_id):012d}.jpg"
            if (self.image_dir / filename) in available:
                self.ids.append(image_id)

        if max_images > 0 and len(self.ids) > max_images:
            self.ids = sorted(random.Random(seed).sample(self.ids, max_images))
        cats = self.api.loadCats(self.api.getCatIds())

        # torchvision's COCO-pretrained Mask R-CNN uses original COCO category IDs.
        self.category_names = {int(c["id"]): c["name"] for c in cats}
        if self.category_names and max(self.category_names) > 90:
            raise ValueError("Expected standard COCO category IDs (maximum 90)")

    #returns num of image IDs
    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        # Imported inside the worker method so the dataset remains picklable on spawn-based Python.
        from pycocotools import mask as mask_utils

        #for one image the file is loaded and its width and height are gathered
        image_id = self.ids[index]
        info = self.api.loadImgs([image_id])[0]
        image_path = self.image_dir / info["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        w, h = image.size

        
        boxes, labels, masks, areas, crowd = [], [], [], [], []
        annotations = self.api.loadAnns(self.api.getAnnIds(imgIds=[image_id]))

        for ann in annotations:
            #crowd annotations are skipped
            if ann.get("iscrowd", 0):
                continue
            #box is clipped to image boundries
            x, y, bw, bh = ann["bbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            seg = ann.get("segmentation")

            #boxes and annotations without segmentation are skipped
            if not seg:
                continue

            #run length encoding is decoded into a binary mask
            try:
                if isinstance(seg, list):
                    rles = mask_utils.frPyObjects(seg, h, w)
                    rle = mask_utils.merge(rles)
                else:
                    rle = seg
                decoded = mask_utils.decode(rle)
                if decoded.ndim == 3:
                    decoded = np.any(decoded, axis=2)
            except Exception:
                continue
            if not np.any(decoded):
                continue

            #valid data is collectedfrom the image
            boxes.append([x1, y1, x2, y2])
            labels.append(int(ann["category_id"]))
            masks.append(decoded.astype(np.uint8))
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
            crowd.append(0)

            #the target tensors are created that will be used as refrences in training
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.as_tensor(np.stack(masks) if masks else np.zeros((0, h, w), np.uint8), dtype=torch.uint8),
            "image_id": torch.tensor([image_id]),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(crowd, dtype=torch.int64),
        }
        return pil_rgb_tensor(image), target

"""
Loads LVIS images and annotations, maps category IDs to contigous model labels, 
decodes masks, and builds per image known/unknown category masks for federated training
"""
class LVISDetectionDataset(Dataset):
    """LVIS instance masks with contiguous labels and COCO-style image filenames."""

    #loads COCO style LVIS annotations
    def __init__(self, image_dir: Path, annotations_file: Path,
                 max_images: int = 0) -> None:
        try:
            from pycocotools.coco import COCO
            from pycocotools import mask as mask_utils
        except ImportError as exc:
            raise RuntimeError("LVIS training requires pycocotools") from exc
        self.api = COCO(str(annotations_file))
        self.image_dir = image_dir.expanduser().resolve()
        available_names = {p.name for p in self.image_dir.iterdir() if p.is_file()}
        self.ids = []
        for image_id in sorted(self.api.getImgIds()):
            info = self.api.loadImgs([image_id])[0]
            filename = info.get("file_name") or f"{int(image_id):012d}.jpg"
            if filename in available_names:
                self.ids.append(image_id)
        if max_images > 0:
            self.ids = self.ids[:max_images]

        #maps integerIDs to text
        cats = sorted(self.api.loadCats(self.api.getCatIds()), key=lambda c: int(c["id"]))

        #creates model label and ids. Labels start at 1 since 0 is the background
        self.category_names = {i + 1: c["name"] for i, c in enumerate(cats)}
        self.category_ids = {i + 1: int(c["id"]) for i, c in enumerate(cats)}
        self.category_id_to_label = {int(c["id"]): i + 1 for i, c in enumerate(cats)}

    #returns amount of data
    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        from pycocotools import mask as mask_utils
        image_id = self.ids[index]
        info = self.api.loadImgs([image_id])[0]
        filename = info.get("file_name") or f"{int(image_id):012d}.jpg"
        with Image.open(self.image_dir / filename) as source:
            image = source.convert("RGB")
        w, h = image.size
        boxes, labels, masks, areas = [], [], [], []
        annotations = self.api.loadAnns(self.api.getAnnIds(imgIds=[image_id]))
        annotated_category_ids = {
            int(ann["category_id"]) for ann in annotations
            if not ann.get("iscrowd", 0)
            and int(ann["category_id"]) in self.category_id_to_label
        }
        neg_category_ids = set(map(int, info.get("neg_category_ids", [])))
        not_exhaustive_category_ids = set(
            map(int, info.get("not_exhaustive_category_ids", []))
        )

        #marks categories that can be treated as supervised as the background is always known
        known_category_mask = torch.zeros(len(self.category_names) + 1, dtype=torch.bool)
        known_category_mask[0] = True

        #marks categories with potentioally incomplete annotations so that the federated loss can exclude them as negatives
        not_exhaustive_mask = torch.zeros_like(known_category_mask)

        for category_id in neg_category_ids:
            label = self.category_id_to_label.get(category_id)
            if label is not None:
                known_category_mask[label] = True

        for category_id in annotated_category_ids:
            label = self.category_id_to_label[category_id]
            if category_id not in not_exhaustive_category_ids:
                known_category_mask[label] = True

        for category_id in not_exhaustive_category_ids:
            label = self.category_id_to_label.get(category_id)
            if label is not None:
                not_exhaustive_mask[label] = True

        for ann in annotations:
            if ann.get("iscrowd", 0) or int(ann["category_id"]) not in self.category_id_to_label:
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
                    rles = mask_utils.frPyObjects(seg, h, w)
                    rle = mask_utils.merge(rles)
                elif isinstance(seg.get("counts"), list):
                    rle = mask_utils.frPyObjects(seg, h, w)
                else:
                    rle = seg
                decoded = mask_utils.decode(rle)
                if decoded.ndim == 3:
                    decoded = np.any(decoded, axis=2)
            except Exception:
                continue
            if not np.any(decoded):
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.category_id_to_label[int(ann["category_id"])])
            masks.append(decoded.astype(np.uint8))
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.as_tensor(np.stack(masks) if masks else np.zeros((0, h, w), np.uint8), dtype=torch.uint8),
            "image_id": torch.tensor([image_id]),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
            "known_category_mask": known_category_mask,
            "not_exhaustive_mask": not_exhaustive_mask,
        }
        return pil_rgb_tensor(image), target

"""
Keeps a batch of variable size images and targets dictionaries as lists. The detector handles their different sizes.
"""
def collate_coco(batch: list[tuple[Tensor, dict[str, Tensor]]]) -> tuple[list[Tensor], list[dict[str, Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)

"""
Adds binary cross-entropy and Dice losses. Together they serve to reward correct pixel labels and foreground/background overlap.
"""
def saliency_loss(logits: Tensor, masks: Tensor) -> Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * masks).sum(dims)
    denom = probs.sum(dims) + masks.sum(dims)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denom + 1.0)).mean()
    return bce + dice

"""
 Uses a requested device or CUDA if available if not it utilizes the CPU for training
"""
def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
Reconstructs the selected model from the last checkpoint
"""
def model_from_checkpoint(checkpoint: dict[str, Any]) -> MultiTaskSegmenter:
    model = MultiTaskSegmenter(pretrained_coco=False,
                               num_classes=int(checkpoint.get("num_classes", 91)))
    model.load_state_dict(checkpoint["model"])
    return model

"""
Finds which old and new category indicies correspond by their name, so their weights can be copied or frozen
"""
def transferred_category_rows(old_names: dict[int, str], new_names: dict[int, str],
                              old_count: int) -> list[tuple[int, int]]:
    index = category_name_index(new_names)
    return [(int(label), index[key]) for label, name in old_names.items()
            if 0 < int(label) < old_count and (key := lookup_category_name(name, index)) is not None]

"""
Expands the range of the detectors category output from COCO to LVIS. Copies the weights for the categories with matching names and intitializes new category rows.
"""
def expand_detector_for_lvis(model: MultiTaskSegmenter, num_classes: int,
                             lvis_names: dict[int, str],
                             old_names: dict[int, str] | None = None, *,
                             new_class_bias: float = -8.0, initialize_geometry: bool = False) -> int:
    """Replace classifiers, copying rows for category names shared with COCO."""
    detector = model.detector
    old_box, old_mask = detector.roi_heads.box_predictor, detector.roi_heads.mask_predictor
    box_in = old_box.cls_score.in_features
    mask_in = old_mask.conv5_mask.in_channels
    new_box = FastRCNNPredictor(box_in, num_classes)
    new_mask = MaskRCNNPredictor(mask_in, 256, num_classes)
    matches = transferred_category_rows(old_names or {}, lvis_names, old_box.cls_score.out_features)
    with torch.no_grad():
        # Class 0 is background in both heads. Losing its pretrained row makes
        # every sampled negative RoI train against a random classifier at the
        # start of LVIS fine-tuning, which destabilizes the shared COCO classes.
        new_box.cls_score.weight[0].copy_(old_box.cls_score.weight[0])
        new_box.cls_score.bias[0].copy_(old_box.cls_score.bias[0])
        new_box.bbox_pred.weight[:4].copy_(old_box.bbox_pred.weight[:4])
        new_box.bbox_pred.bias[:4].copy_(old_box.bbox_pred.bias[:4])
        # The transpose convolution builds shared mask features for every
        # category. Replacing the predictor without copying this layer leaves
        # it random and destroys all transferred COCO instance masks.
        new_mask.conv5_mask.load_state_dict(old_mask.conv5_mask.state_dict())
        new_mask.mask_fcn_logits.weight[0].copy_(old_mask.mask_fcn_logits.weight[0])
        new_mask.mask_fcn_logits.bias[0].copy_(old_mask.mask_fcn_logits.bias[0])
        transferred_labels = {new_id for _, new_id in matches}
        new_labels = torch.tensor(
            [label for label in range(1, num_classes) if label not in transferred_labels],
            dtype=torch.long,
            device=new_box.cls_score.weight.device,
        )
        if new_labels.numel():
            # Untrained LVIS rows otherwise enter the full inference softmax
            # with random logits and suppress every transferred COCO class.
            # Start them quiet; positive LVIS examples can train these rows.
            new_box.cls_score.weight.index_fill_(0, new_labels, 0.0)
            new_box.cls_score.bias.index_fill_(0, new_labels, new_class_bias)
            if initialize_geometry and matches:
                # Use the average foreground predictor as a class-agnostic starting
                # point; each new class still gets its own trainable rows.
                source_rows = [old_id for old_id, _ in matches]
                for src, dst in ((old_box.bbox_pred, new_box.bbox_pred),
                                 (old_mask.mask_fcn_logits, new_mask.mask_fcn_logits)):
                    for key in ("weight", "bias"):
                        source = getattr(src, key).unflatten(0, (old_box.cls_score.out_features, -1))
                        target = getattr(dst, key).unflatten(0, (num_classes, -1))
                        target[new_labels] = source[source_rows].mean(dim=0)

        for old_id, new_id in matches:
            new_box.cls_score.weight[new_id].copy_(old_box.cls_score.weight[old_id])
            new_box.cls_score.bias[new_id].copy_(old_box.cls_score.bias[old_id])
            new_box.bbox_pred.weight[4 * new_id:4 * new_id + 4].copy_(
                old_box.bbox_pred.weight[4 * old_id:4 * old_id + 4])
            new_box.bbox_pred.bias[4 * new_id:4 * new_id + 4].copy_(
                old_box.bbox_pred.bias[4 * old_id:4 * old_id + 4])
            new_mask.mask_fcn_logits.weight[new_id].copy_(old_mask.mask_fcn_logits.weight[old_id])
            new_mask.mask_fcn_logits.bias[new_id].copy_(old_mask.mask_fcn_logits.bias[old_id])
    detector.roi_heads.box_predictor = new_box
    detector.roi_heads.mask_predictor = new_mask
    return len(matches)

"""
Normalizes a category name's case, spaces, and underscores, and hyphens
"""
def canonical_category_name(name: str) -> str:
    """Normalize COCO/LVIS spelling differences before matching category names."""
    return " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())


# LVIS often disambiguates a familiar COCO label with a parenthetical or a
# more specific name. Keep this list explicit: fuzzy matching can silently
# transfer weights between genuinely different classes.
_CATEGORY_ALIAS_GROUPS = (
    ("car", "car (automobile)"),
    ("bus", "bus (vehicle)"),
    ("train", "train (railroad vehicle)"),
    ("fire hydrant", "fireplug"),
    ("tie", "necktie"),
    ("skis", "ski"),
    ("wine glass", "wineglass"),
    ("donut", "doughnut"),
    ("couch", "sofa"),
    ("tv", "television set"),
    ("laptop", "laptop computer"),
    ("mouse", "mouse (computer equipment)"),
    ("remote", "remote control"),
    ("keyboard", "computer keyboard"),
    ("cell phone", "cellular telephone"),
    ("microwave", "microwave oven"),
    ("hair drier", "hair dryer"),
    ("orange", "orange (fruit)"),
)
_CATEGORY_ALIAS_LOOKUP = {
    canonical_category_name(alias): tuple(
        canonical_category_name(item) for item in group
    )
    for group in _CATEGORY_ALIAS_GROUPS
    for alias in group
}

"""
Returns the normalized name and explicitly approved equivalent spellings
They really only apply to some COCO and LVIS naming differences.
"""
def category_name_variants(name: str) -> tuple[str, ...]:
    """Return exact and explicitly approved equivalent COCO/LVIS spellings."""
    normalized = canonical_category_name(name)
    group = _CATEGORY_ALIAS_LOOKUP.get(normalized, (normalized,))
    # Keep exact spelling first so it wins if an alias pair is ever present.
    return (normalized, *(variant for variant in group if variant != normalized))

"""
Builds a lookup table from normalized names and approved aliaes to category IDS
"""
def category_name_index(names: dict[int, str]) -> dict[str, int]:
    """Index category labels by canonical spelling and safe aliases."""
    index: dict[str, int] = {}
    # Prefer exact spellings if an unusual taxonomy contains an alias pair.
    for label, name in names.items():
        index[canonical_category_name(name)] = int(label)
    for label, name in names.items():
        for variant in category_name_variants(name):
            index.setdefault(variant, int(label))
    return index

"""
Looks up a category using those exact and approved spelling to avoid non exact matching
"""
def lookup_category_name(name: str, index: dict[str, int]) -> str | None:
    """Find an existing spelling in a category index without fuzzy matching."""
    for variant in category_name_variants(name):
        if variant in index:
            return variant
    return None

"""
Wraps COCO data for replay during LVIS training
Maps COCO categories to matching LVIS labels and marks only those categories as supervised
"""
class COCOToLVISReplayDataset(Dataset):
    """COCO masks relabeled into the LVIS model's contiguous category space."""

    def __init__(self, coco: COCODetectionDataset,
                 lvis_names: dict[int, str]) -> None:
        self.coco = coco
        lvis_by_name = category_name_index(lvis_names)
        self.coco_id_to_lvis_label = {}
        for coco_id, name in coco.category_names.items():
            matched_name = lookup_category_name(name, lvis_by_name)
            if matched_name is not None:
                self.coco_id_to_lvis_label[coco_id] = lvis_by_name[matched_name]
        if not self.coco_id_to_lvis_label:
            raise ValueError("No COCO categories match the LVIS category names")
        self.num_classes = len(lvis_names) + 1
        self.supervised_lvis_labels = sorted(set(self.coco_id_to_lvis_label.values()))

    def __len__(self) -> int:
        return len(self.coco)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        image, source = self.coco[index]
        labels = source["labels"]
        keep = torch.tensor([int(label) in self.coco_id_to_lvis_label
                             for label in labels.tolist()], dtype=torch.bool)
        target = dict(source)
        for key in ("boxes", "labels", "masks", "area", "iscrowd"):
            target[key] = source[key][keep]
        if target["labels"].numel():
            target["labels"] = torch.tensor(
                [self.coco_id_to_lvis_label[int(label)] for label in target["labels"].tolist()],
                dtype=torch.int64,
            )
        known = torch.zeros(self.num_classes, dtype=torch.bool)
        known[0] = True
        known[self.supervised_lvis_labels] = True
        target["known_category_mask"] = known
        target["not_exhaustive_mask"] = torch.zeros_like(known)
        return image, target

"""
Calculates how much each LVIS image should be repeated based on the rarity of its categories. Images containing rare categories recieve higher weights.
"""
def lvis_repeat_factor_weights(dataset: LVISDetectionDataset,
                               frequency_threshold: float) -> Tensor:
    """Compute LVIS repeat-factor sampling weights from image-level category frequency."""
    if frequency_threshold <= 0:
        return torch.ones(len(dataset), dtype=torch.double)
    image_categories: list[set[int]] = []
    image_frequency: dict[int, int] = {}
    for image_id in dataset.ids:
        category_ids = {
            int(ann["category_id"])
            for ann in dataset.api.imgToAnns.get(image_id, [])
            if not ann.get("iscrowd", 0)
            and int(ann["category_id"]) in dataset.category_id_to_label
        }
        image_categories.append(category_ids)
        for category_id in category_ids:
            image_frequency[category_id] = image_frequency.get(category_id, 0) + 1

    image_count = max(1, len(dataset.ids))
    category_repeat = {
        category_id: max(1.0, math.sqrt(frequency_threshold * image_count / count))
        for category_id, count in image_frequency.items()
    }
    weights = [max((category_repeat[cid] for cid in categories), default=1.0)
               for categories in image_categories]
    return torch.tensor(weights, dtype=torch.double)

"""
Converts those weights into shuffled list of training indecies, including probablistic repeates for rare category images
"""
def lvis_repeat_factor_indices(weights: Tensor, seed: int) -> list[int]:
    """RFS that keeps every image once, then probabilistically repeats tail images."""
    generator = torch.Generator().manual_seed(seed)
    integer_repeats = torch.floor(weights).to(torch.int64)
    fractional_repeats = torch.bernoulli(weights - integer_repeats, generator=generator).to(torch.int64)
    repeats = (integer_repeats + fractional_repeats).clamp_min(1)
    indices = torch.repeat_interleave(torch.arange(len(weights)), repeats)
    order = torch.randperm(len(indices), generator=generator)
    return indices[order].tolist()

"""
Saves models weights and category metadata plus some optomizer, resume information
It writes to a temp file and replaces the destination afterward. Its nested to_cpu
helper copies tensors to CPU before saving
"""
def save_checkpoint(path: Path, model: MultiTaskSegmenter,
                    category_names: dict[int, str], epoch: int, phase: str,
                    num_classes: int = 91,
                    category_ids: dict[int, int] | None = None,
                    optimizer: torch.optim.Optimizer | None = None,
                    resume_state: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def to_cpu(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(to_cpu(item) for item in value)
        return value
    state = {
        "model": to_cpu(model.state_dict()),
        "category_names": category_names,
        "epoch": epoch,
        "phase": phase,
        "num_classes": num_classes,
        "category_ids": category_ids,
    }
    if optimizer is not None:
        state["optimizer_state"] = to_cpu(optimizer.state_dict())
    if resume_state is not None:
        state.update(resume_state)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

"""
Calculates saliency loss and pixel IoU (Intersection over Union) on a data loader without
updating the models weights
"""
@torch.inference_mode()
def evaluate_saliency(model: MultiTaskSegmenter, loader: DataLoader,
                      device: torch.device, threshold: float = 0.5) -> tuple[float, float]:
    model.eval()
    loss_total = 0.0
    intersection = 0.0
    union = 0.0
    for images, masks in loader:
        images = [im.to(device) for im in images]
        masks = masks.to(device)
        logits = model.forward_saliency(images)
        loss_total += float(saliency_loss(logits, masks))
        predicted = torch.sigmoid(logits) >= threshold
        truth = masks >= 0.5
        intersection += float((predicted & truth).sum())
        union += float((predicted | truth).sum())
    return loss_total / max(1, len(loader)), intersection / max(1.0, union)

"""
Loads a checkpoint and evaluates its saliency output on pauired DUTS test masks.
It then reports loss, IoU, and Dice
"""
@torch.inference_mode()
def evaluate_command(args: argparse.Namespace) -> None:
    """Score a checkpoint on a dataset that was not used for its updates."""
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(checkpoint)
    model.to(device).eval()
    dataset = PairedSaliencyDataset(args.duts_test_root, "TE")
    if args.max_images > 0 and len(dataset) > args.max_images:
        # Deterministic subset so CPU-only environments can run a quick smoke
        # evaluation. Use 0 to score the complete official split.
        dataset.pairs = dataset.pairs[:args.max_images]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_duts)
    # Compute all metrics in one forward pass. This matters on CPU-only hosts.
    loss_total = 0.0
    intersection = predicted = truth_total = 0
    for images, masks in loader:
        logits = model.forward_saliency([x.to(device) for x in images])
        masks = masks.to(device)
        loss_total += float(saliency_loss(logits, masks))
        pred = torch.sigmoid(logits) >= args.threshold
        gt = masks >= 0.5
        intersection += int((pred & gt).sum())
        predicted += int(pred.sum())
        truth_total += int(gt.sum())
    union = predicted + truth_total - intersection
    loss = loss_total / max(1, len(loader))
    iou = intersection / max(1, union)
    dice = (2 * intersection) / max(1, predicted + truth_total)
    result = {
        "checkpoint": str(args.checkpoint), "dataset": str(args.duts_test_root),
        "images": len(dataset), "threshold": args.threshold,
        "bce_dice_loss": loss, "pixel_iou": iou, "pixel_dice": dice,
    }
    print(json.dumps(result, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")








"""

"""
def _custom_reference_pairs(root: Path) -> list[tuple[str, Path, list[Path]]]:
    """Resolve the four hand-labeled examples without assuming mask extensions."""
    root = root.expanduser().resolve()
    image_dir, mask_dir = root / "images", root / "masks"
    by_lower = {p.stem.lower(): p for p in mask_dir.iterdir() if p.is_file()}
    airplanes = [by_lower[k] for k in ("plane1", "plane2", "plane3", "plane4") if k in by_lower]
    cases = [
        ("glasses", image_dir / "glasses.jpeg", [by_lower.get("glasses")]),
        ("bird", image_dir / "bird.jpg", [by_lower.get("bird")]),
        ("fish", image_dir / "fish.jpg", [by_lower.get("fish")]),
        ("airplanes", image_dir / "airplanes.png", airplanes),
    ]
    result = []
    for name, image_path, masks in cases:
        masks = [p for p in masks if p is not None]
        if not image_path.is_file() or not masks:
            raise FileNotFoundError(f"Missing image or hand mask for {name} under {root}")
        if name == "airplanes" and len(masks) != 4:
            raise FileNotFoundError("Expected plane1.jpg through plane4.jpg in masks/")
        result.append((name, image_path, masks))
    return result

"""

"""
@torch.inference_mode()
def evaluate_samples_command(args: argparse.Namespace) -> None:
    """Evaluate saliency on the user-labeled four-image benchmark."""
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(checkpoint)
    model.to(device).eval()
    rows = []
    thresholds = [float(x) for x in args.thresholds.split(",")]
    for name, image_path, mask_paths in _custom_reference_pairs(args.samples_root):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        w, h = image.size
        gt = np.zeros((h, w), dtype=bool)
        for mask_path in mask_paths:
            with Image.open(mask_path) as source_mask:
                mask = source_mask.convert("L").resize((w, h), Image.Resampling.NEAREST)
                gt |= np.asarray(mask) >= 128
        prob = saliency_probability(model, device, image).cpu().numpy()
        threshold_rows = []
        for threshold in thresholds:
            pred = prob >= threshold
            intersection = int(np.logical_and(pred, gt).sum())
            union = int(np.logical_or(pred, gt).sum())
            dice = 2 * intersection / max(1, int(pred.sum()) + int(gt.sum()))
            threshold_rows.append({"threshold": threshold, "iou": intersection / max(1, union), "dice": dice})
        best = max(threshold_rows, key=lambda row: row["iou"])
        baseline = next((row for row in threshold_rows if row["threshold"] == 0.5), threshold_rows[0])
        rows.append({"name": name, "image": str(image_path), "reference_masks": [str(x) for x in mask_paths],
                     "foreground_pixels": int(gt.sum()), "iou_at_0_5": baseline["iou"],
                     "dice_at_0_5": baseline["dice"], "best_tested_threshold": best["threshold"],
                     "best_tested_iou": best["iou"], "threshold_sweep": threshold_rows})
    report = {"checkpoint": str(args.checkpoint), "device": str(device),
              "note": "Hand-labeled mini-benchmark; image-level macro averages, not a population estimate.",
              "mean_iou_at_0_5": float(np.mean([x["iou_at_0_5"] for x in rows])),
              "mean_dice_at_0_5": float(np.mean([x["dice_at_0_5"] for x in rows])), "images": rows}
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")

"""
Runs instance mask interference on COCO images and uses pycocotools to calculate COCO-style mask AP metrics
"""
@torch.inference_mode()
def evaluate_coco_command(args: argparse.Namespace) -> None:
    """Run Mask R-CNN mask AP on COCO val annotations and matching images."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        from pycocotools import mask as mask_utils
    except ImportError as exc:
        raise RuntimeError("COCO evaluation requires pycocotools") from exc
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(checkpoint)
    model.to(device).eval()
    coco = COCO(str(args.annotations))
    ids = sorted(coco.getImgIds())
    if args.max_images > 0:
        ids = ids[:args.max_images]
    results = []
    for n, image_id in enumerate(ids, 1):
        info = coco.loadImgs([image_id])[0]
        filename = info.get("file_name") or f"{int(image_id):012d}.jpg"
        image_path = args.images / filename
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        pred = model.detector([pil_rgb_tensor(image).to(device)])[0]
        keep = torch.where(pred["scores"].cpu() >= args.score_threshold)[0]
        for idx in keep.tolist():
            binary = (pred["masks"][idx, 0].cpu().numpy() >= 0.5).astype(np.uint8)
            rle = mask_utils.encode(np.asfortranarray(binary))
            rle["counts"] = rle["counts"].decode("ascii")
            x1, y1, x2, y2 = [float(v) for v in pred["boxes"][idx].cpu().tolist()]
            category_id = int(pred["labels"][idx])
            results.append({"image_id": int(image_id), "category_id": category_id,
                            "score": float(pred["scores"][idx]),
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "segmentation": rle})
        if n % 25 == 0:
            print(f"COCO validation inference {n}/{len(ids)}")
    if not results:
        raise RuntimeError("No detections passed the score threshold")
    dt = coco.loadRes(results)
    evaluator = COCOeval(coco, dt, "segm")
    evaluator.params.imgIds = ids
    evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
    report = {"checkpoint": str(args.checkpoint), "images": len(ids), "detections": len(results),
              "score_threshold": args.score_threshold, "mask_AP": float(evaluator.stats[0]),
              "mask_AP50": float(evaluator.stats[1]), "mask_AP75": float(evaluator.stats[2]),
              "mask_AP_small": float(evaluator.stats[3]), "mask_AP_medium": float(evaluator.stats[4]),
              "mask_AP_large": float(evaluator.stats[5]),
              "note": "COCO validation AP is representative only when max-images=0."}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

"""
Loasd the LVIS annotations and selected images, fills in the the needed federated labels metadata
if its not there and determines which categories have ground truth in the selected splits
"""
class LVISValidation:
    """One validation image set and COCO/LVIS taxonomy for every checkpoint."""

    def __init__(self, annotations: Path, images: Path, max_images: int,
                 image_ids: list[int] | None = None) -> None:
        try:
            from lvis import LVIS
        except ImportError as exc:
            raise RuntimeError(
                "LVIS evaluation requires the official API. Install it with python3 -m pip "
                "install --no-build-isolation git+https://github.com/lvis-dataset/lvis-api.git"
            ) from exc
        if max_images < 0:
            raise ValueError("The validation image limit must be nonnegative")

        self.images = images.expanduser()
        self.gt = LVIS(str(annotations))
        self.filenames = {
            i: info.get("file_name") or f"{i:012d}.jpg"
            for i, info in self.gt.imgs.items()
        }
        available_names = {p.name for p in self.images.iterdir() if p.is_file()}
        eligible = sorted(i for i, name in self.filenames.items() if name in available_names)
        if image_ids is None:
            image_ids = eligible
            if 0 < max_images < len(eligible):
                image_ids = sorted(random.Random(42).sample(eligible, max_images))
        elif not isinstance(image_ids, list) or any(type(i) is not int for i in image_ids):
            raise ValueError("Expected a JSON array of integer validation image IDs")
        elif len(set(image_ids)) != len(image_ids) or not set(image_ids).issubset(eligible):
            raise ValueError("Validation manifest contains duplicate, unknown or unavailable image IDs")
        if not image_ids:
            raise ValueError(f"No LVIS validation images selected from {self.images}")
        self.ids = sorted(image_ids)
        # LVISResults copies the ground-truth dataset. Keep only this split in memory.
        self.gt.dataset["images"] = self.gt.load_imgs(self.ids)
        # The LVIS API expects federated-label metadata on every image, while
        # COCO-style specialist annotation files may omit it. Missing metadata
        # means unknown supervision, represented by empty lists.
        for image_info in self.gt.dataset["images"]:
            if not isinstance(image_info.get("neg_category_ids"), list):
                image_info["neg_category_ids"] = []
            if not isinstance(image_info.get("not_exhaustive_category_ids"), list):
                image_info["not_exhaustive_category_ids"] = []
        self.gt.dataset["annotations"] = self.gt.load_anns(self.gt.get_ann_ids(img_ids=self.ids))
        self.gt._create_index()
        self.name_index = category_name_index({i: c["name"] for i, c in self.gt.cats.items()})
        coco_names = MaskRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
        self.shared = set(self.map_labels(dict(enumerate(coco_names))).values())
        self.support = sorted({a["category_id"] for a in self.gt.anns.values()})


    """
    Maps the models labels to LVIS category IDs by name
    """
    def map_labels(self, names: dict[int, str]) -> dict[int, int]:
        return {int(label): self.name_index[key] for label, name in names.items()
                if (key := lookup_category_name(name, self.name_index)) is not None}

    """
    Uses the LVIS API to score boxes or masks and computes the aggregate and per category AP metrics
    """
    def score(self, results: list[dict], iou_type: str) -> dict[str, Any]:
        from lvis import LVISEval, LVISResults

        # Mask AP uses mask area. Passing a bbox to LVISResults selects box area.
        field = "segmentation" if iou_type == "segm" else "bbox"
        rows = [{key: row[key] for key in ("image_id", "category_id", "score", field)}
                for row in results]
        if rows:
            detections = LVISResults(self.gt, rows)
        else:
            # The official constructor indexes results[0] even for an empty list.
            detections = LVISResults.__new__(LVISResults)
            detections.logger = self.gt.logger
            detections.dataset = {**self.gt.dataset, "annotations": []}
            detections._create_index()
        evaluator = LVISEval(self.gt, detections, iou_type)
        # Categories without any ground truth are undefined in official AP.
        if self.support:
            evaluator.params.cat_ids = self.support
        evaluator.evaluate()
        evaluator.accumulate()
        params = evaluator.params
        precision = evaluator.eval["precision"]  # IoU, recall, category, area
        category_ids = np.array(params.cat_ids)
        is_shared = np.isin(category_ids, list(self.shared))
        frequency = np.array([self.gt.cats[i]["frequency"] for i in category_ids])
        metric = "mask" if iou_type == "segm" else "box"
        scores: dict[str, Any] = {}

        def mean_valid(values: np.ndarray) -> float:
            values = values[values >= 0]
            return float(values.mean()) if values.size else -1.0

        for scope, selected in (("lvis", np.ones(len(category_ids), dtype=bool)),
                                ("shared", is_shared), ("new", ~is_shared)):
            prefix = f"{scope}_{metric}_ap"
            group = precision[:, :, selected, :]
            all_areas = group[:, :, :, params.area_rng_lbl.index("all")]
            scores[prefix] = mean_valid(all_areas)
            for suffix, threshold in (("50", 0.50), ("75", 0.75)):
                scores[prefix + suffix] = mean_valid(all_areas[np.isclose(params.iou_thrs, threshold)])
            for name in ("small", "medium", "large"):
                scores[f"{prefix}_{name}"] = mean_valid(group[:, :, :, params.area_rng_lbl.index(name)])
            if scope == "lvis":
                for code, name in (("r", "rare"), ("c", "common"), ("f", "frequent")):
                    scores[f"{prefix}_{name}"] = mean_valid(all_areas[:, :, frequency == code])

        # Keep the aggregate LVIS/COCO-style scores above, and also expose AP
        # for each category that has ground truth in this evaluation split.
        # This is useful for specialist datasets where one class can dominate
        # the aggregate (for example, fish vs. spectacles).
        per_category: dict[str, dict[str, float]] = {}
        all_area_index = params.area_rng_lbl.index("all")
        small_area_index = params.area_rng_lbl.index("small")
        medium_area_index = params.area_rng_lbl.index("medium")
        large_area_index = params.area_rng_lbl.index("large")
        iou50 = np.isclose(params.iou_thrs, 0.50)
        iou75 = np.isclose(params.iou_thrs, 0.75)
        for category_index, category_id in enumerate(category_ids):
            category_precision = precision[:, :, category_index, :]
            category_all = category_precision[:, :, all_area_index]
            per_category[self.gt.cats[int(category_id)]["name"]] = {
                "AP": mean_valid(category_all),
                "AP50": mean_valid(category_all[iou50]),
                "AP75": mean_valid(category_all[iou75]),
                "AP_small": mean_valid(category_precision[:, :, small_area_index]),
                "AP_medium": mean_valid(category_precision[:, :, medium_area_index]),
                "AP_large": mean_valid(category_precision[:, :, large_area_index]),
            }
        scores[f"{metric}_ap_by_category"] = per_category
        return scores

    """
    Runs the detectors images over the selected validation images, keeps
    the predictions for categories present in the ground truth and passes them to the scorer
    Also periodically clears the MPS cache to limit memory usage 
    """
    @torch.inference_mode()
    def evaluate(self, model: MultiTaskSegmenter, names: dict[int, str],
                 device: torch.device, threshold: float) -> dict[str, Any]:
        from pycocotools import mask as mask_utils

        if not 0 <= threshold < 1:
            raise ValueError("LVIS evaluation score threshold must be in [0, 1)")
        label_to_id = self.map_labels(names)
        # LVIS AP is accumulated only for categories with ground truth in this
        # evaluation split. Keeping predictions for unsupported categories is
        # wasted work and can retain hundreds of thousands of masks on large
        # test sets (notably on unified-memory MPS systems).
        supported_labels = {
            label for label, category_id in label_to_id.items()
            if category_id in self.support
        }
        detector = model.detector
        heads = detector.roi_heads
        old_size = detector.transform.min_size
        old_threshold, old_limit = heads.score_thresh, heads.detections_per_img
        results = []
        model.eval()
        try:
            detector.transform.min_size = (800,)
            heads.score_thresh, heads.detections_per_img = threshold, 300
            for position, image_id in enumerate(self.ids, 1):
                with Image.open(self.images / self.filenames[image_id]) as image:
                    prediction = detector([pil_rgb_tensor(image).to(device)])[0]
                predicted_labels = prediction["labels"].tolist()
                selected = [j for j, label in enumerate(predicted_labels)
                            if label in supported_labels]
                if selected:
                    selected_tensor = torch.as_tensor(selected, device=prediction["labels"].device)
                    boxes = prediction["boxes"][selected_tensor].cpu().tolist()
                    scores = prediction["scores"][selected_tensor].cpu().tolist()
                    masks = prediction["masks"][selected_tensor, 0].cpu()
                    del selected_tensor
                    # Drop the full detector output before encoding CPU masks;
                    # this releases unsupported classes' prediction tensors.
                    del prediction
                    for j, output_index in enumerate(selected):
                        label = predicted_labels[output_index]
                        mask = (masks[j] >= 0.5).byte().numpy()
                        x1, y1, x2, y2 = boxes[j]
                        results.append({"image_id": image_id, "category_id": label_to_id[label],
                                        "score": scores[j], "bbox": [x1, y1, x2 - x1, y2 - y1],
                                        "segmentation": mask_utils.encode(np.asfortranarray(mask))})
                    del boxes, scores, masks
                else:
                    del prediction
                if position % 128 == 0:
                    print(f"LVIS validation inference {position}/{len(self.ids)}", flush=True)
                    if device.type == "mps":
                        torch.mps.synchronize()
                        torch.mps.empty_cache()
        finally:
            detector.transform.min_size = old_size
            heads.score_thresh, heads.detections_per_img = old_threshold, old_limit
        return {"evaluator": "lvis-api", "images": len(self.ids), "detections": len(results),
                "evaluated_categories": len(self.gt.cats), "shared_categories": len(self.shared),
                "supported_categories": len(self.support),
                "supported_shared_categories": len(self.shared.intersection(self.support)),
                "score_threshold": threshold, "max_detections_per_image": 300,
                **self.score(results, "bbox"), **self.score(results, "segm")}

"""
Loads a checkpoint, runs the LVIS evaluation and selects the requested summary scope (shared, new or all) and then if requested it saves a JSON report of the eval
"""
def evaluate_lvis_command(args: argparse.Namespace) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    device = choose_device(args.device)
    model = model_from_checkpoint(checkpoint).to(device)
    saved = checkpoint.get("lvis_validation", {})
    ids = saved.get("image_ids") if args.max_images is None else None
    if args.val_image_ids:
        ids = json.loads(args.val_image_ids.read_text())
    validation = LVISValidation(args.annotations, args.images,
                                100 if args.max_images is None else args.max_images, ids)
    threshold = (args.score_threshold if args.score_threshold is not None
                 else saved.get("score_threshold", 0.05))
    metrics = validation.evaluate(model, checkpoint["category_names"], device, threshold)
    scope = "lvis" if args.category_scope == "all" else args.category_scope
    report = {"checkpoint": str(args.checkpoint), **metrics, "image_ids": validation.ids,
              "category_scope": args.category_scope}
    # Preserve the original CLI summary keys for callers that select a scope.
    for key in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"):
        report["mask_" + key] = metrics[f"{scope}_mask_{key.lower()}"]
    report["evaluated_category_count"] = {"all": len(validation.gt.cats),
        "shared": len(validation.shared), "new": len(validation.gt.cats) - len(validation.shared)
    }[args.category_scope]
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")

"""
Moves LVIS/COCO replay images and target tensors to the selected device
"""
def lvis_batch_to_device(images: list[Tensor], targets: list[dict[str, Tensor]],
                         device: torch.device) -> tuple[list[Tensor], list[dict[str, Tensor]]]:
    """Transfer the inputs consumed by the detector for LVIS and COCO replay."""
    non_blocking = device.type == "cuda"
    images = [image.to(device, non_blocking=non_blocking) for image in images]
    fields = ("boxes", "labels", "masks", "known_category_mask", "not_exhaustive_mask")
    targets = [{key: target[key].to(device, non_blocking=non_blocking) for key in fields}
               for target in targets]
    return images, targets

"""
Builds AdamW parameter groups for LVISD fine tuning. Gradient hooks help prevent selected rows from straying too far
while other trainable parameters use their configured learning rates from the input.
"""
def lvis_transfer_optimizer(model: MultiTaskSegmenter, fixed_labels: list[int],
                            new_lr: float, detector_lr: float,
                            classifier_lr: float | None = None) -> torch.optim.AdamW:
    """Freeze transferred output rows exactly while learning the other rows with AdamW."""
    heads = model.detector.roi_heads
    outputs = (heads.box_predictor.cls_score, heads.box_predictor.bbox_pred,
               heads.mask_predictor.mask_fcn_logits)
    output_params = []
    for layer in outputs:
        rows = torch.tensor(fixed_labels, device=layer.weight.device, dtype=torch.long)
        if layer is heads.box_predictor.bbox_pred:
            rows = (4 * rows[:, None] + torch.arange(4, device=rows.device)).flatten()
        for param in layer.parameters():
            param.register_hook(lambda grad, rows=rows: grad.index_fill(0, rows, 0))
            output_params.append(param)
    row_params = {id(param) for param in output_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in row_params]
    # Zero gradient alone does not stop AdamW's decoupled weight decay. This
    # group starts with fresh moments, or resumes the same immutable row mask.
    groups = []
    if classifier_lr is not None and classifier_lr != new_lr:
        classifier = list(heads.box_predictor.cls_score.parameters())
        classifier_ids = {id(p) for p in classifier}
        groups.append({"params": classifier, "lr": classifier_lr, "weight_decay": 0.0})
        output_params = [p for p in output_params if id(p) not in classifier_ids]
    groups.append({"params": output_params, "lr": new_lr, "weight_decay": 0.0})
    groups.append({"params": other_params, "lr": detector_lr, "weight_decay": 1e-4})
    return torch.optim.AdamW(groups)

"""
Runs the fine tuning for LVIS. It can resume from an optimizer state and intitialize from COCO or LVIS checkpoint.
It freezes selected class rows or the backbone. It uses multi scale image resizing and mixes in COCO detection and DUTS saliency replay
The nested validate helper measures saliecny retention and LVIS preformance. The passes_retention_guard checks that the existing preformance hasnt
deteriorated too much. meets_new_ap_floors checks the minimum AP for new categories, and epoch samples prepares repeat factor sampled indecies for an epoch
It saves latest and eligible best checkpoints.
"""
def train_lvis(args: argparse.Namespace) -> None:
    """Train the LVIS detector with long-tail sampling and optional replay."""
    device = choose_device(args.device)
    output = args.output.expanduser()
    best_output = args.best_output.expanduser() if args.best_output else output.with_name(
        f"{output.stem}_best{output.suffix or '.pt'}")
    if output.resolve() == best_output.resolve():
        raise ValueError("--output and --best-output must be different")
    for rate in (args.lr, args.new_class_lr, args.new_classifier_lr):
        if rate is not None and (not math.isfinite(rate) or rate <= 0):
            raise ValueError("Learning rates must be finite and positive")
    if args.new_class_bias is not None and not math.isfinite(args.new_class_bias):
        raise ValueError("New class bias must be finite")
    for floor in (args.min_new_mask_ap, args.min_new_box_ap):
        if floor is not None and not 0 <= floor <= 1:
            raise ValueError("New-category AP floors must be between 0 and 1")
    if args.init_checkpoint:
        for destination in (output, best_output):
            if destination.expanduser().resolve() == args.init_checkpoint.expanduser().resolve():
                raise ValueError("Choose output paths distinct from the initialization checkpoint")
    if args.coco_replay_interval < 1:
        raise ValueError("--coco-replay-interval must be at least 1")
    if args.rfs_frequency_threshold < 0:
        raise ValueError("--rfs-frequency-threshold cannot be negative")
    if args.max_batches_per_epoch < 0:
        raise ValueError("--max-batches-per-epoch must be nonnegative")
    if args.max_coco_replay_images < 0:
        raise ValueError("--max-coco-replay-images cannot be negative")
    if args.max_val_images < 0 or args.max_duts_val_images < 0:
        raise ValueError("Validation image limits cannot be negative")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.validation_batch_size < 1:
        raise ValueError("--validation-batch-size must be positive")
    if not 0.0 <= args.validation_score_threshold < 1.0:
        raise ValueError("--validation-score-threshold must be in [0, 1)")
    if args.no_regression_tolerance < 0:
        raise ValueError("--no-regression-tolerance cannot be negative")
    if args.grad_clip_norm < 0:
        raise ValueError("--grad-clip-norm cannot be negative")
    if not args.multi_scale_sizes or any(size < 32 for size in args.multi_scale_sizes):
        raise ValueError("--multi-scale-sizes must contain positive sizes of at least 32")
    dataset = LVISDetectionDataset(args.images, args.annotations, args.max_train_images)
    if len(dataset) == 0:
        raise ValueError("No LVIS training images were found under --images")
    if not args.duts_val_root.is_dir():
        raise FileNotFoundError(
            f"DUTS validation folder not found: {args.duts_val_root}; "
            "pass --duts-val-root to a held-out DUTS-TE directory"
        )
    if not args.lvis_val_images.is_dir() or not args.lvis_val_annotations.is_file():
        raise FileNotFoundError(
            "LVIS validation files not found; pass --lvis-val-images and "
            "--lvis-val-annotations for the held-out validation split"
        )
    duts_val = PairedSaliencyDataset(args.duts_val_root)
    if args.max_duts_val_images > 0:
        duts_val.pairs = duts_val.pairs[:args.max_duts_val_images]
    val_loader = DataLoader(
        duts_val, batch_size=args.validation_batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_duts,
    )
    if args.coco_replay_images is not None and args.coco_replay_annotations is not None:
        coco_source = COCODetectionDataset(
            args.coco_replay_images, args.coco_replay_annotations,
            max_images=args.max_coco_replay_images, seed=args.seed,
        )
        coco_replay = COCOToLVISReplayDataset(coco_source, dataset.category_names)
        if len(coco_replay) == 0:
            raise ValueError("COCO replay contains no usable images")
    elif args.coco_replay_images is not None or args.coco_replay_annotations is not None:
        raise ValueError("Provide both --coco-replay-images and --coco-replay-annotations")
    else:
        coco_replay = None
        print("Warning: COCO detection replay is disabled; prior COCO categories may be forgotten.",
              flush=True)
    if args.resume and args.init_checkpoint:
        raise ValueError("Use either --resume or --init-checkpoint, not both")
    dataset_fingerprint = hashlib.sha256(
        ",".join(str(i) for i in dataset.ids).encode("ascii")
    ).hexdigest()
    coco_replay_fingerprint = (
        hashlib.sha256(",".join(str(i) for i in coco_replay.coco.ids).encode("ascii")).hexdigest()
        if coco_replay else None
    )
    checkpoint = None
    transfer_policy = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("phase") != "lvis":
            raise ValueError("--resume must point to an LVIS training checkpoint")
        if int(checkpoint.get("num_classes", 0)) != len(dataset.category_names) + 1:
            raise ValueError("Resume checkpoint class count does not match the LVIS annotation file")
        if checkpoint.get("max_batches_per_epoch", 0) != args.max_batches_per_epoch:
            raise ValueError("Resume with the original --max-batches-per-epoch setting")
        saved_fingerprint = checkpoint.get("dataset_fingerprint")
        if saved_fingerprint and saved_fingerprint != dataset_fingerprint:
            raise ValueError("The current image subset differs from the checkpoint's subset")
        if checkpoint.get("batch_size") is not None and int(checkpoint["batch_size"]) != args.batch_size:
            raise ValueError("Resume with the same --batch-size used by the checkpoint")
        if checkpoint.get("sampler_seed") is not None and int(checkpoint["sampler_seed"]) != args.seed:
            raise ValueError("Resume with the same --seed used by the checkpoint")
        if checkpoint.get("rfs_frequency_threshold") != args.rfs_frequency_threshold:
            raise ValueError("Resume with the same --rfs-frequency-threshold used by the checkpoint")
        if checkpoint.get("multi_scale_sizes") != list(args.multi_scale_sizes):
            raise ValueError("Resume with the same --multi-scale-sizes used by the checkpoint")
        if checkpoint.get("coco_replay_fingerprint") != coco_replay_fingerprint:
            raise ValueError("Resume with the same COCO replay dataset used by the checkpoint")
        if int(checkpoint.get("next_batch", 0)) > 0 and checkpoint.get("sampler_version") != 2:
            raise ValueError(
                "This mid-epoch checkpoint used the older replacement sampler; resume from "
                "an epoch-end checkpoint or restart from --init-checkpoint"
            )
        if not checkpoint.get("optimizer_state"):
            raise ValueError("--resume requires a latest checkpoint with optimizer state")
        if checkpoint["category_names"] != dataset.category_names or checkpoint["category_ids"] != dataset.category_ids:
            raise ValueError("Resume checkpoint category mapping differs from the LVIS annotations")
        transfer_policy = checkpoint.get("transfer_policy")
        previous_floors = checkpoint.get("new_ap_floors", {})
        if args.min_new_mask_ap is None:
            args.min_new_mask_ap = previous_floors.get("mask")
        if args.min_new_box_ap is None:
            args.min_new_box_ap = previous_floors.get("box")
        model = model_from_checkpoint(checkpoint)
        print(f"Resuming model/optimizer from {args.resume} at epoch "
              f"{checkpoint.get('train_epoch', 0)}, batch {checkpoint.get('next_batch', 0)}")
    elif args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model = model_from_checkpoint(checkpoint)
        if checkpoint.get("phase") == "lvis":
            if args.train_category_names is None:
                raise ValueError("When initializing from an LVIS checkpoint, provide "
                                 "--train-category-names to restrict updates to selected class rows")
            if (checkpoint.get("category_names") != dataset.category_names
                    or checkpoint.get("category_ids") != dataset.category_ids):
                raise ValueError("The training annotation categories must match the LVIS checkpoint")
            requested_names = {canonical_category_name(name) for name in args.train_category_names}
            train_labels = {
                int(label) for label, name in dataset.category_names.items()
                if canonical_category_name(name) in requested_names
            }
            found_names = {canonical_category_name(dataset.category_names[label]) for label in train_labels}
            missing_names = requested_names - found_names
            if missing_names:
                raise ValueError("Requested training categories are missing from the checkpoint: "
                                 + ", ".join(sorted(missing_names)))
            if not train_labels:
                raise ValueError("--train-category-names did not match any LVIS category")
            all_labels = set(range(len(dataset.category_names) + 1))
            transfer_policy = {
                "fixed_labels": sorted(all_labels - train_labels),
                "new_lr": args.new_class_lr if args.new_class_lr is not None else 1e-4,
                "detector_lr": args.lr if args.lr is not None else 1e-6,
                "new_class_bias": args.new_class_bias if args.new_class_bias is not None else -6.0,
                "unfreeze_backbone": args.unfreeze_backbone,
                "unfreeze_saliency_head": args.unfreeze_saliency_head,
            }
            transfer_policy["classifier_lr"] = (
                args.new_classifier_lr if args.new_classifier_lr is not None
                else transfer_policy["new_lr"]
            )
            print(f"Initialized from LVIS checkpoint {args.init_checkpoint}; only these "
                  f"category rows are trainable: "
                  f"{', '.join(dataset.category_names[label] for label in sorted(train_labels))}.")
        else:
            if args.train_category_names is not None:
                raise ValueError("--train-category-names is only for selected-row tuning from an LVIS checkpoint")
            old_count = model.detector.roi_heads.box_predictor.cls_score.out_features
            matches = transferred_category_rows(checkpoint.get("category_names", {}), dataset.category_names, old_count)
            transfer_policy = {"fixed_labels": sorted({0, *(dst for _, dst in matches)}),
                               "new_lr": args.new_class_lr if args.new_class_lr is not None else 1e-4,
                               "detector_lr": args.lr if args.lr is not None else 1e-6,
                               "new_class_bias": args.new_class_bias if args.new_class_bias is not None else -6.0,
                               "unfreeze_backbone": args.unfreeze_backbone,
                               "unfreeze_saliency_head": args.unfreeze_saliency_head}
            transfer_policy["classifier_lr"] = (args.new_classifier_lr if args.new_classifier_lr is not None
                                                else transfer_policy["new_lr"])
            copied = expand_detector_for_lvis(
                model, len(dataset.category_names) + 1, dataset.category_names,
                checkpoint.get("category_names", {}), new_class_bias=transfer_policy["new_class_bias"],
                initialize_geometry=True)
            print(f"Initialized LVIS model from {args.init_checkpoint}; transferred shared features "
                  f"and {copied} matching COCO category classifiers.")
    else:
        model = MultiTaskSegmenter(pretrained_coco=False, num_classes=len(dataset.category_names) + 1)
    initialization_checkpoint = (
        str(args.init_checkpoint) if args.init_checkpoint
        else (checkpoint.get("init_checkpoint") if checkpoint else None)
    )
    if args.resume:
        saved_bn = checkpoint.get("freeze_backbone_bn_stats", False)
        if args.freeze_backbone_bn_stats and not saved_bn:
            raise ValueError("Resume with the original backbone BatchNorm setting")
        args.freeze_backbone_bn_stats = saved_bn
    if args.resume and transfer_policy:
        transfer_policy.setdefault("classifier_lr", transfer_policy["new_lr"])
        for supplied, key in ((args.lr, "detector_lr"), (args.new_class_lr, "new_lr"),
                              (args.new_class_bias, "new_class_bias"), (args.new_classifier_lr, "classifier_lr")):
            if supplied is not None and supplied != transfer_policy[key]:
                raise ValueError(f"Resume setting differs from the saved {key}")
        if args.unfreeze_backbone and not transfer_policy["unfreeze_backbone"]:
            raise ValueError("The backbone was frozen in the resumed checkpoint")
        args.unfreeze_backbone = transfer_policy["unfreeze_backbone"]
        saved_head = transfer_policy.get("unfreeze_saliency_head", False)
        if args.unfreeze_saliency_head and not saved_head:
            raise ValueError("The saliency head was frozen in the resumed checkpoint")
        args.unfreeze_saliency_head = saved_head
    if not transfer_policy and any(v is not None for v in (args.new_class_lr, args.new_classifier_lr, args.new_class_bias)):
        raise ValueError("Row-specific settings require transfer from a pre-LVIS checkpoint")
    install_federated_roi_heads(model)
    if not args.unfreeze_backbone:
        for parameter in model.detector.backbone.parameters():
            parameter.requires_grad_(False)
        print("Shared detector/saliency backbone frozen for stable LVIS fine-tuning.", flush=True)
    model.to(device)
    if transfer_policy:
        model.saliency_head.requires_grad_(args.unfreeze_saliency_head)
        optimizer = lvis_transfer_optimizer(model, transfer_policy["fixed_labels"],
                                            transfer_policy["new_lr"], transfer_policy["detector_lr"],
                                            transfer_policy["classifier_lr"])
        print(f"LVIS transfer: {len(transfer_policy['fixed_labels'])} fixed output labels including background; "
              f"new classifier lr={transfer_policy['classifier_lr']:g}, new box/mask lr={transfer_policy['new_lr']:g}, other detector lr={transfer_policy['detector_lr']:g}, "
              f"saliency head {'trainable' if args.unfreeze_saliency_head else 'frozen'}.", flush=True)
    else:
        # Keep the original parameter layout and moments for legacy runs.
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr if args.lr is not None else 1e-5,
                                      weight_decay=1e-4)
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    # A tuple makes torchvision randomly select a short-side size during training.
    model.detector.transform.min_size = tuple(args.multi_scale_sizes)
    replay_loader = None
    if args.duts_root and (not transfer_policy or args.unfreeze_backbone or args.unfreeze_saliency_head):
        duts = DUTSDataset(args.duts_root)
        if args.max_duts_images > 0:
            duts.pairs = duts.pairs[:args.max_duts_images]
        # DUTS shuffling and worker seeds must not perturb detector sampling in A/B runs.
        replay_options = {"num_workers": args.workers, "collate_fn": collate_duts,
                          "generator": torch.Generator().manual_seed(args.seed + 200000)}
        if args.workers > 0:
            replay_options.update(persistent_workers=True, prefetch_factor=1)
        replay_loader = DataLoader(AugmentedSaliencySubset(duts), batch_size=args.batch_size,
                                   shuffle=True, **replay_options)
    repeat_weights = lvis_repeat_factor_weights(dataset, args.rfs_frequency_threshold)
    print(f"LVIS repeat-factor sampling: threshold={args.rfs_frequency_threshold:g}, "
          f"image weights {float(repeat_weights.min()):.2f}–{float(repeat_weights.max()):.2f}.",
          flush=True)
    if coco_replay:
        print(f"COCO detection replay: {len(coco_replay)} images, "
              f"{len(coco_replay.coco_id_to_lvis_label)} mapped categories, "
              f"every {args.coco_replay_interval} LVIS batches.", flush=True)

    saved_validation = checkpoint.get("lvis_validation", {}) if args.resume else {}
    image_ids = saved_validation.get("image_ids")
    if args.val_image_ids:
        requested_ids = json.loads(args.val_image_ids.read_text())
        if image_ids is not None and sorted(requested_ids) != image_ids:
            raise ValueError("The validation manifest differs from the resumed checkpoint")
        image_ids = requested_ids
    validation = LVISValidation(args.lvis_val_annotations, args.lvis_val_images,
                                args.max_val_images, image_ids)
    validation_config = {"image_ids": validation.ids,
                         "score_threshold": args.validation_score_threshold}
    if saved_validation and saved_validation != validation_config:
        raise ValueError("Resume with the original LVIS validation settings")

    def validate(candidate: MultiTaskSegmenter, names: dict[int, str]) -> dict[str, Any]:
        loss, iou = evaluate_saliency(candidate, val_loader, device)
        return {"duts_val_loss": loss, "duts_val_iou": iou,
                **validation.evaluate(candidate, names, device, args.validation_score_threshold)}

    initial_metrics = checkpoint.get("expanded_baseline") if saved_validation else None
    retention_metrics = checkpoint.get("retention_baseline") if saved_validation else None
    baseline_stage = checkpoint.get("baseline_stage") if saved_validation else None
    if initial_metrics is None:
        # Keep the original COCO retention guard as well as measuring the
        # expanded LVIS head before optimization on exactly the same images.
        base = None
        if initialization_checkpoint and Path(initialization_checkpoint).is_file():
            source = (checkpoint if args.init_checkpoint else torch.load(
                initialization_checkpoint, map_location="cpu", weights_only=False))
            base = model_from_checkpoint(source).to(device)
            retention_metrics = validate(base, source["category_names"])
        baseline_stage = "before_first_update"
        if args.resume and base is not None:
            # Older checkpoints did not store pre-update metrics.
            base.cpu()
            expand_detector_for_lvis(base, len(dataset.category_names) + 1,
                                     dataset.category_names, source["category_names"])
            initial_metrics = validate(base.to(device), dataset.category_names)
            baseline_stage = "reconstructed_from_initialization"
        else:
            if args.resume:
                baseline_stage = "legacy_resume_start"
            initial_metrics = validate(model, dataset.category_names)
        del base
    retention_metrics = retention_metrics or initial_metrics
    baseline_saliency = {key: retention_metrics[key] for key in ("duts_val_loss", "duts_val_iou")}
    validation_state = {"freeze_backbone_bn_stats": args.freeze_backbone_bn_stats,
                        "max_batches_per_epoch": args.max_batches_per_epoch,
                        "new_ap_floors": {"mask": args.min_new_mask_ap, "box": args.min_new_box_ap},
                        "transfer_policy": transfer_policy, "lvis_validation": validation_config, "expanded_baseline": initial_metrics,
                        "retention_baseline": retention_metrics, "baseline_stage": baseline_stage}
    print(json.dumps({"initial_checkpoint": initialization_checkpoint, "baseline_stage": baseline_stage,
                      "baseline_validation": initial_metrics,
                      "retention_shared_mask_ap": retention_metrics["shared_mask_ap"]}, indent=2),
          flush=True)
    manifest = output.with_suffix(".val-image-ids.json")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(validation.ids) + "\n")
    print(f"LVIS validation image IDs: {manifest}", flush=True)

    def passes_retention_guard(metrics: dict[str, Any]) -> bool:
        quality_metrics = ("duts_val_iou", "shared_mask_ap", "shared_mask_ap50", "shared_mask_ap75",
                           "shared_box_ap", "shared_box_ap50", "shared_box_ap75")
        return (metrics["duts_val_loss"] <= retention_metrics["duts_val_loss"] + args.no_regression_tolerance
                and all(metrics[key] >= retention_metrics[key] - args.no_regression_tolerance
                        for key in quality_metrics))

    def meets_new_ap_floors(metrics: dict[str, Any]) -> bool:
        return ((args.min_new_mask_ap is None or metrics["new_mask_ap"] >= args.min_new_mask_ap)
                and (args.min_new_box_ap is None or metrics["new_box_ap"] >= args.min_new_box_ap))

    best_validation = checkpoint.get("best_validation_metrics") if args.resume else None
    if best_validation and best_validation.get("evaluator") != "lvis-api":
        # Scores from the old COCO proxy cannot be ranked against LVIS AP.
        previous_best = Path(checkpoint.get("best_checkpoint_path") or best_output)
        best_validation = None
        if previous_best.is_file():
            old = torch.load(previous_best, map_location="cpu", weights_only=False)
            best_validation = validate(model_from_checkpoint(old).to(device), old["category_names"])
            del old
    if best_validation and not (passes_retention_guard(best_validation) and meets_new_ap_floors(best_validation)):
        best_validation = None
    if best_validation:
        best_rank = (
            float(best_validation.get("lvis_mask_ap", -1.0)),
            float(best_validation.get("lvis_mask_ap50", -1.0)),
            float(best_validation.get("lvis_mask_ap75", -1.0)),
            float(best_validation.get("shared_mask_ap", -1.0)),
            float(best_validation.get("shared_mask_ap50", -1.0)),
            float(best_validation.get("shared_mask_ap75", -1.0)),
            float(best_validation.get("duts_val_iou", -1.0)),
            -float(best_validation.get("duts_val_loss", float("inf"))),
        )
    else:
        best_rank = (float("-inf"),) * 8
    # An initialization checkpoint supplies weights, not a training position.
    # Only --resume should continue from its saved epoch/batch; otherwise a
    # completed LVIS checkpoint with train_epoch=1 would skip a one-epoch run.
    start_epoch = int(checkpoint.get("train_epoch", 0)) if args.resume and checkpoint else 0
    resume_batch = int(checkpoint.get("next_batch", 0)) if args.resume and checkpoint else 0
    if args.resume and start_epoch >= args.epochs:
        raise ValueError(
            f"--epochs ({args.epochs}) must exceed the resumed checkpoint epoch "
            f"({start_epoch}); use a larger total epoch count to continue training"
        )

    def epoch_samples(epoch: int) -> list[int]:
        indices = lvis_repeat_factor_indices(repeat_weights, args.seed + epoch)
        if args.max_batches_per_epoch:
            return indices[:args.max_batches_per_epoch * args.batch_size]
        return indices

    for epoch in range(start_epoch, args.epochs):
        first_batch = resume_batch if epoch == start_epoch else 0
        epoch_indices = epoch_samples(epoch)
        batches_per_epoch = math.ceil(len(epoch_indices) / args.batch_size)
        sample_start = first_batch * args.batch_size
        if first_batch > batches_per_epoch:
            raise ValueError("Resume batch is past the end of this epoch; checkpoint may be incomplete")
        loader_options = {"batch_size": args.batch_size, "sampler": epoch_indices[sample_start:],
                          "num_workers": args.workers, "collate_fn": collate_coco,
                          "pin_memory": device.type == "cuda"}
        if args.workers > 0:
            loader_options.update(persistent_workers=True, prefetch_factor=1)
        loader = DataLoader(dataset, **loader_options)
        replay_iter = iter(replay_loader) if replay_loader else None
        coco_replay_iter = None
        if coco_replay:
            replay_batch_ids = [i for i in range(batches_per_epoch)
                                if i % args.coco_replay_interval == 0]
            replay_batches_to_skip = sum(i < first_batch for i in replay_batch_ids)
            replay_batches_remaining = len(replay_batch_ids) - replay_batches_to_skip
            replay_generator = torch.Generator().manual_seed(args.seed + 100000 + epoch)
            replay_indices: list[int] = []
            replay_samples_needed = (replay_batches_to_skip + replay_batches_remaining) * args.batch_size
            while len(replay_indices) < replay_samples_needed:
                replay_indices.extend(
                    torch.randperm(len(coco_replay), generator=replay_generator).tolist()
                )
            replay_indices = replay_indices[
                replay_batches_to_skip * args.batch_size:
                replay_samples_needed
            ]
            coco_options = {"batch_size": args.batch_size, "sampler": replay_indices,
                            "num_workers": args.workers, "collate_fn": collate_coco,
                            "pin_memory": device.type == "cuda"}
            if args.workers > 0:
                coco_options.update(persistent_workers=True, prefetch_factor=1)
            coco_replay_iter = iter(DataLoader(coco_replay, **coco_options))
        model.train()
        if not args.unfreeze_backbone:
            # requires_grad=False freezes parameters, but BatchNorm running
            # means/variances are buffers that still update in train mode.
            # Keep the shared backbone in eval mode to preserve its pretrained
            # feature distribution for both saliency and COCO detection.
            model.detector.backbone.eval()
        if args.unfreeze_backbone and args.freeze_backbone_bn_stats:
            for module in model.detector.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        running_loss = torch.zeros((), device=device)
        running_batches = 0
        for local_index, (images, targets) in enumerate(loader):
            batch_index = first_batch + local_index
            images, targets = lvis_batch_to_device(images, targets, device)
            optimizer.zero_grad(set_to_none=True)
            lvis_loss = sum(model.detector(images, targets).values())
            lvis_loss.backward()
            total_loss = lvis_loss.detach()
            if coco_replay_iter is not None and batch_index % args.coco_replay_interval == 0:
                try:
                    coco_images, coco_targets = next(coco_replay_iter)
                except StopIteration as exc:
                    raise RuntimeError("COCO replay iterator ended before the LVIS epoch finished") from exc
                coco_images, coco_targets = lvis_batch_to_device(coco_images, coco_targets, device)
                coco_loss = sum(model.detector(coco_images, coco_targets).values())
                weighted_coco_loss = args.coco_replay_weight * coco_loss
                weighted_coco_loss.backward()
                total_loss = total_loss + weighted_coco_loss.detach()
            if replay_loader and batch_index % args.replay_interval == 0:
                try:
                    replay_images, replay_masks = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    replay_images, replay_masks = next(replay_iter)
                logits = model.forward_saliency([x.to(device) for x in replay_images])
                weighted_saliency_loss = args.replay_weight * saliency_loss(
                    logits, replay_masks.to(device)
                )
                weighted_saliency_loss.backward()
                total_loss = total_loss + weighted_saliency_loss.detach()
            if args.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()
            running_loss.add_(total_loss)
            running_batches += 1
            next_batch = batch_index + 1
            if next_batch % 100 == 0:
                average = float((running_loss / max(1, running_batches)).cpu())
                print(f"LVIS epoch {epoch + 1}/{args.epochs}: batch {next_batch}/"
                      f"{batches_per_epoch} loss={average:.4f}", flush=True)
                running_loss.zero_()
                running_batches = 0
            if args.checkpoint_every > 0 and next_batch % args.checkpoint_every == 0:
                save_checkpoint(
                    output, model, dataset.category_names, epoch, "lvis",
                    num_classes=len(dataset.category_names) + 1,
                    category_ids=dataset.category_ids, optimizer=optimizer,
                    resume_state={**validation_state, "train_epoch": epoch, "next_batch": next_batch,
                                  "sampler_version": 2,
                                  "dataset_fingerprint": dataset_fingerprint,
                                  "batch_size": args.batch_size, "sampler_seed": args.seed,
                                  "rfs_frequency_threshold": args.rfs_frequency_threshold,
                                  "multi_scale_sizes": list(args.multi_scale_sizes),
                                  "coco_replay_fingerprint": coco_replay_fingerprint,
                                  "init_checkpoint": initialization_checkpoint,
                                  "best_validation_metrics": best_validation,
                                  "best_checkpoint_path": str(best_output.resolve())},
                )
                print(f"Saved resumable checkpoint at epoch {epoch + 1}, batch {next_batch}.", flush=True)
        validation_metrics = validate(model, dataset.category_names)
        duts_val_loss = validation_metrics["duts_val_loss"]
        duts_val_iou = validation_metrics["duts_val_iou"]
        passes_no_regression_guard = passes_retention_guard(validation_metrics)
        candidate_rank = (
            float(validation_metrics["lvis_mask_ap"]),
            float(validation_metrics["lvis_mask_ap50"]),
            float(validation_metrics["lvis_mask_ap75"]),
            float(validation_metrics["shared_mask_ap"]),
            float(validation_metrics["shared_mask_ap50"]),
            float(validation_metrics["shared_mask_ap75"]),
            float(duts_val_iou),
            -float(duts_val_loss),
        )
        passes_new_ap = meets_new_ap_floors(validation_metrics)
        if passes_no_regression_guard and passes_new_ap and candidate_rank > best_rank:
            best_rank = candidate_rank
            best_validation = validation_metrics
            save_checkpoint(
                best_output, model, dataset.category_names, epoch + 1, "lvis",
                num_classes=len(dataset.category_names) + 1,
                category_ids=dataset.category_ids,
                resume_state={**validation_state,
                    "init_checkpoint": initialization_checkpoint,
                    "validation_metrics": validation_metrics,
                    "best_validation_metrics": validation_metrics,
                    "selected_by": "highest LVIS mask AP meeting DUTS and shared box/mask retention guards and configured new-category AP floors",
                },
            )
            print(f"Saved no-regression best checkpoint: {best_output.resolve()}", flush=True)
        elif not passes_no_regression_guard:
            print("Epoch checkpoint did not pass the no-regression guard; best checkpoint unchanged.",
                  flush=True)
        print(json.dumps({"epoch": epoch + 1, "validation": validation_metrics,
                          "baseline_saliency": baseline_saliency,
                          "baseline_shared_mask_ap": retention_metrics["shared_mask_ap"],
                          "passed_no_regression_guard": passes_no_regression_guard,
                          "met_new_ap_floors": passes_new_ap},
                         indent=2), flush=True)

        save_checkpoint(output, model, dataset.category_names, epoch + 1, "lvis",
                        num_classes=len(dataset.category_names) + 1,
                        category_ids=dataset.category_ids, optimizer=optimizer,
                        resume_state={**validation_state, "train_epoch": epoch + 1, "next_batch": 0,
                                      "sampler_version": 2,
                                      "dataset_fingerprint": dataset_fingerprint,
                                      "batch_size": args.batch_size, "sampler_seed": args.seed,
                                      "rfs_frequency_threshold": args.rfs_frequency_threshold,
                                      "multi_scale_sizes": list(args.multi_scale_sizes),
                                      "coco_replay_fingerprint": coco_replay_fingerprint,
                                      "init_checkpoint": initialization_checkpoint,
                                      "validation_metrics": validation_metrics,
                                      "best_validation_metrics": best_validation,
                                      "best_checkpoint_path": str(best_output.resolve())})
        print(f"Saved epoch-end checkpoint {epoch + 1}/{args.epochs}: {output.resolve()}", flush=True)
        resume_batch = 0
    print(f"Saved LVIS checkpoint: {output.resolve()}")
    if best_validation is not None and best_output.is_file():
        print(f"Best validation checkpoint: {best_output.resolve()}")
    else:
        print("No eligible best LVIS checkpoint. Retain the initialization checkpoint.")

"""
Runs a two stage training. First on DUTS then it trains its names instance segmentation on COCO while 
replaying DUTS examples periodically to help preserve the preformance
"""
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
        AugmentedSaliencySubset(duts_train), batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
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

"""
Resizes an image for the saliency branch, then pads to the dimensions divisible by 32
"""
def padded_saliency_input(image: Image.Image, short_side: int = 512,
                          max_side: int = 768) -> tuple[Tensor, tuple[int, int]]:
    w, h = image.size
    scale = min(short_side / min(w, h), max_side / max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    tensor = pil_rgb_tensor(image.resize((nw, nh), Image.Resampling.BILINEAR))
    padded_h, padded_w = math.ceil(nh / 32) * 32, math.ceil(nw / 32) * 32
    padded = tensor.new_zeros((3, padded_h, padded_w))
    padded[:, :nh, :nw] = tensor
    return padded, (nh, nw)

"""
Runs the saliency branch and resizes its probability map back to the orignial imagesize
"""
def resized_for_saliency(image: Image.Image, short_side: int = 512,
                         max_side: int = 768) -> Tensor:
    """Return the padded input for callers that only need the model tensor."""
    return padded_saliency_input(image, short_side, max_side)[0]

"""
Runs the saliency branch and resizes its probablilty map back to the original image size
"""
@torch.inference_mode()
def saliency_probability(model: MultiTaskSegmenter, device: torch.device,
                         image: Image.Image) -> Tensor:
    padded, (height, width) = padded_saliency_input(image)
    logits = model.forward_saliency([padded.to(device)])
    probability = logits[:, :, :height, :width].sigmoid()
    return F.interpolate(probability, size=(image.height, image.width),
                         mode="bilinear", align_corners=False)[0, 0]

"""
Loads a checkpoint and image, saves the saliency probability map and theshold saliency mask
it then runs Mask R-CNN and writes each named instance mask plus instance.JSON
These two branches produce seperate outputs.
"""
@torch.inference_mode()
def predict(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(checkpoint)
    model.to(device).eval()
    names = {int(k): v for k, v in checkpoint.get("category_names", {}).items()}
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    original_tensor = pil_rgb_tensor(image).to(device)
    prob = saliency_probability(model, device, image).cpu().numpy()
    probability_u8 = (prob * 255).astype(np.uint8)
    binary_u8 = (prob >= args.saliency_threshold).astype(np.uint8) * 255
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

"""
Defines the command line interface and dispatches to train, train-lvis, predict, evaluate, evaluate sampoles, evaluate coco, or evaluate lvis
"""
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

    eval_parser = commands.add_parser(
        "evaluate", help="score saliency on held-out DUTS-TE reference masks"
    )
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--duts-test-root", type=Path, required=True,
                             help="DUTS-TE folder containing DUTS-TE-Image and DUTS-TE-Mask")
    eval_parser.add_argument("--threshold", type=float, default=0.5)
    eval_parser.add_argument("--batch-size", type=int, default=2)
    eval_parser.add_argument("--workers", type=int, default=0)
    eval_parser.add_argument("--max-images", type=int, default=128,
                             help="quick evaluation limit; use 0 for all DUTS-TE images")
    eval_parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    eval_parser.add_argument("--report", type=Path,
                             help="optional path to save the metrics as JSON")
    eval_parser.set_defaults(func=evaluate_command)

    samples_parser = commands.add_parser(
        "evaluate-samples", help="score saliency against hand-drawn evaluation masks"
    )
    samples_parser.add_argument("--checkpoint", type=Path, required=True)
    samples_parser.add_argument("--samples-root", type=Path, default=Path("evaluation_samples"))
    samples_parser.add_argument("--thresholds", default="0.25,0.35,0.45,0.5,0.55,0.65,0.75")
    samples_parser.add_argument("--device", default="auto")
    samples_parser.add_argument("--report", type=Path)
    samples_parser.set_defaults(func=evaluate_samples_command)

    coco_eval_parser = commands.add_parser(
        "evaluate-coco", help="score named instance masks on COCO validation annotations"
    )
    coco_eval_parser.add_argument("--checkpoint", type=Path, required=True)
    coco_eval_parser.add_argument("--images", type=Path, required=True)
    coco_eval_parser.add_argument("--annotations", type=Path, required=True)
    coco_eval_parser.add_argument("--max-images", type=int, default=100,
                                  help="quick subset; use 0 for all COCO validation images")
    coco_eval_parser.add_argument("--score-threshold", type=float, default=0.05)
    coco_eval_parser.add_argument("--device", default="auto")
    coco_eval_parser.add_argument("--report", type=Path)
    coco_eval_parser.set_defaults(func=evaluate_coco_command)

    lvis_eval_parser = commands.add_parser(
        "evaluate-lvis", help="compare LVIS detector masks on held-out LVIS validation data"
    )
    lvis_eval_parser.add_argument("--checkpoint", type=Path, required=True)
    lvis_eval_parser.add_argument("--images", type=Path, required=True)
    lvis_eval_parser.add_argument("--annotations", type=Path, required=True)
    lvis_eval_parser.add_argument("--max-images", type=int,
                                 help="quick subset; use 0 for all validation images")
    lvis_eval_parser.add_argument("--score-threshold", type=float)
    lvis_eval_parser.add_argument("--category-scope", choices=("shared", "new", "all"), default="shared",
                                  help="category group for the mask_AP summary; all groups are always reported")
    lvis_eval_parser.add_argument("--val-image-ids", type=Path,
                             help="JSON array of validation image IDs; takes precedence over the image cap")
    lvis_eval_parser.add_argument("--device", default="auto")
    lvis_eval_parser.add_argument("--report", type=Path)
    lvis_eval_parser.set_defaults(func=evaluate_lvis_command)

    lvis_parser = commands.add_parser(
        "train-lvis", help="expand the named detector from COCO to LVIS categories"
    )
    lvis_parser.add_argument("--images", type=Path, required=True)
    lvis_parser.add_argument("--annotations", type=Path, required=True)
    lvis_parser.add_argument("--init-checkpoint", type=Path,
                             help="COCO-trained checkpoint whose shared features are reused")
    lvis_parser.add_argument("--resume", type=Path,
                             help="resume from an LVIS checkpoint including optimizer and batch position")
    lvis_parser.add_argument("--duts-root", type=Path,
                             help="optional DUTS-TR replay data to retain saliency performance")
    lvis_parser.add_argument("--duts-val-root", type=Path,
                             default=Path("DUTS-DATASET/DUTS-TE"),
                             help="held-out DUTS-TE root used to validate saliency retention")
    lvis_parser.add_argument("--max-duts-val-images", type=int, default=512,
                             help="number of held-out DUTS images to score per epoch; 0 uses all")
    lvis_parser.add_argument("--validation-batch-size", type=int, default=1,
                             help="DUTS val batch size; 1 avoids padding different aspect ratios together")
    lvis_parser.add_argument("--lvis-val-images", type=Path, default=Path("lvis_val2017"),
                             help="held-out LVIS validation images")
    lvis_parser.add_argument("--lvis-val-annotations", type=Path,
                             default=Path("lvis_v1_val.json"),
                             help="held-out LVIS validation annotations")
    lvis_parser.add_argument("--max-val-images", type=int, default=256,
                             help="LVIS validation subset per epoch; 0 evaluates all matching images")
    lvis_parser.add_argument("--validation-score-threshold", type=float, default=0.05)
    lvis_parser.add_argument("--no-regression-tolerance", type=float, default=0.01,
                             help="allowed DUTS loss/IoU and shared-class AP/AP50/AP75 drop versus initialization")
    lvis_parser.add_argument("--coco-replay-images", type=Path,
                             help="COCO train image directory for retaining existing object classes")
    lvis_parser.add_argument("--coco-replay-annotations", type=Path,
                             help="COCO train instances JSON used for detection replay")
    lvis_parser.add_argument("--max-coco-replay-images", type=int, default=5000,
                             help="deterministic cap on COCO replay images; 0 uses all available images")
    lvis_parser.add_argument("--coco-replay-interval", type=int, default=4,
                             help="apply one COCO detection batch every N LVIS batches")
    lvis_parser.add_argument("--coco-replay-weight", type=float, default=1.0,
                             help="weight for the COCO detection replay loss")
    lvis_parser.add_argument("--output", type=Path, required=True)
    lvis_parser.add_argument("--best-output", type=Path,
                             help="separate best checkpoint path; defaults to <output>_best.pt")
    lvis_parser.add_argument("--epochs", type=int, default=1)
    lvis_parser.add_argument("--batch-size", type=int, default=1)
    lvis_parser.add_argument("--workers", type=int, default=2,
                             help="CPU mask decoding workers; set 0 for minimum host RAM")
    lvis_parser.add_argument("--lr", type=float, help="shared detector learning rate (transfer default 1e-6)")
    lvis_parser.add_argument("--new-classifier-lr", type=float,
                             help="override the new-class learning rate for classifier weights and biases only")
    lvis_parser.add_argument("--train-category-names", nargs="+",
                             help="when starting from an LVIS checkpoint, train only these category output rows")
    lvis_parser.add_argument("--new-class-lr", type=float, help="new output row learning rate (default 1e-4)")
    lvis_parser.add_argument("--new-class-bias", type=float, help="initial novel classifier bias (default -6)")
    lvis_parser.add_argument("--min-new-mask-ap", type=float, help="minimum new mask AP required to save a best model")
    lvis_parser.add_argument("--min-new-box-ap", type=float, help="minimum new box AP required to save a best model")
    lvis_parser.add_argument("--grad-clip-norm", type=float, default=1.0,
                             help="clip accumulated LVIS/replay gradients; 0 disables clipping")
    lvis_parser.add_argument("--freeze-backbone-bn-stats", action="store_true",
                             help="keep backbone BatchNorm running statistics fixed during fine-tuning")
    lvis_parser.add_argument("--unfreeze-saliency-head", action="store_true",
                             help="allow DUTS replay to update the saliency head at the shared detector LR")
    lvis_parser.add_argument("--unfreeze-backbone", action="store_true",
                             help="fine-tune the shared backbone; disabled by default to protect saliency features")
    lvis_parser.add_argument("--max-train-images", type=int, default=0,
                             help="development limit; 0 means the entire LVIS train split")
    lvis_parser.add_argument("--max-batches-per-epoch", type=int, default=0,
                             help="pilot limit after repeat-factor sampling and shuffle; 0 uses every batch")
    lvis_parser.add_argument("--checkpoint-every", type=int, default=500,
                             help="atomically save model and optimizer every N batches; 0 disables interval saves")
    lvis_parser.add_argument("--seed", type=int, default=42,
                             help="reproducible epoch order, required to resume the same subset")
    lvis_parser.add_argument("--rfs-frequency-threshold", type=float, default=0.001,
                             help="LVIS repeat-factor threshold; set 0 to disable balancing")
    lvis_parser.add_argument("--multi-scale-sizes", type=int, nargs="+",
                             default=[512, 640, 768, 896],
                             help="random short-side sizes used by Mask R-CNN during training")
    lvis_parser.add_argument("--max-duts-images", type=int, default=0)
    lvis_parser.add_argument("--replay-interval", type=int, default=4)
    lvis_parser.add_argument("--replay-weight", type=float, default=0.5)
    lvis_parser.add_argument("--val-image-ids", type=Path,
                             help="JSON array of validation image IDs; takes precedence over the image cap")
    lvis_parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    lvis_parser.set_defaults(func=train_lvis)

    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    args.func(args)

"""

"""
if __name__ == "__main__":
    main()
