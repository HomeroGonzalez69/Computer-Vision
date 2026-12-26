#!/usr/bin/env python3
"""Build deterministic train/validation/test manifests for fish and glasses masks.

Images are symlinked into a compact staging folder; source datasets are left intact.
The resulting JSON files use LVIS category IDs so they can fine-tune an existing
LVIS-expanded Mask R-CNN without changing its classifier dimensions.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def _load_mask(mask_path: Path, size: tuple[int, int]) -> np.ndarray:
    """Read a binary mask and resize only if the paired image dimensions differ."""
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L"))
    expected_width, expected_height = size
    if mask.shape != (expected_height, expected_width):
        resized = Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)
        mask = np.asarray(resized)
    return (mask >= 128).astype(np.uint8)


def _decode_polygons(segmentation: Any, height: int, width: int) -> np.ndarray:
    from pycocotools import mask as mask_utils

    if not segmentation:
        return np.zeros((height, width), dtype=np.uint8)
    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
    elif isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        rle = mask_utils.frPyObjects(segmentation, height, width)
    else:
        rle = segmentation
    decoded = mask_utils.decode(rle)
    if decoded.ndim == 3:
        decoded = np.any(decoded, axis=2)
    return decoded.astype(np.uint8)


def _rle(mask: np.ndarray) -> dict[str, Any]:
    from pycocotools import mask as mask_utils

    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}


def _split_face_ids(face_root: Path, seed: int) -> dict[str, list[int]]:
    image_dir = face_root / "CelebA-HQ-img"
    image_ids = sorted(int(p.stem) for p in image_dir.glob("*.jpg") if p.stem.isdigit())
    if len(image_ids) != 30000:
        raise ValueError(f"Expected 30,000 CelebA-HQ images, found {len(image_ids)} in {image_dir}")
    random.Random(seed).shuffle(image_ids)
    n_train = int(len(image_ids) * 0.8)
    n_val = int(len(image_ids) * 0.1)
    return {
        "train": sorted(image_ids[:n_train]),
        "val": sorted(image_ids[n_train:n_train + n_val]),
        "test": sorted(image_ids[n_train + n_val:]),
    }


def _face_labels(face_root: Path) -> tuple[dict[int, int], dict[int, Path]]:
    attribute_file = face_root / "CelebAMask-HQ-attribute-anno.txt"
    lines = attribute_file.read_text().splitlines()
    header_index = next((i for i, line in enumerate(lines) if "Eyeglasses" in line.split()), None)
    if header_index is None:
        raise ValueError(f"Could not find Eyeglasses column in {attribute_file}")
    attribute_names = lines[header_index].split()
    glasses_column = attribute_names.index("Eyeglasses") + 1  # first field is the filename
    labels: dict[int, int] = {}
    for line in lines[header_index + 1:]:
        fields = line.split()
        if len(fields) <= glasses_column:
            continue
        image_id = Path(fields[0]).stem
        if image_id.isdigit():
            labels[int(image_id)] = int(fields[glasses_column])

    mask_paths = {}
    for path in (face_root / "CelebAMask-HQ-mask-anno").glob("*/*_eye_g.png"):
        stem = path.name.split("_", 1)[0]
        if stem.isdigit():
            mask_paths[int(stem)] = path
    return labels, mask_paths


def _glass_records(glasses_root: Path) -> dict[str, list[tuple[Path, Path, str]]]:
    """Use only complete-glasses masks; omit frame/lens/leg part labels."""
    source_specs = (
        ("full/spects-segmentation", "full_spects"),
        ("full/kinh", "full_kinh"),
        ("smart/face-synthetics-glasses", "smart_synthetic"),
    )
    result: dict[str, list[tuple[Path, Path, str]]] = {s: [] for s in ("train", "val", "test")}
    for relative, source_name in source_specs:
        source = glasses_root / "segmentation" / relative
        if not source.is_dir():
            continue
        for split in result:
            image_dir, mask_dir = source / split / "images", source / split / "masks"
            if not image_dir.is_dir() or not mask_dir.is_dir():
                continue
            for image_path in sorted(p for p in image_dir.iterdir() if p.is_file()):
                matches = sorted(p for p in mask_dir.glob(image_path.stem + ".*") if p.is_file())
                if not matches:
                    continue
                result[split].append((image_path, matches[0], source_name))
    return result


def _fish_records(fish_root: Path, seed: int) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    from pycocotools.coco import COCO

    base = fish_root / "data"
    train_api = COCO(str(base / "annotations/instances_train.json"))
    test_api = COCO(str(base / "annotations/instances_test.json"))
    ids = sorted(train_api.getImgIds())
    rng = random.Random(seed + 1)
    rng.shuffle(ids)
    val_count = max(1, int(round(len(ids) * 0.1)))
    val_ids = set(ids[:val_count])
    result = {"train": [], "val": [], "test": []}
    for split, api, selected in (
        ("train", train_api, [i for i in ids if i not in val_ids]),
        ("val", train_api, sorted(val_ids)),
        ("test", test_api, sorted(test_api.getImgIds())),
    ):
        for image_id in selected:
            info = api.loadImgs([image_id])[0]
            annotations = api.loadAnns(api.getAnnIds(imgIds=[image_id]))
            result[split].append({"info": info, "annotations": annotations, "source": "obscured_fish"})
    return result, {"official_train_images": len(train_api.getImgIds()),
                    "official_test_images": len(test_api.getImgIds()),
                    "train_images": len(result["train"]), "val_images": len(result["val"]),
                    "test_images": len(result["test"])}


def _add_image_record(
    split_root: Path,
    image_id: int,
    source_path: Path,
    file_name: str,
    category_id: int,
    annotations: list[np.ndarray],
    *,
    negative_categories: list[int] | None = None,
    unknown_categories: list[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image_dir = split_root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    link = image_dir / file_name
    if not link.exists():
        link.symlink_to(source_path.resolve())
    with Image.open(source_path) as image:
        width, height = image.size
    image_record: dict[str, Any] = {"id": image_id, "file_name": file_name,
                                    "width": width, "height": height,
                                    "license": 0, "date_captured": "",
                                    "neg_category_ids": sorted(set(negative_categories or [])),
                                    "not_exhaustive_category_ids": sorted(set(unknown_categories or []))}
    output_annotations = []
    for mask in annotations:
        if mask.shape != (height, width):
            mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST))
        mask = (mask > 0).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        area = int(mask.sum())
        output_annotations.append({
            "id": 0,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": _rle(mask),
            "area": area,
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "iscrowd": 0,
        })
    return image_record, output_annotations


def _build_split(
    split: str,
    output: Path,
    category_names: dict[int, str],
    category_ids: dict[int, int],
    face_splits: dict[str, list[int]],
    face_labels: dict[int, int],
    face_masks: dict[int, Path],
    face_root: Path,
    glasses: dict[str, list[tuple[Path, Path, str]]],
    fish_records: dict[str, list[dict]],
    fish_root: Path,
    negative_ratio: float,
    seed: int,
) -> dict[str, Any]:
    label_by_name = {name.strip().lower(): int(label) for label, name in category_names.items()}
    catid_by_name = {name: int(category_ids[label]) for name, label in label_by_name.items()}
    fish_id = catid_by_name.get("fish")
    glasses_id = catid_by_name.get("spectacles")
    if fish_id is None or glasses_id is None:
        raise ValueError("Checkpoint must contain LVIS categories named 'fish' and 'spectacles'")

    split_root = output / split
    if split_root.exists():
        shutil.rmtree(split_root)
    split_root.mkdir(parents=True)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    id_counter = 0
    annotation_counter = 1
    source_counts: Counter[str] = Counter()

    def append(source_path: Path, prefix: str, category: int, masks: list[np.ndarray],
               source_name: str, neg: list[int] | None = None,
               unknown: list[int] | None = None) -> None:
        nonlocal id_counter, annotation_counter
        filename = f"{prefix}_{source_path.name}"
        image, anns = _add_image_record(split_root, id_counter, source_path, filename,
                                        category, masks, negative_categories=neg,
                                        unknown_categories=unknown)
        images.append(image)
        for ann in anns:
            ann["id"] = annotation_counter
            annotation_counter += 1
            annotations.append(ann)
        id_counter += 1
        source_counts[source_name] += 1

    # CelebAMask-HQ: image-level Eyeglasses attributes allow explicit negatives.
    image_dir = face_root / "CelebA-HQ-img"
    candidate_ids = face_splits[split]
    positives = [i for i in candidate_ids if i in face_masks]
    negatives = [i for i in candidate_ids if i not in face_masks and face_labels.get(i) == -1]
    unknown_positive = [i for i in candidate_ids if i not in face_masks and face_labels.get(i) == 1]
    # Keep enough explicit negative face examples to teach rejection without letting
    # the 28k no-glasses faces swamp all positive glasses examples.
    rng = random.Random(seed + {"train": 11, "val": 12, "test": 13}[split])
    rng.shuffle(negatives)
    keep_negatives = min(len(negatives), int(round(max(1, len(positives)) * negative_ratio)))
    negatives = sorted(negatives[:keep_negatives])
    for image_id in positives:
        mask = _load_mask(face_masks[image_id], (512, 512))
        append(image_dir / f"{image_id}.jpg", f"face_{image_id:05d}", glasses_id,
               [mask], "face_positive", neg=[fish_id])
    for image_id in negatives:
        append(image_dir / f"{image_id}.jpg", f"face_{image_id:05d}", glasses_id,
               [], "face_negative", neg=[glasses_id, fish_id])
    # Attribute-positive faces without an eyeglass pixel mask are unknown for mask
    # supervision, so they are deliberately excluded rather than mislabeled negative.
    source_counts["face_positive_without_mask_excluded"] = len(unknown_positive)

    for image_path, mask_path, source_name in glasses[split]:
        with Image.open(image_path) as image:
            size = image.size
        mask = _load_mask(mask_path, size)
        append(image_path, f"glass_{source_name}", glasses_id, [mask], source_name,
               neg=[fish_id])

    # FOD's categories mean whole/part/fragment visibility states. They all denote
    # the same named object for this detector, so every instance maps to LVIS 'fish'.
    for record in fish_records[split]:
        info = record["info"]
        image_path = fish_root / "data/images" / split / info["file_name"]
        # Images held out from the official training split are stored in val/ here.
        if split == "val":
            image_path = fish_root / "data/images/train" / info["file_name"]
        elif split == "test":
            image_path = fish_root / "data/images/test" / info["file_name"]
        filename = f"fish_{image_path.name}"
        image, _ = _add_image_record(split_root, id_counter, image_path, filename,
                                     fish_id, [], negative_categories=[glasses_id])
        images.append(image)
        source_counts["fish_fod"] += 1
        for ann in record["annotations"]:
            # Keep the dataset's COCO polygon vertices as-is; decoding and
            # re-encoding every fish mask here is needlessly expensive.
            if ann.get("iscrowd", 0) or not ann.get("segmentation"):
                continue
            bbox = [float(v) for v in ann.get("bbox", [])]
            if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                continue
            annotations.append({
                "id": annotation_counter,
                "image_id": id_counter,
                "category_id": fish_id,
                "segmentation": ann["segmentation"],
                "area": float(ann.get("area", bbox[2] * bbox[3])),
                "bbox": bbox,
                "iscrowd": 0,
            })
            annotation_counter += 1
        id_counter += 1

    for ann in annotations:
        ann["id"] = int(ann["id"])
    categories = [
        {"id": int(category_ids[label]), "name": name, "frequency": "f",
         "synonyms": [name], "image_count": 0, "instance_count": 0}
        for label, name in sorted(category_names.items(), key=lambda item: int(item[0]))
    ]
    payload = {
        "info": {"description": "Specialized fish and glasses instance masks",
                 "version": "1.0", "year": 2026},
        "licenses": [], "images": images, "annotations": annotations,
        "categories": categories,
    }
    annotations_path = split_root / "annotations.json"
    annotations_path.write_text(json.dumps(payload, separators=(",", ":")))
    return {"images": len(images), "instances": len(annotations),
            "source_counts": dict(source_counts),
            "annotations": str(annotations_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="Computer-Vision project directory")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/multitask_lvis_full_latest.pt"),
                        help="LVIS checkpoint used to preserve its category IDs")
    parser.add_argument("--output", type=Path, default=Path("specialized_instance_data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-face-ratio", type=float, default=2.0,
                        help="sample this many explicitly no-glasses faces per positive face")
    parser.add_argument("--force", action="store_true", help="replace an existing output folder")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    if output.exists():
        if not args.force:
            raise FileExistsError(f"Output already exists: {output}. Use --force to rebuild it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else root / args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    category_names = {int(k): v for k, v in checkpoint["category_names"].items()}
    category_ids = {int(k): int(v) for k, v in checkpoint["category_ids"].items()}
    face_root = root / "FACE-SEGMENTATION-DATASET"
    glasses_root = root / "GLASSES-DATASET"
    fish_root = root / "OBSCURED-FISH-DATASET"
    face_splits = _split_face_ids(face_root, args.seed)
    face_labels, face_masks = _face_labels(face_root)
    glasses = _glass_records(glasses_root)
    fish_records, fish_summary = _fish_records(fish_root, args.seed)

    summary: dict[str, Any] = {
        "seed": args.seed,
        "face_split_policy": "deterministic 80/10/10 image-ID split; original identities may occur in multiple splits",
        "face_image_splits": {k: len(v) for k, v in face_splits.items()},
        "face_masked_glasses_images": len(face_masks),
        "face_attribute_positive_without_mask": sum(1 for i, v in face_labels.items()
                                                     if v == 1 and i not in face_masks),
        "face_unannotated_negative_sampling_ratio": args.negative_face_ratio,
        "glasses_sources": {k: len(v) for k, v in glasses.items()},
        "fish_split_policy": "90/10 image-level train/validation split from official FOD train; official test held out",
        "fish": fish_summary,
        "output": str(output),
        "category_ids": {category_names[k]: category_ids[k] for k in category_names
                         if category_names[k].lower() in {"fish", "spectacles"}},
    }
    for split in ("train", "val", "test"):
        summary[split] = _build_split(split, output, category_names, category_ids,
                                      face_splits, face_labels, face_masks, face_root,
                                      glasses, fish_records, fish_root, args.negative_face_ratio,
                                      args.seed)
    summary_path = output / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
