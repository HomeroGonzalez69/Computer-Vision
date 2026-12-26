#!/usr/bin/env python3
"""Create a deterministic, rare-category-aware LVIS image subset.

The subset uses hard links to the source images where possible, so it does not
duplicate the image bytes. The original annotation file and images are read-only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="LVIS train image directory")
    parser.add_argument("--annotations", type=Path, required=True, help="lvis_v1_train.json")
    parser.add_argument("--output", type=Path, default=Path("lvis_subset_5000"))
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--max-instances", type=int, default=100,
                        help="exclude unusually dense images that cause large mask-memory spikes")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    image_root = args.images.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f"LVIS image directory not found: {image_root}")
    print(f"Loading annotation JSON ({args.annotations.stat().st_size / 1e9:.2f} GB); this is a one-time step.", flush=True)
    with args.annotations.open("r", encoding="utf-8") as handle:
        source = json.load(handle)

    image_records = {int(image["id"]): image for image in source["images"]}
    categories = source["categories"]
    available = {p.stem for p in image_root.glob("*.jpg")}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    image_categories: dict[int, set[int]] = defaultdict(set)
    for ann in source["annotations"]:
        image_id = int(ann["image_id"])
        if image_id not in image_records or f"{image_id:012d}" not in available:
            continue
        annotations_by_image[image_id].append(ann)
        image_categories[image_id].add(int(ann["category_id"]))

    candidates = [image_id for image_id, labels in image_categories.items()
                  if labels and len(annotations_by_image[image_id]) <= args.max_instances]
    if len(candidates) < args.count:
        raise ValueError(f"Only {len(candidates)} eligible images are available, fewer than --count {args.count}.")
    category_image_frequency = Counter(
        category_id for image_id in candidates for category_id in image_categories[image_id]
    )
    # Weighted sampling without replacement; rare categories give an image a
    # larger chance of entering the subset, while the seed makes it repeatable.
    rng = random.Random(args.seed)
    weighted_keys = []
    for image_id in candidates:
        weight = max(1.0 / math.sqrt(category_image_frequency[c])
                     for c in image_categories[image_id])
        key = -math.log(max(rng.random(), 1e-12)) / weight
        weighted_keys.append((key, image_id))
    selected_ids = {image_id for _, image_id in sorted(weighted_keys)[:args.count]}
    selected_images = [image_records[image_id] for image_id in sorted(selected_ids)]
    selected_annotations = [ann for image_id in selected_ids for ann in annotations_by_image[image_id]]
    del source["annotations"]
    del annotations_by_image, image_categories, weighted_keys

    image_output = output / "images"
    image_output.mkdir(parents=True, exist_ok=True)
    link_count = 0
    for image_id in sorted(selected_ids):
        source_path = image_root / f"{image_id:012d}.jpg"
        target_path = image_output / source_path.name
        if target_path.exists():
            continue
        try:
            os.link(source_path, target_path)
        except OSError:
            target_path.symlink_to(source_path)
        link_count += 1

    subset = {
        "info": source.get("info", {}),
        "licenses": source.get("licenses", []),
        "images": selected_images,
        "annotations": selected_annotations,
        "categories": categories,
    }
    output.mkdir(parents=True, exist_ok=True)
    annotation_path = output / "lvis_subset.json"
    with annotation_path.open("w", encoding="utf-8") as handle:
        json.dump(subset, handle, separators=(",", ":"))
    category_counts = Counter(
        int(ann["category_id"]) for ann in selected_annotations
    )
    summary = {
        "images": len(selected_ids),
        "annotations": len(selected_annotations),
        "categories_present": len({int(a["category_id"]) for a in selected_annotations}),
        "category_total": len(categories),
        "max_instances_per_image": args.max_instances,
        "seed": args.seed,
        "hardlinks_created": link_count,
        "annotations_file": str(annotation_path),
        "images_directory": str(image_output),
        "rarest_covered_categories": [
            {"id": category_id, "name": next(c["name"] for c in categories if int(c["id"]) == category_id),
             "source_image_count": category_image_frequency[category_id],
             "subset_instance_count": category_counts[category_id]}
            for category_id in sorted(category_counts,
                                      key=lambda c: category_image_frequency[c])[:20]
        ],
    }
    (output / "subset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
