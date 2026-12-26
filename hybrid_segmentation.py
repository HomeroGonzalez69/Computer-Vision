#!/usr/bin/env python3
"""Compare or select between Python saliency and the C++ saliency pipeline.

This is deliberately separate from multitask_segmentation.py. ``compare`` saves
both masks for inspection; ``calibrate`` learns an image-level selector from
reference masks; ``predict`` uses that selector and saves the selected hybrid
mask alongside both original predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import torch

from multitask_segmentation import (
    model_from_checkpoint,
    saliency_probability,
)


MAP_FILES = (
    "saliency_map.jpg",
    "background_difference.jpg",
    "seed_color_affinity.jpg",
    "path_influence.jpg",
    "broad_saliency.jpg",
)

FEATURE_NAMES = (
    "python_foreground_fraction",
    "cpp_foreground_fraction",
    "mask_agreement_iou",
    "python_probability_mean",
    "python_probability_std",
    "python_uncertain_fraction",
    "python_foreground_background_gap",
    "cpp_saliency_mean",
    "cpp_background_difference_mean",
    "cpp_seed_color_affinity_mean",
    "cpp_path_influence_mean",
    "cpp_broad_saliency_mean",
    "cpp_path_foreground_background_gap",
)


def load_model(checkpoint_path: Path, device_name: str) -> tuple[torch.nn.Module, torch.device]:
    if device_name == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available()
                              else "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(checkpoint).to(device).eval()
    return model, device


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.expanduser().open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def predict_python_mask(model: torch.nn.Module, device: torch.device,
                        image: Image.Image, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    probability = saliency_probability(model, device, image).cpu().numpy()
    mask = probability >= threshold
    return probability, mask


def resolve_cpp_binary(value: str) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    found = shutil.which(value)
    if found:
        return Path(found).resolve()
    raise FileNotFoundError(f"Could not find C++ executable: {value}")


def run_cpp(cpp_binary: Path, image_path: Path, output_dir: Path) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [str(cpp_binary), str(image_path.resolve()), str(output_dir.resolve())],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"C++ segmentation failed for {image_path.name}:\n{result.stderr or result.stdout}"
        )
    mask_path = output_dir / "subject_mask.png"
    if not mask_path.is_file():
        raise RuntimeError(f"C++ run did not write {mask_path}")
    with Image.open(mask_path) as source:
        cpp_native_mask = np.asarray(source.convert("L"), dtype=np.uint8)
    maps: dict[str, np.ndarray] = {}
    for name in MAP_FILES:
        path = output_dir / name
        if path.is_file():
            with Image.open(path) as source:
                maps[name] = np.asarray(source.convert("L"), dtype=np.float32) / 255.0
    return cpp_native_mask, maps, result.stdout


def resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    return np.asarray(image.resize(size, Image.Resampling.NEAREST)) >= 128


def resize_map(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.clip(values * 255, 0, 255).astype(np.uint8))
    return np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def feature_vector(probability: np.ndarray, python_mask: np.ndarray,
                   cpp_mask: np.ndarray, cpp_maps: dict[str, np.ndarray]) -> np.ndarray:
    p_mask = python_mask.astype(bool)
    c_mask = cpp_mask.astype(bool)
    union = np.logical_or(p_mask, c_mask).sum()
    agreement = float(np.logical_and(p_mask, c_mask).sum() / max(1, union))
    p_fg = probability[p_mask]
    p_bg = probability[~p_mask]

    def map_values(name: str) -> np.ndarray:
        values = cpp_maps.get(name)
        if values is None:
            return np.zeros_like(probability, dtype=np.float32)
        return resize_map(values, (probability.shape[1], probability.shape[0]))

    saliency = map_values("saliency_map.jpg")
    background = map_values("background_difference.jpg")
    affinity = map_values("seed_color_affinity.jpg")
    path = map_values("path_influence.jpg")
    broad = map_values("broad_saliency.jpg")
    path_fg = path[c_mask]
    path_bg = path[~c_mask]
    values = [
        float(p_mask.mean()),
        float(c_mask.mean()),
        agreement,
        float(probability.mean()),
        float(probability.std()),
        float(np.logical_and(probability >= 0.3, probability <= 0.7).mean()),
        float(p_fg.mean() - p_bg.mean()) if p_fg.size and p_bg.size else 0.0,
        float(saliency.mean()),
        float(background.mean()),
        float(affinity.mean()),
        float(path.mean()),
        float(broad.mean()),
        float(path_fg.mean() - path_bg.mean()) if path_fg.size and path_bg.size else 0.0,
    ]
    return np.asarray(values, dtype=np.float64)


def binary_metrics(prediction: np.ndarray, reference: np.ndarray,
                   boundary_tolerance: int) -> dict[str, float]:
    pred = prediction.astype(bool)
    ref = reference.astype(bool)
    intersection = int(np.logical_and(pred, ref).sum())
    union = int(np.logical_or(pred, ref).sum())
    iou = intersection / max(1, union)

    radius = max(1, int(boundary_tolerance))
    kernel = radius * 2 + 1

    def boundary(mask: np.ndarray) -> np.ndarray:
        image = Image.fromarray(mask.astype(np.uint8) * 255)
        eroded = np.asarray(image.filter(ImageFilter.MinFilter(kernel))) >= 128
        return np.logical_and(mask, np.logical_not(eroded))

    def dilate(mask: np.ndarray) -> np.ndarray:
        image = Image.fromarray(mask.astype(np.uint8) * 255)
        return np.asarray(image.filter(ImageFilter.MaxFilter(kernel))) >= 128

    pred_boundary = boundary(pred)
    ref_boundary = boundary(ref)
    precision = float(np.logical_and(pred_boundary, dilate(ref_boundary)).sum()) / max(1, int(pred_boundary.sum()))
    recall = float(np.logical_and(ref_boundary, dilate(pred_boundary)).sum()) / max(1, int(ref_boundary.sum()))
    boundary_f = 2 * precision * recall / max(1e-8, precision + recall)
    return {"iou": iou, "boundary_f": boundary_f,
            "quality": 0.75 * iou + 0.25 * boundary_f}


def fit_logistic(features: np.ndarray, labels: np.ndarray,
                 l2: float = 0.5, iterations: int = 3000) -> dict[str, Any]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-6] = 1.0
    normalized = (features - mean) / scale
    weights = np.zeros(normalized.shape[1], dtype=np.float64)
    bias = 0.0
    counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
    class_weights = np.where(counts > 0, len(labels) / (2.0 * np.maximum(counts, 1.0)), 0.0)
    sample_weights = class_weights[labels.astype(np.int64)]
    sample_weights /= max(1e-8, sample_weights.mean())
    for step in range(iterations):
        logits = np.clip(normalized @ weights + bias, -30, 30)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        error = (probabilities - labels) * sample_weights
        learning_rate = 0.12 / math.sqrt(1.0 + step / 500.0)
        weights -= learning_rate * ((normalized.T @ error) / len(labels) + l2 * weights)
        bias -= learning_rate * float(error.mean())
    return {"mean": mean.tolist(), "scale": scale.tolist(),
            "weights": weights.tolist(), "bias": bias}


def gate_probability(gate: dict[str, Any], features: np.ndarray) -> float:
    mean = np.asarray(gate["mean"], dtype=np.float64)
    scale = np.asarray(gate["scale"], dtype=np.float64)
    weights = np.asarray(gate["weights"], dtype=np.float64)
    logit = float(((features - mean) / scale) @ weights + gate["bias"])
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))


def find_pairs(images_dir: Path, masks_dir: Path) -> list[tuple[Path, Path]]:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    mask_by_stem = {path.stem.lower(): path for path in masks_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in image_exts}
    pairs = [(path, mask_by_stem[path.stem.lower()])
             for path in sorted(images_dir.iterdir())
             if path.is_file() and path.suffix.lower() in image_exts
             and path.stem.lower() in mask_by_stem]
    if not pairs:
        raise FileNotFoundError(f"No image/reference-mask pairs found in {images_dir} and {masks_dir}")
    return pairs


def overlay(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base = image.convert("RGB")
    tint = Image.new("RGB", base.size, color)
    alpha = Image.fromarray((mask.astype(np.uint8) * 90))
    return Image.composite(tint, base, alpha)


def comparison_panel(image: Image.Image, masks: list[tuple[str, np.ndarray]]) -> Image.Image:
    panel_width = min(720, image.width)
    panel_height = max(1, round(image.height * panel_width / image.width))
    header = 34
    canvas = Image.new("RGB", (panel_width * len(masks), panel_height + header), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, mask) in enumerate(masks):
        preview = overlay(image, mask, (30, 230, 60))
        preview.thumbnail((panel_width, panel_height), Image.Resampling.BILINEAR)
        x = index * panel_width
        draw.text((x + 8, 8), label, fill="black")
        canvas.paste(preview, (x, header))
    return canvas


def infer_pair(image_path: Path, output_dir: Path, model: torch.nn.Module,
               device: torch.device, cpp_binary: Path, python_threshold: float
               ) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    probability, python_mask = predict_python_mask(model, device, image, python_threshold)
    python_dir = output_dir / "python"
    python_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(probability * 255, 0, 255).astype(np.uint8)).save(
        python_dir / "saliency_probability.png"
    )
    Image.fromarray(python_mask.astype(np.uint8) * 255).save(
        python_dir / "salient_object_mask.png"
    )
    cpp_native, cpp_maps, cpp_log = run_cpp(cpp_binary, image_path,
                                           output_dir / "cpp")
    shutil.copyfile(output_dir / "cpp" / "subject_mask.png",
                    output_dir / "cpp" / "subject_mask_native.png")
    cpp_mask = resize_mask(cpp_native, (image.width, image.height))
    Image.fromarray(cpp_mask.astype(np.uint8) * 255).save(
        output_dir / "cpp" / "subject_mask.png"
    )
    (output_dir / "cpp" / "run.log").write_text(cpp_log)
    return image, probability, python_mask, cpp_mask, cpp_maps


def compare_command(args: argparse.Namespace) -> None:
    output = args.output.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    model, device = load_model(args.checkpoint, args.device)
    cpp_binary = resolve_cpp_binary(args.cpp_binary)
    image, _, python_mask, cpp_mask, _ = infer_pair(
        args.image, output, model, device, cpp_binary, args.python_threshold
    )
    comparison_panel(image, [("Python saliency", python_mask), ("C++ saliency", cpp_mask)]).save(
        output / "comparison.png"
    )
    print(f"Saved Python and C++ masks plus comparison.png to {output.resolve()}")


def calibrate_command(args: argparse.Namespace) -> None:
    if not 0.05 <= args.holdout_fraction <= 0.5:
        raise ValueError("--holdout-fraction must be between 0.05 and 0.5")
    if args.max_images < 0:
        raise ValueError("--max-images cannot be negative")
    if not 0.0 < args.python_threshold < 1.0:
        raise ValueError("--python-threshold must be between 0 and 1")
    pairs = find_pairs(args.images_dir, args.masks_dir)
    if args.max_images > 0 and len(pairs) > args.max_images:
        pairs = random.Random(args.seed).sample(pairs, args.max_images)
    if len(pairs) < 10:
        raise ValueError("Gate calibration needs at least 10 labeled images; more is strongly recommended")

    model, device = load_model(args.checkpoint, args.device)
    cpp_binary = resolve_cpp_binary(args.cpp_binary)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hybrid-calibration-") as scratch:
        for index, (image_path, mask_path) in enumerate(pairs, 1):
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                probability, python_mask = predict_python_mask(model, device, image,
                                                               args.python_threshold)
                cpp_native, cpp_maps, _ = run_cpp(cpp_binary, image_path,
                                                  Path(scratch) / f"cpp_{index:05d}")
                cpp_mask = resize_mask(cpp_native, (image.width, image.height))
                with Image.open(mask_path) as source:
                    reference = np.asarray(source.convert("L").resize(
                        image.size, Image.Resampling.NEAREST
                    )) >= 128
                p_metrics = binary_metrics(python_mask, reference, args.boundary_tolerance)
                c_metrics = binary_metrics(cpp_mask, reference, args.boundary_tolerance)
                rows.append({
                    "image": str(image_path),
                    "features": feature_vector(probability, python_mask, cpp_mask, cpp_maps).tolist(),
                    "python_quality": p_metrics["quality"],
                    "cpp_quality": c_metrics["quality"],
                    "label_python": int(p_metrics["quality"] >= c_metrics["quality"]),
                })
            except Exception as exc:
                print(f"Skipping {image_path.name}: {exc}", flush=True)
            if index % 10 == 0 or index == len(pairs):
                print(f"Calibrated {index}/{len(pairs)} images; usable={len(rows)}", flush=True)

    if len(rows) < 10:
        raise RuntimeError("Fewer than 10 usable calibration samples remained after C++/mask processing")
    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    holdout_count = max(1, min(len(rows) - 1, round(len(rows) * args.holdout_fraction)))
    validation_ids = order[:holdout_count]
    training_ids = order[holdout_count:]
    features = np.asarray([row["features"] for row in rows], dtype=np.float64)
    labels = np.asarray([row["label_python"] for row in rows], dtype=np.float64)
    classifier = fit_logistic(features[training_ids], labels[training_ids])
    gate = {
        "version": 1,
        "feature_names": list(FEATURE_NAMES),
        **classifier,
        "python_checkpoint": str(args.checkpoint.expanduser().resolve()),
        "python_checkpoint_sha256": file_sha256(args.checkpoint),
        "python_threshold": args.python_threshold,
        "cpp_binary": str(cpp_binary),
        "calibration_count": len(rows),
        "training_count": len(training_ids),
        "holdout_count": len(validation_ids),
        "boundary_tolerance": args.boundary_tolerance,
        "selection_rule": "choose Python when gate probability >= 0.5, otherwise C++",
    }
    val_features = features[validation_ids]
    predictions = np.asarray([gate_probability(gate, row) >= 0.5 for row in val_features])
    val_labels = labels[validation_ids].astype(bool)
    py_scores = np.asarray([rows[i]["python_quality"] for i in validation_ids])
    cpp_scores = np.asarray([rows[i]["cpp_quality"] for i in validation_ids])
    selected_scores = np.where(predictions, py_scores, cpp_scores)
    gate["holdout_metrics"] = {
        "selection_accuracy": float((predictions == val_labels).mean()),
        "mean_quality_selected": float(selected_scores.mean()),
        "mean_quality_always_python": float(py_scores.mean()),
        "mean_quality_always_cpp": float(cpp_scores.mean()),
        "mean_quality_oracle": float(np.maximum(py_scores, cpp_scores).mean()),
    }
    gate_path = args.output_gate.expanduser()
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps({"gate": str(gate_path.resolve()), "samples": len(rows),
                      "holdout_metrics": gate["holdout_metrics"]}, indent=2))


def predict_command(args: argparse.Namespace) -> None:
    output = args.output.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    gate = json.loads(args.gate.expanduser().read_text())
    if gate.get("version") != 1 or gate.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Unsupported or incompatible hybrid gate file")
    checkpoint_hash = file_sha256(args.checkpoint)
    if gate.get("python_checkpoint_sha256") != checkpoint_hash:
        raise ValueError("This gate was calibrated for a different Python checkpoint; recalibrate it")
    python_threshold = (gate.get("python_threshold", 0.5)
                        if args.python_threshold is None else args.python_threshold)
    if not 0.0 < python_threshold < 1.0:
        raise ValueError("Python threshold must be between 0 and 1")
    if abs(python_threshold - float(gate.get("python_threshold", 0.5))) > 1e-9:
        raise ValueError("Python threshold differs from the calibration gate; recalibrate or use its threshold")
    if not 0.0 < args.gate_threshold < 1.0:
        raise ValueError("--gate-threshold must be between 0 and 1")
    model, device = load_model(args.checkpoint, args.device)
    cpp_binary = resolve_cpp_binary(args.cpp_binary)
    image, probability, python_mask, cpp_mask, cpp_maps = infer_pair(
        args.image, output, model, device, cpp_binary, python_threshold
    )
    features = feature_vector(probability, python_mask, cpp_mask, cpp_maps)
    probability_python_wins = gate_probability(gate, features)
    choose_python = probability_python_wins >= args.gate_threshold
    chosen = python_mask if choose_python else cpp_mask
    chosen_name = "python" if choose_python else "cpp"
    hybrid_dir = output / "hybrid"
    hybrid_dir.mkdir(exist_ok=True)
    Image.fromarray(chosen.astype(np.uint8) * 255).save(hybrid_dir / "salient_object_mask.png")
    comparison_panel(image, [("Python", python_mask), ("C++", cpp_mask),
                             (f"Hybrid: {chosen_name}", chosen)]).save(output / "comparison.png")
    summary = {
        "image": str(args.image.expanduser().resolve()),
        "python_checkpoint": str(args.checkpoint.expanduser().resolve()),
        "gate": str(args.gate.expanduser().resolve()),
        "python_probability": probability_python_wins,
        "gate_threshold": args.gate_threshold,
        "selected_pipeline": chosen_name,
        "method": "image-level selection; original masks are preserved in python/ and cpp/",
    }
    (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved hybrid mask and comparison.png to {output.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    compare = commands.add_parser("compare", help="run both models and save side-by-side masks")
    compare.add_argument("image", type=Path)
    compare.add_argument("--checkpoint", type=Path, required=True)
    compare.add_argument("--cpp-binary", default="./saliencyDetection_auto")
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--python-threshold", type=float, default=0.5)
    compare.add_argument("--device", default="auto")
    compare.set_defaults(func=compare_command)

    calibrate = commands.add_parser(
        "calibrate", help="fit a Python-vs-C++ image-level selector from labeled validation images"
    )
    calibrate.add_argument("--checkpoint", type=Path, required=True)
    calibrate.add_argument("--images-dir", type=Path, required=True)
    calibrate.add_argument("--masks-dir", type=Path, required=True)
    calibrate.add_argument("--cpp-binary", default="./saliencyDetection_auto")
    calibrate.add_argument("--output-gate", type=Path, required=True)
    calibrate.add_argument("--max-images", type=int, default=100,
                           help="random calibration subset size; 0 processes all paired files")
    calibrate.add_argument("--holdout-fraction", type=float, default=0.2)
    calibrate.add_argument("--boundary-tolerance", type=int, default=3)
    calibrate.add_argument("--python-threshold", type=float, default=0.5)
    calibrate.add_argument("--seed", type=int, default=42)
    calibrate.add_argument("--device", default="auto")
    calibrate.set_defaults(func=calibrate_command)

    predict = commands.add_parser(
        "predict", help="run both models and select one mask with a calibrated gate"
    )
    predict.add_argument("image", type=Path)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--gate", type=Path, required=True)
    predict.add_argument("--cpp-binary", default="./saliencyDetection_auto")
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--python-threshold", type=float, default=None,
                         help="must match calibration; defaults to the gate's threshold")
    predict.add_argument("--gate-threshold", type=float, default=0.5)
    predict.add_argument("--device", default="auto")
    predict.set_defaults(func=predict_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
