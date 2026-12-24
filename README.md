# Computer Vision

A PyTorch project for image saliency and named instance segmentation. It combines a DUTS-trained saliency branch with a Mask R-CNN detector trained on COCO and optionally extended with LVIS or specialized datasets.

## Setup

Use Python 3.10 or newer, then install the main dependencies:

```bash
python3 -m pip install torch torchvision numpy pillow pycocotools
```

Run commands from the project directory. Training data and checkpoints are expected to be stored locally; they are not included here.

## Run

Predict on one image:

```bash
python3 R-CNN.py predict path/to/image.jpg \
  --checkpoint checkpoints/multitask.pt \
  --output predictions/image \
  --device auto
```

The output folder contains the saliency mask and probability map, plus named instance masks and an `instances.json` file.

Train the base model on DUTS and COCO:

```bash
python3 R-CNN.py train \
  --duts-root path/to/DUTS-TR \
  --coco-images path/to/COCO-TRAIN \
  --coco-annotations path/to/instances_train2017.json \
  --output checkpoints/multitask.pt \
  --duts-epochs 10 --coco-epochs 1 \
  --device auto
```

Fine-tune or expand a checkpoint with LVIS:

```bash
python3 R-CNN.py train-lvis \
  --images path/to/lvis_train2017 \
  --annotations path/to/lvis_v1_train.json \
  --init-checkpoint checkpoints/multitask.pt \
  --output checkpoints/multitask_lvis.pt \
  --device auto
```

Use `--device auto`, `mps` (Apple Silicon), `cuda`, or `cpu` as available. Run `python3 R-CNN.py --help` or `python3 R-CNN.py <command> --help` to see all options.

## Tools and libraries

- **Python** and its standard library for the command-line interface, data handling, and checkpoint management.
- **PyTorch** and **TorchVision** for model training and inference, including Mask R-CNN with a ResNet-FPN backbone.
- **Pillow** and **NumPy** for image and mask processing.
- **pycocotools** for COCO/LVIS annotations, mask encoding, and evaluation.
- **`hybrid_segmentation.py`** can compare Python saliency with the separate C++ saliency pipeline; it requires a compiled C++ executable when using the hybrid commands.

The project uses DUTS for salient-object masks, COCO for common named instances and replay, and LVIS or local labeled datasets for broader/specialized categories.
