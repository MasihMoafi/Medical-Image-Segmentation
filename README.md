---
name: Ultrasound Nerve Segmentation
type: experimental computer-vision notebook for learning binary medical-image segmentation
---

# Ultrasound Nerve Segmentation

**This repository is a single-notebook U-Net experiment for segmenting nerves in ultrasound images.**

[`u-net.ipynb`](u-net.ipynb) trains a U-Net with a ResNet34 encoder on grayscale image/mask pairs using `segmentation_models_pytorch`. The repository demonstrates the training workflow; it does not currently publish a verified benchmark result.

## Quick start

```bash
git clone https://github.com/MasihMoafi/Medical-Image-Segmentation.git
cd Medical-Image-Segmentation
python -m pip install jupyter torch torchvision albumentations segmentation-models-pytorch numpy scikit-learn matplotlib Pillow
jupyter notebook u-net.ipynb
```

Point the notebook's dataset path at ultrasound `.tif` images and matching `_mask.tif` files, then run the cells in order.

Expected result: the notebook prepares the images/masks, trains the segmentation model, reports training/validation metrics, and visualizes predicted masks beside ground truth.

There is no `train.py` entry point in this repository; the notebook is the source of record.

## The problem

Ultrasound nerve segmentation is a small-data binary segmentation problem where the target occupies a limited portion of each image. This notebook explores a standard transfer-learning approach rather than proposing a new segmentation architecture.

## How it works

```text
ultrasound image + mask
        ↓
resize / augmentation / normalization
        ↓
U-Net
ResNet34 encoder pretrained on ImageNet
        ↓
binary mask prediction
        ↓
Dice / pixel-level evaluation + visual inspection
```

Model configuration documented in the notebook/README:

- U-Net segmentation architecture;
- ResNet34 encoder;
- grayscale input;
- binary output mask;
- Dice loss;
- image augmentation including flips, rotations/shifts, noise, and normalization.

## Current state

### Implemented

- End-to-end experiment in [`u-net.ipynb`](u-net.ipynb).
- Dataset loading for image/mask pairs.
- Data augmentation and preprocessing.
- U-Net + ResNet34 model construction.
- Training/validation loop with Dice and pixel-accuracy reporting.
- Prediction visualization.

### Implemented but not independently verified here

- The README previously described a best/final checkpoint workflow and training settings, but the repository does not include a standalone script or published run artifact proving a specific final score.
- Results depend on the external dataset and notebook execution environment.

### Planned

No active roadmap is tracked in the repository.

A useful next step would be to record one reproducible dataset split, seed, dependency environment, and final Dice score directly in the repository.

### Intentionally unsupported / not claimed

- No claim of state-of-the-art performance.
- No claim of clinical suitability.
- No production inference service.
- No standalone `train.py` command.

## What sets this project apart

This is primarily a compact learning/implementation record: one notebook shows the complete segmentation experiment from augmentation through mask visualization.

It should be judged as a reproducible coursework/portfolio experiment, not as a new medical-imaging method.

## Evals and test series

The notebook computes Dice coefficient and pixel accuracy during training/validation and visualizes sample predictions.

What is missing from the repository today:

- a checked-in final metrics table;
- a fixed train/validation split definition;
- a saved environment/lock file;
- a clean automated run outside the notebook.

Without those artifacts, the repository should not claim a particular performance improvement.

## Future development

The smallest useful improvement is reproducibility: freeze the split, record the seed/dependencies, save one representative checkpoint/result, and document the resulting Dice score.
