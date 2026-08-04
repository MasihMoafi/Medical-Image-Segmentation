import json
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import albumentations as A
import kagglehub
import numpy as np
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


SEED = 42
IMG_SIZE = (128, 128)
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
EPOCHS = int(os.environ.get("EPOCHS", "20"))
LR = float(os.environ.get("LR", "1e-4"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "2"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "training-output"))
EXPECTED_SAMPLE_COUNT = int(os.environ.get("EXPECTED_SAMPLE_COUNT", "5635"))
PREDICTION_EXAMPLES = int(os.environ.get("PREDICTION_EXAMPLES", "8"))
DATASET_HANDLE = os.environ.get(
    "KAGGLE_DATASET_HANDLE", "anupaankarigari/ultrasound-nerve-segmentation"
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def extract_archives(root: Path) -> None:
    for archive in root.rglob("*.zip"):
        destination = archive.with_suffix("")
        if destination.exists() and any(destination.iterdir()):
            continue
        destination.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {archive} -> {destination}", flush=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(destination)


def find_training_pairs(root: Path) -> list[tuple[Path, Path]]:
    mask_files = list(root.rglob("*_mask.tif"))
    if not mask_files:
        extract_archives(root)
        mask_files = list(root.rglob("*_mask.tif"))
    if not mask_files:
        raise FileNotFoundError(f"No *_mask.tif files found under {root}")

    image_candidates: dict[str, list[Path]] = {}
    for path in root.rglob("*.tif"):
        if path.name.endswith("_mask.tif"):
            continue
        image_candidates.setdefault(path.stem, []).append(path)

    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for mask_path in sorted(mask_files):
        image_id = mask_path.stem.removesuffix("_mask")
        candidates = image_candidates.get(image_id, [])
        if not candidates:
            missing.append(image_id)
            continue
        image_path = next(
            (path for path in candidates if path.parent.name.lower() == "train"),
            candidates[0],
        )
        pairs.append((image_path, mask_path))

    if len(pairs) < 100:
        raise RuntimeError(
            f"Only {len(pairs)} image/mask pairs found from {len(mask_files)} masks; "
            f"missing examples: {missing[:10]}"
        )

    image_dirs = sorted({str(image.parent) for image, _ in pairs})
    mask_dirs = sorted({str(mask.parent) for _, mask in pairs})
    print(f"Images: {image_dirs}", flush=True)
    print(f"Masks: {mask_dirs}", flush=True)
    print(f"Matched image/mask pairs: {len(pairs)}", flush=True)
    return pairs


class NerveDataset(Dataset):
    def __init__(self, pairs: list[tuple[Path, Path]], transform: A.Compose):
        self.pairs = pairs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        image_path, mask_path = self.pairs[index]
        image = np.array(Image.open(image_path))
        mask = np.array(Image.open(mask_path), dtype=np.float32) / 255.0

        augmented = self.transform(image=image, mask=mask)
        image_tensor = augmented["image"].float()
        mask_tensor = augmented["mask"]
        if not torch.is_tensor(mask_tensor):
            mask_tensor = torch.as_tensor(mask_tensor)
        if mask_tensor.ndim == 2:
            mask_tensor = mask_tensor.unsqueeze(0)
        elif (
            mask_tensor.ndim == 3
            and mask_tensor.shape[-1] == 1
            and mask_tensor.shape[0] != 1
        ):
            mask_tensor = mask_tensor.permute(2, 0, 1)
        if mask_tensor.ndim != 3 or mask_tensor.shape[0] != 1:
            raise ValueError(f"Expected mask [1,H,W], got {tuple(mask_tensor.shape)}")
        return image_tensor, mask_tensor.float()


def binary_masks(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5
):
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    if targets.ndim == 3:
        targets = targets.unsqueeze(1)
    elif (
        targets.ndim == 4
        and targets.shape[-1] == 1
        and targets.shape[1] != 1
    ):
        targets = targets.permute(0, 3, 1, 2)
    if logits.shape != targets.shape:
        raise ValueError(
            "Prediction and target shapes must match: "
            f"{tuple(logits.shape)} vs {tuple(targets.shape)}"
        )
    return (torch.sigmoid(logits) >= threshold).float(), (targets >= 0.5).float()


def metric_sums(logits: torch.Tensor, targets: torch.Tensor):
    predictions, targets = binary_masks(logits, targets)
    predictions = predictions.flatten(1)
    targets = targets.flatten(1)
    intersection = (predictions * targets).sum(dim=1)
    pred_sum = predictions.sum(dim=1)
    target_sum = targets.sum(dim=1)
    smooth = 1e-7
    dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    iou = (intersection + smooth) / (
        pred_sum + target_sum - intersection + smooth
    )
    accuracy = predictions.eq(targets).float().mean(dim=1)
    return accuracy.sum().item(), dice.sum().item(), iou.sum().item()


def validate_metric_ranges(metrics: dict[str, float], label: str) -> None:
    for name, value in metrics.items():
        if not np.isfinite(value):
            raise ValueError(f"{label} {name} is not finite: {value}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{label} {name} is outside [0,1]: {value}")


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = accuracy_sum = dice_sum = iou_sum = 0.0
    sample_count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape != masks.shape:
                raise ValueError(
                    "Model output and target shapes must match before loss: "
                    f"{tuple(logits.shape)} vs {tuple(masks.shape)}"
                )
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            accuracy, dice, iou = metric_sums(logits.detach(), masks)
            loss_sum += loss.item() * batch_size
            accuracy_sum += accuracy
            dice_sum += dice
            iou_sum += iou
            sample_count += batch_size

    metrics = {
        "loss": loss_sum / sample_count,
        "accuracy": accuracy_sum / sample_count,
        "dice": dice_sum / sample_count,
        "iou": iou_sum / sample_count,
    }
    validate_metric_ranges(metrics, "epoch")
    return metrics


def tensor_to_grayscale(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().squeeze().numpy()
    image = np.clip((image * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    if image.shape != IMG_SIZE:
        raise ValueError(f"Expected image {IMG_SIZE}, got {image.shape}")
    return image


def add_labeled_panel(canvas: Image.Image, panel: Image.Image, x: int, label: str) -> None:
    canvas.paste(panel, (x, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((x + 4, 4), label, fill=(255, 255, 255))


def save_prediction_examples(
    model: torch.nn.Module,
    dataset: NerveDataset,
    device: torch.device,
    output_dir: Path,
    prefix: str,
    max_examples: int,
) -> list[dict]:
    prediction_dir = output_dir / "validation_predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    examples: list[dict] = []

    with torch.no_grad():
        for dataset_index in range(len(dataset)):
            image, target = dataset[dataset_index]
            if target.sum().item() == 0:
                continue

            logits = model(image.unsqueeze(0).to(device))
            prediction, binary_target = binary_masks(
                logits, target.unsqueeze(0).to(device)
            )
            prediction = prediction[0, 0].cpu()
            binary_target = binary_target[0, 0].cpu()

            target_pixels = int(binary_target.sum().item())
            predicted_pixels = int(prediction.sum().item())
            intersection = int((prediction * binary_target).sum().item())
            denominator = predicted_pixels + target_pixels
            union = predicted_pixels + target_pixels - intersection
            dice = (2.0 * intersection + 1e-7) / (denominator + 1e-7)
            iou = (intersection + 1e-7) / (union + 1e-7)

            ultrasound = tensor_to_grayscale(image)
            target_array = (binary_target.numpy() * 255).astype(np.uint8)
            prediction_array = (prediction.numpy() * 255).astype(np.uint8)

            ultrasound_panel = Image.fromarray(ultrasound, mode="L").convert("RGB")
            target_panel = Image.fromarray(target_array, mode="L").convert("RGB")
            prediction_panel = Image.fromarray(
                prediction_array, mode="L"
            ).convert("RGB")
            overlay = ultrasound_panel.copy()
            overlay_array = np.array(overlay)
            target_region = binary_target.numpy().astype(bool)
            prediction_region = prediction.numpy().astype(bool)
            overlay_array[target_region, 0] = 255
            overlay_array[prediction_region, 1] = 255
            overlay_panel = Image.fromarray(overlay_array, mode="RGB")

            panel_width, panel_height = IMG_SIZE[1], IMG_SIZE[0]
            canvas = Image.new(
                "RGB", (panel_width * 4, panel_height + 20), color=(0, 0, 0)
            )
            add_labeled_panel(canvas, ultrasound_panel, 0, "Ultrasound")
            add_labeled_panel(canvas, target_panel, panel_width, "Target")
            add_labeled_panel(
                canvas, prediction_panel, panel_width * 2, "Prediction"
            )
            add_labeled_panel(canvas, overlay_panel, panel_width * 3, "Overlay")

            filename = f"{prefix}_prediction_{len(examples):02d}.png"
            canvas.save(prediction_dir / filename)
            image_path, mask_path = dataset.pairs[dataset_index]
            examples.append(
                {
                    "file": f"validation_predictions/{filename}",
                    "dataset_index": dataset_index,
                    "image_name": image_path.name,
                    "mask_name": mask_path.name,
                    "input_shape": list(image.shape),
                    "target_shape": list(target.shape),
                    "prediction_shape": list(prediction.unsqueeze(0).shape),
                    "target_pixels": target_pixels,
                    "predicted_pixels": predicted_pixels,
                    "intersection_pixels": intersection,
                    "dice": dice,
                    "iou": iou,
                }
            )
            if len(examples) >= max_examples:
                break

    if len(examples) < max_examples:
        raise RuntimeError(
            f"Only found {len(examples)} non-empty validation masks; "
            f"needed {max_examples}"
        )
    return examples


def load_state_dict(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def main() -> None:
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; threads: {torch.get_num_threads()}", flush=True)

    dataset_root = Path(kagglehub.dataset_download(DATASET_HANDLE))
    pairs = find_training_pairs(dataset_root)
    if len(pairs) != EXPECTED_SAMPLE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLE_COUNT} pairs, found {len(pairs)}"
        )

    train_pairs, val_pairs = train_test_split(
        pairs, test_size=0.2, random_state=SEED
    )
    print(
        f"Samples: total={len(pairs)}, train={len(train_pairs)}, "
        f"val={len(val_pairs)}",
        flush=True,
    )

    train_transform = A.Compose(
        [
            A.Resize(*IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ]
    )
    val_transform = A.Compose(
        [
            A.Resize(*IMG_SIZE),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ]
    )

    train_dataset = NerveDataset(train_pairs, train_transform)
    val_dataset = NerveDataset(val_pairs, val_transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=1,
        classes=1,
    ).to(device)
    criterion = smp.losses.DiceLoss(mode="binary")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = []
    best_dice = -1.0
    best_epoch = 0
    started = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_started = time.time()
        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_metrics = run_epoch(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "seconds": round(time.time() - epoch_started, 2),
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            best_epoch = epoch
            torch.save(
                model.state_dict(),
                OUTPUT_DIR / "best_unet_nerve_segmentation.pth",
            )

        partial = {
            "status": "running",
            "device": str(device),
            "dataset_handle": DATASET_HANDLE,
            "sample_count": len(pairs),
            "train_count": len(train_pairs),
            "validation_count": len(val_pairs),
            "epochs_requested": EPOCHS,
            "best_epoch": best_epoch,
            "best_validation_dice": best_dice,
            "history": history,
        }
        (OUTPUT_DIR / "results.json").write_text(
            json.dumps(partial, indent=2), encoding="utf-8"
        )

    final_model_path = OUTPUT_DIR / "final_unet_nerve_segmentation.pth"
    best_model_path = OUTPUT_DIR / "best_unet_nerve_segmentation.pth"
    torch.save(model.state_dict(), final_model_path)

    final_examples = save_prediction_examples(
        model,
        val_dataset,
        device,
        OUTPUT_DIR,
        prefix="final",
        max_examples=PREDICTION_EXAMPLES,
    )
    model.load_state_dict(load_state_dict(best_model_path, device))
    best_examples = save_prediction_examples(
        model,
        val_dataset,
        device,
        OUTPUT_DIR,
        prefix="best",
        max_examples=PREDICTION_EXAMPLES,
    )

    final_train = history[-1]["train"]
    final_validation = history[-1]["validation"]
    all_metrics_in_unit_interval = all(
        0.0 <= value <= 1.0
        for row in history
        for split in ("train", "validation")
        for value in row[split].values()
    )
    if not all_metrics_in_unit_interval:
        raise RuntimeError("At least one recorded metric is outside [0,1]")

    prediction_manifest = {
        "best": best_examples,
        "final": final_examples,
    }
    (OUTPUT_DIR / "prediction_manifest.json").write_text(
        json.dumps(prediction_manifest, indent=2), encoding="utf-8"
    )

    results = {
        "status": "completed",
        "device": str(device),
        "dataset_handle": DATASET_HANDLE,
        "sample_count": len(pairs),
        "train_count": len(train_pairs),
        "validation_count": len(val_pairs),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "seed": SEED,
        "best_epoch": best_epoch,
        "best_validation_dice": best_dice,
        "final": history[-1],
        "training_validation_gap": {
            "dice": final_train["dice"] - final_validation["dice"],
            "loss": final_validation["loss"] - final_train["loss"],
        },
        "all_metrics_in_unit_interval": all_metrics_in_unit_interval,
        "prediction_examples": {
            "best_count": len(best_examples),
            "final_count": len(final_examples),
            "manifest": "prediction_manifest.json",
        },
        "artifacts": {
            "best_model": best_model_path.name,
            "final_model": final_model_path.name,
        },
        "total_seconds": round(time.time() - started, 2),
        "history": history,
        "comparison_note": (
            "The pre-fix accuracy values were mathematically invalid because "
            "of tensor broadcasting, so numerical improvement against them is "
            "not meaningful."
        ),
    }
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results["final"], indent=2), flush=True)
    shutil.make_archive("medical-training-output", "zip", OUTPUT_DIR)


if __name__ == "__main__":
    main()
