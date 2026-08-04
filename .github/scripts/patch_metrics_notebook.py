import json
from pathlib import Path

NOTEBOOK = Path("u-net.ipynb")
MARKER = "# Shape-safe binary segmentation metrics"


def source_text(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
patched_datasets = 0
patched_metrics = 0

shape_guard = '''\n        # Always return masks as [C, H, W], matching model output [B, C, H, W].\n        if not torch.is_tensor(mask):\n            mask = torch.as_tensor(mask)\n        if mask.ndim == 2:\n            mask = mask.unsqueeze(0)\n        elif mask.ndim == 3 and mask.shape[-1] == 1 and mask.shape[0] != 1:\n            mask = mask.permute(2, 0, 1)\n        if mask.ndim != 3 or mask.shape[0] != 1:\n            raise ValueError(f"Expected mask shape [1, H, W], got {tuple(mask.shape)}")\n        mask = mask.float()\n'''

safe_metrics = '''\n\n# Shape-safe binary segmentation metrics\ndef _binary_masks(logits, targets, threshold=0.5):\n    if logits.ndim == 3:\n        logits = logits.unsqueeze(1)\n    if targets.ndim == 3:\n        targets = targets.unsqueeze(1)\n    elif targets.ndim == 4 and targets.shape[-1] == 1 and targets.shape[1] != 1:\n        targets = targets.permute(0, 3, 1, 2)\n\n    if logits.shape != targets.shape:\n        raise ValueError(\n            f"Prediction and target shapes must match; got {tuple(logits.shape)} and {tuple(targets.shape)}"\n        )\n\n    predictions = (torch.sigmoid(logits) >= threshold).float()\n    targets = (targets >= 0.5).float()\n    return predictions, targets\n\ndef dice_coefficient(logits, targets, smooth=1e-7):\n    predictions, targets = _binary_masks(logits, targets)\n    predictions = predictions.flatten(1)\n    targets = targets.flatten(1)\n    intersection = (predictions * targets).sum(dim=1)\n    denominator = predictions.sum(dim=1) + targets.sum(dim=1)\n    return ((2.0 * intersection + smooth) / (denominator + smooth)).mean()\n\ndef iou_score(logits, targets, smooth=1e-7):\n    predictions, targets = _binary_masks(logits, targets)\n    predictions = predictions.flatten(1)\n    targets = targets.flatten(1)\n    intersection = (predictions * targets).sum(dim=1)\n    union = predictions.sum(dim=1) + targets.sum(dim=1) - intersection\n    return ((intersection + smooth) / (union + smooth)).mean()\n\ndef pixel_accuracy(logits, targets):\n    predictions, targets = _binary_masks(logits, targets)\n    return predictions.eq(targets).flatten(1).float().mean(dim=1).mean()\n\n_test_logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])\n_test_targets = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])\nassert 0.0 <= pixel_accuracy(_test_logits, _test_targets).item() <= 1.0\nassert 0.0 <= dice_coefficient(_test_logits, _test_targets).item() <= 1.0\nassert 0.0 <= iou_score(_test_logits, _test_targets).item() <= 1.0\n'''

for cell in notebook.get("cells", []):
    if cell.get("cell_type") != "code":
        continue

    source = cell.get("source", "")
    text = "".join(source) if isinstance(source, list) else source

    if "class NerveDataset(Dataset):" in text and "return image, mask" in text:
        old_partial = '''            # Ensure mask is [1, H, W] if not transposed correctly by ToTensorV2\n            if mask.ndim == 3 and mask.shape[0] == IMG_SIZE[0]:  # [H, W, 1]\n                mask = mask.permute(2, 0, 1)\n'''
        text = text.replace(old_partial, "")
        if "# Always return masks as [C, H, W]" not in text:
            text = text.replace("\n        return image, mask", shape_guard + "\n        return image, mask")
            patched_datasets += 1

    if "def dice_coefficient" in text and "def pixel_accuracy" in text and MARKER not in text:
        text = text.rstrip() + safe_metrics + "\n"
        patched_metrics += 1

    cell["source"] = text
    cell["outputs"] = []
    cell["execution_count"] = None

if patched_datasets == 0:
    raise RuntimeError("No dataset cells were patched")
if patched_metrics == 0:
    raise RuntimeError("No metric cells were patched")

NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Patched {patched_datasets} dataset cell(s) and {patched_metrics} metric cell(s).")
