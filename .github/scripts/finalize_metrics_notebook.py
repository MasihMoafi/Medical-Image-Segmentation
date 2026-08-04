import json
from pathlib import Path

path = Path('u-net.ipynb')
notebook = json.loads(path.read_text(encoding='utf-8'))

safe_block = '''# Shape-safe binary segmentation metrics\ndef _binary_masks(logits, targets, threshold=0.5):\n    if logits.ndim == 3:\n        logits = logits.unsqueeze(1)\n    if targets.ndim == 3:\n        targets = targets.unsqueeze(1)\n    elif targets.ndim == 4 and targets.shape[-1] == 1 and targets.shape[1] != 1:\n        targets = targets.permute(0, 3, 1, 2)\n\n    if logits.shape != targets.shape:\n        raise ValueError(\n            f"Prediction and target shapes must match; got {tuple(logits.shape)} and {tuple(targets.shape)}"\n        )\n\n    predictions = (torch.sigmoid(logits) >= threshold).float()\n    targets = (targets >= 0.5).float()\n    return predictions, targets\n\ndef dice_coefficient(logits, targets, smooth=1e-7):\n    predictions, targets = _binary_masks(logits, targets)\n    predictions = predictions.flatten(1)\n    targets = targets.flatten(1)\n    intersection = (predictions * targets).sum(dim=1)\n    denominator = predictions.sum(dim=1) + targets.sum(dim=1)\n    return ((2.0 * intersection + smooth) / (denominator + smooth)).mean()\n\ndef iou_score(logits, targets, smooth=1e-7):\n    predictions, targets = _binary_masks(logits, targets)\n    predictions = predictions.flatten(1)\n    targets = targets.flatten(1)\n    intersection = (predictions * targets).sum(dim=1)\n    union = predictions.sum(dim=1) + targets.sum(dim=1) - intersection\n    return ((intersection + smooth) / (union + smooth)).mean()\n\ndef pixel_accuracy(logits, targets):\n    predictions, targets = _binary_masks(logits, targets)\n    return predictions.eq(targets).flatten(1).float().mean(dim=1).mean()\n\n# Regression checks: all reported metrics are proportions in [0, 1].\n_test_logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])\n_test_targets = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])\nassert pixel_accuracy(_test_logits, _test_targets).item() == 1.0\nassert 0.0 <= dice_coefficient(_test_logits, _test_targets).item() <= 1.0\nassert 0.0 <= iou_score(_test_logits, _test_targets).item() <= 1.0\n\n'''

patched = 0
for cell in notebook.get('cells', []):
    if cell.get('cell_type') != 'code':
        continue
    source = cell.get('source', '')
    text = ''.join(source) if isinstance(source, list) else source
    if '# Training Loop with Metrics' not in text or 'def dice_coefficient' not in text:
        continue

    # Remove the previously appended copy, then replace the original definitions in place.
    appended = text.find('\n# Shape-safe binary segmentation metrics', text.find('# Training Loop with Metrics'))
    if appended != -1:
        text = text[:appended].rstrip() + '\n'

    start = text.find('# Corrected Metric Functions')
    if start == -1:
        start = text.find('def dice_coefficient')
    training = text.find('# Training Loop with Metrics')
    text = text[:start] + safe_block + text[training:]

    # Weight averages by sample count, not by number of batches.
    text = text.replace(
        '        train_loss += loss.item()\n        train_dice += dice_coefficient(outputs, masks).item()\n        train_acc += pixel_accuracy(outputs, masks).item()',
        '        batch_size = images.size(0)\n        train_loss += loss.item() * batch_size\n        train_dice += dice_coefficient(outputs, masks).item() * batch_size\n        train_acc += pixel_accuracy(outputs, masks).item() * batch_size'
    )
    text = text.replace('train_loss / len(train_loader)', 'train_loss / len(train_loader.dataset)')
    text = text.replace('train_dice / len(train_loader)', 'train_dice / len(train_loader.dataset)')
    text = text.replace('train_acc / len(train_loader)', 'train_acc / len(train_loader.dataset)')
    text = text.replace(
        '            val_loss += loss.item()\n            val_dice += dice_coefficient(outputs, masks).item()\n            val_acc += pixel_accuracy(outputs, masks).item()',
        '            batch_size = images.size(0)\n            val_loss += loss.item() * batch_size\n            val_dice += dice_coefficient(outputs, masks).item() * batch_size\n            val_acc += pixel_accuracy(outputs, masks).item() * batch_size'
    )
    text = text.replace('val_loss / len(val_loader)', 'val_loss / len(val_loader.dataset)')
    text = text.replace('val_dice / len(val_loader)', 'val_dice / len(val_loader.dataset)')
    text = text.replace('val_acc / len(val_loader)', 'val_acc / len(val_loader.dataset)')

    if text.find('# Shape-safe binary segmentation metrics') > text.find('# Training Loop with Metrics'):
        raise RuntimeError('Safe metrics are still defined after training')
    if 'train_loss / len(train_loader)' in text or 'val_loss / len(val_loader)' in text:
        raise RuntimeError('Batch-count averaging remains')

    cell['source'] = text
    cell['outputs'] = []
    cell['execution_count'] = None
    patched += 1

if patched == 0:
    raise RuntimeError('No training cells were finalized')

path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(f'Finalized {patched} training cell(s).')
