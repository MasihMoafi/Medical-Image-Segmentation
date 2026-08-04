import ast
import json
from pathlib import Path

import pytest
import torch


METRIC_FUNCTIONS = {
    "_binary_masks",
    "dice_coefficient",
    "iou_score",
    "pixel_accuracy",
}


def load_notebook_metrics():
    notebook = json.loads(Path("u-net.ipynb").read_text(encoding="utf-8"))

    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue

        raw_source = cell.get("source", "")
        source = "".join(raw_source) if isinstance(raw_source, list) else raw_source

        # Notebook shell commands such as `!pip install ...` are not Python.
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in METRIC_FUNCTIONS
        ]
        found = {node.name for node in functions}
        if found != METRIC_FUNCTIONS:
            continue

        module = ast.Module(body=functions, type_ignores=[])
        namespace = {"torch": torch}
        exec(compile(module, f"u-net.ipynb:cell-{index}", "exec"), namespace)
        return namespace

    raise AssertionError(f"No notebook cell defines all metric functions: {sorted(METRIC_FUNCTIONS)}")


@pytest.fixture(scope="module")
def metrics():
    return load_notebook_metrics()


def assert_bounded(value):
    assert 0.0 <= value.item() <= 1.0


def test_perfect_prediction_is_one(metrics):
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])
    targets = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])

    assert metrics["pixel_accuracy"](logits, targets).item() == pytest.approx(1.0)
    assert metrics["dice_coefficient"](logits, targets).item() == pytest.approx(1.0)
    assert metrics["iou_score"](logits, targets).item() == pytest.approx(1.0)


def test_channel_last_masks_are_normalized(metrics):
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])
    targets = torch.tensor([[[[1.0], [0.0]], [[0.0], [1.0]]]])

    assert metrics["pixel_accuracy"](logits, targets).item() == pytest.approx(1.0)
    assert metrics["dice_coefficient"](logits, targets).item() == pytest.approx(1.0)
    assert metrics["iou_score"](logits, targets).item() == pytest.approx(1.0)


def test_three_dimensional_masks_are_normalized(metrics):
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])
    targets = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])

    assert metrics["pixel_accuracy"](logits, targets).item() == pytest.approx(1.0)


def test_imperfect_metrics_remain_bounded(metrics):
    logits = torch.tensor([[[[10.0, 10.0], [-10.0, -10.0]]]])
    targets = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])

    assert_bounded(metrics["pixel_accuracy"](logits, targets))
    assert_bounded(metrics["dice_coefficient"](logits, targets))
    assert_bounded(metrics["iou_score"](logits, targets))


def test_mismatched_shapes_fail_instead_of_broadcasting(metrics):
    logits = torch.zeros((1, 1, 2, 2))
    targets = torch.zeros((1, 1, 3, 2))

    with pytest.raises(ValueError, match="shapes must match"):
        metrics["pixel_accuracy"](logits, targets)
