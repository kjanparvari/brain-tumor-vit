from __future__ import annotations

import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from .checkpoint import load_model_state
from .config import EvaluationConfig, ModelConfig
from .data import create_dataloaders
from .model import TumorClassifierViT
from .reporting import confusion_matrix_markdown, create_report_dir, format_percent, write_evaluation_summary
from .tables import PrettyTable
from .train import run_epoch, select_device


def evaluate_model(config: EvaluationConfig) -> dict[str, object]:
    device = select_device(config.device)
    create_report_dir(config.report_dir)
    data = create_dataloaders(
        config.data_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers,
    )

    model_config = ModelConfig(
        num_classes=len(data.class_names),
        image_size=config.image_size,
        patch_size=config.patch_size,
    )
    model = TumorClassifierViT.from_config(model_config).to(device)
    load_model_state(model, config.checkpoint_path, device)
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        result = run_epoch(model, data.val_loader, criterion, device)

    matrix = confusion_matrix(
        result["labels"],
        result["predictions"],
        labels=list(range(len(data.class_names))),
    ).tolist()

    table = PrettyTable(["Metric", "Value"])
    table.add_row(["Checkpoint", str(config.checkpoint_path)])
    table.add_row(["Loss", f"{result['loss']:.4f}"])
    table.add_row(["Accuracy", format_percent(result["accuracy"])])
    print(table)
    print(confusion_matrix_markdown(matrix, data.class_names))

    write_evaluation_summary(
        output_path=config.report_dir / "evaluation_summary.md",
        checkpoint_path=config.checkpoint_path,
        accuracy=result["accuracy"],
        loss=result["loss"],
        class_names=data.class_names,
        confusion_matrix=matrix,
    )
    return {
        "loss": result["loss"],
        "accuracy": result["accuracy"],
        "confusion_matrix": matrix,
        "class_names": data.class_names,
    }
