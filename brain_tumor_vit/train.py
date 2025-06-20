from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from .checkpoint import save_model_state
from .config import ModelConfig, TrainingConfig
from .data import create_dataloaders
from .model import TumorClassifierViT
from .reporting import (
    EpochMetric,
    create_report_dir,
    format_duration,
    format_percent,
    write_training_metrics_csv,
    write_training_summary,
)
from .tables import PrettyTable


def select_device(device_name: str):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_labels: list[int] = []
    all_predictions: list[int] = []

    iterator = tqdm(loader, leave=False, desc="train" if is_training else "validate")
    for inputs, labels in iterator:
        inputs = inputs.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        predictions = outputs.argmax(dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
        all_labels.extend(labels.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())

    if total_samples == 0:
        raise ValueError("No samples were found in the dataset split.")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "labels": all_labels,
        "predictions": all_predictions,
    }


def build_metrics_table(metrics: list[EpochMetric]) -> PrettyTable:
    table = PrettyTable(
        [
            "Epoch",
            "Elapsed",
            "Training Loss",
            "Training Accuracy",
            "Validation Loss",
            "Validation Accuracy",
        ]
    )
    for metric in metrics:
        table.add_row(
            [
                metric.epoch,
                metric.elapsed,
                f"{metric.train_loss:.4f}",
                format_percent(metric.train_accuracy),
                f"{metric.val_loss:.4f}",
                format_percent(metric.val_accuracy),
            ]
        )
    return table


def train_model(config: TrainingConfig) -> list[EpochMetric]:
    seed_everything(config.seed)
    device = select_device(config.device)
    create_report_dir(config.report_dir)

    data = create_dataloaders(
        config.data_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    model_config = ModelConfig(
        num_classes=len(data.class_names),
        image_size=config.image_size,
        patch_size=config.patch_size,
    )
    model = TumorClassifierViT.from_config(model_config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=config.learning_rate)

    metrics: list[EpochMetric] = []
    best_accuracy = -1.0
    best_epoch = 0
    final_val = None
    started_at = time.time()

    print(f"Device: {device}")
    print(f"Classes: {', '.join(data.class_names)}")

    for epoch in range(1, config.epochs + 1):
        print(f"Epoch {epoch}/{config.epochs}")
        train_result = run_epoch(model, data.train_loader, criterion, device, optimizer)
        with torch.no_grad():
            val_result = run_epoch(model, data.val_loader, criterion, device)
        final_val = val_result

        metric = EpochMetric(
            epoch=epoch,
            elapsed=format_duration(time.time() - started_at),
            train_loss=train_result["loss"],
            train_accuracy=train_result["accuracy"],
            val_loss=val_result["loss"],
            val_accuracy=val_result["accuracy"],
        )
        metrics.append(metric)
        print(
            " | ".join(
                [
                    f"train_loss={metric.train_loss:.4f}",
                    f"train_acc={format_percent(metric.train_accuracy)}",
                    f"val_loss={metric.val_loss:.4f}",
                    f"val_acc={format_percent(metric.val_accuracy)}",
                ]
            )
        )

        if metric.val_accuracy > best_accuracy:
            best_accuracy = metric.val_accuracy
            best_epoch = metric.epoch
            save_model_state(model, config.checkpoint_path)

    print(build_metrics_table(metrics))

    matrix = None
    if final_val is not None:
        matrix = confusion_matrix(
            final_val["labels"],
            final_val["predictions"],
            labels=list(range(len(data.class_names))),
        ).tolist()

    write_training_metrics_csv(metrics, config.report_dir / "training_metrics.csv")
    write_training_summary(
        output_path=config.report_dir / "training_summary.md",
        metrics=metrics,
        class_names=data.class_names,
        best_epoch=best_epoch,
        best_accuracy=best_accuracy,
        checkpoint_path=config.checkpoint_path,
        confusion_matrix=matrix,
    )
    return metrics
