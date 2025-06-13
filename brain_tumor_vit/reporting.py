from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .filesystem import ensure_dir, ensure_parent_dir


@dataclass(frozen=True)
class EpochMetric:
    epoch: int
    elapsed: str
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


@dataclass(frozen=True)
class PredictionRow:
    rank: int
    class_name: str
    confidence: float


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    header_line = "| " + " | ".join(str(header) for header in headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    row_lines = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line, *row_lines])


def confusion_matrix_markdown(matrix: Sequence[Sequence[int]], class_names: Sequence[str]) -> str:
    rows = []
    for class_name, counts in zip(class_names, matrix):
        rows.append([class_name, *[int(count) for count in counts]])
    return format_markdown_table(["Actual \\ Predicted", *class_names], rows)


def metrics_markdown(metrics: Sequence[EpochMetric]) -> str:
    rows = [
        [
            metric.epoch,
            metric.elapsed,
            f"{metric.train_loss:.4f}",
            format_percent(metric.train_accuracy),
            f"{metric.val_loss:.4f}",
            format_percent(metric.val_accuracy),
        ]
        for metric in metrics
    ]
    return format_markdown_table(
        [
            "Epoch",
            "Elapsed",
            "Training Loss",
            "Training Accuracy",
            "Validation Loss",
            "Validation Accuracy",
        ],
        rows,
    )


def prediction_rows_from_scores(
    scores: Sequence[float],
    class_names: Sequence[str],
    top_k: int,
    *,
    scores_are_logits: bool = False,
) -> list[PredictionRow]:
    if len(scores) != len(class_names):
        raise ValueError("The number of scores must match the number of class names.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    values = list(float(score) for score in scores)
    if scores_are_logits:
        max_logit = max(values)
        exp_values = [math.exp(value - max_logit) for value in values]
        total = sum(exp_values)
        values = [value / total for value in exp_values]

    ranked = sorted(
        enumerate(values),
        key=lambda item: item[1],
        reverse=True,
    )[: min(top_k, len(values))]
    return [
        PredictionRow(rank=index + 1, class_name=class_names[class_index], confidence=score)
        for index, (class_index, score) in enumerate(ranked)
    ]


def prediction_markdown(rows: Sequence[PredictionRow]) -> str:
    return format_markdown_table(
        ["Rank", "Class", "Confidence"],
        [[row.rank, row.class_name, format_percent(row.confidence)] for row in rows],
    )


def write_training_metrics_csv(metrics: Sequence[EpochMetric], output_path: Path) -> None:
    ensure_parent_dir(output_path)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "epoch",
                "elapsed",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
            ]
        )
        for metric in metrics:
            writer.writerow(
                [
                    metric.epoch,
                    metric.elapsed,
                    f"{metric.train_loss:.6f}",
                    f"{metric.train_accuracy:.6f}",
                    f"{metric.val_loss:.6f}",
                    f"{metric.val_accuracy:.6f}",
                ]
            )


def write_training_summary(
    *,
    output_path: Path,
    metrics: Sequence[EpochMetric],
    class_names: Sequence[str],
    best_epoch: int,
    best_accuracy: float,
    checkpoint_path: Path,
    confusion_matrix: Sequence[Sequence[int]] | None = None,
) -> None:
    ensure_parent_dir(output_path)
    class_table = format_markdown_table(
        ["Index", "Class"],
        [[index, class_name] for index, class_name in enumerate(class_names)],
    )
    sections = [
        "# Training Summary",
        "",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Best epoch: {best_epoch}",
        f"- Best validation accuracy: {format_percent(best_accuracy)}",
        "",
        "## Classes",
        "",
        class_table,
        "",
        "## Epoch Metrics",
        "",
        metrics_markdown(metrics),
    ]
    if confusion_matrix is not None:
        sections.extend(
            [
                "",
                "## Final Validation Confusion Matrix",
                "",
                confusion_matrix_markdown(confusion_matrix, class_names),
            ]
        )
    output_path.write_text("\n".join(sections) + "\n", encoding="utf-8")


def write_evaluation_summary(
    *,
    output_path: Path,
    checkpoint_path: Path,
    accuracy: float,
    loss: float,
    class_names: Sequence[str],
    confusion_matrix: Sequence[Sequence[int]],
) -> None:
    ensure_parent_dir(output_path)
    content = "\n".join(
        [
            "# Evaluation Summary",
            "",
            f"- Checkpoint: `{checkpoint_path}`",
            f"- Loss: {loss:.4f}",
            f"- Accuracy: {format_percent(accuracy)}",
            "",
            "## Confusion Matrix",
            "",
            confusion_matrix_markdown(confusion_matrix, class_names),
            "",
        ]
    )
    output_path.write_text(content, encoding="utf-8")


def write_prediction_output(rows: Sequence[PredictionRow], output_path: Path) -> None:
    ensure_parent_dir(output_path)
    if output_path.suffix.lower() == ".csv":
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["rank", "class", "confidence"])
            for row in rows:
                writer.writerow([row.rank, row.class_name, f"{row.confidence:.6f}"])
        return

    output_path.write_text(prediction_markdown(rows) + "\n", encoding="utf-8")


def create_report_dir(report_dir: Path) -> None:
    ensure_dir(report_dir)

