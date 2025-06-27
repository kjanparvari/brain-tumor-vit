from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .checkpoint import load_model_state
from .config import ModelConfig, PredictionConfig
from .data import build_eval_transform, discover_class_names
from .model import TumorClassifierViT
from .reporting import format_percent, prediction_rows_from_scores, write_prediction_output
from .tables import PrettyTable
from .train import select_device


def resolve_class_names(config: PredictionConfig) -> list[str]:
    if config.class_names:
        return list(config.class_names)
    return discover_class_names(config.data_dir)


def predict_image(config: PredictionConfig):
    if not config.image_path.is_file():
        raise FileNotFoundError(f"Image not found: {config.image_path}")

    class_names = resolve_class_names(config)
    device = select_device(config.device)
    model_config = ModelConfig(
        num_classes=len(class_names),
        image_size=config.image_size,
        patch_size=config.patch_size,
    )
    model = TumorClassifierViT.from_config(model_config).to(device)
    load_model_state(model, config.checkpoint_path, device)
    model.eval()

    transform = build_eval_transform(config.image_size)
    image = Image.open(config.image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0).detach().cpu().tolist()

    rows = prediction_rows_from_scores(probabilities, class_names, config.top_k)
    table = PrettyTable(["Rank", "Class", "Confidence"])
    for row in rows:
        table.add_row([row.rank, row.class_name, format_percent(row.confidence)])
    print(table)

    if config.output_path is not None:
        write_prediction_output(rows, config.output_path)
        print(f"Prediction table saved to {config.output_path}")
    return rows


def parse_class_names(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    if not names:
        raise ValueError("--class-names must include at least one class name.")
    return names
