from __future__ import annotations

from pathlib import Path

import torch

from .filesystem import ensure_parent_dir


def save_model_state(model, checkpoint_path: Path) -> None:
    ensure_parent_dir(checkpoint_path)
    torch.save(model.state_dict(), checkpoint_path)


def load_model_state(model, checkpoint_path: Path, device) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)

