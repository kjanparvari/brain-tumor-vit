from pathlib import Path

from .config import DEFAULT_TEST_SPLIT, DEFAULT_TRAIN_SPLIT


def require_directory(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"Expected {description} at {path}")


def require_training_layout(data_dir: Path) -> None:
    require_directory(data_dir / DEFAULT_TRAIN_SPLIT, "training split")
    require_directory(data_dir / DEFAULT_TEST_SPLIT, "testing split")


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

