from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATA_DIR = Path("data")
DEFAULT_TRAIN_SPLIT = "Training"
DEFAULT_TEST_SPLIT = "Testing"
DEFAULT_CHECKPOINT = Path("best_model.pth")
DEFAULT_REPORT_DIR = Path("reports")

DEFAULT_IMAGE_SIZE = 224
DEFAULT_PATCH_SIZE = 32
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 100
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_SEED = 42
DEFAULT_NUM_WORKERS = 0
DEFAULT_TOP_K = 4


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int
    image_size: int = DEFAULT_IMAGE_SIZE
    patch_size: int = DEFAULT_PATCH_SIZE
    dim: int = 1024
    depth: int = 6
    heads: int = 16
    mlp_dim: int = 2048
    dropout: float = 0.1
    emb_dropout: float = 0.1


@dataclass(frozen=True)
class TrainingConfig:
    data_dir: Path = DEFAULT_DATA_DIR
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    checkpoint_path: Path = DEFAULT_CHECKPOINT
    report_dir: Path = DEFAULT_REPORT_DIR
    device: str = "auto"
    image_size: int = DEFAULT_IMAGE_SIZE
    patch_size: int = DEFAULT_PATCH_SIZE


@dataclass(frozen=True)
class EvaluationConfig:
    data_dir: Path = DEFAULT_DATA_DIR
    checkpoint_path: Path = DEFAULT_CHECKPOINT
    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS
    report_dir: Path = DEFAULT_REPORT_DIR
    device: str = "auto"
    image_size: int = DEFAULT_IMAGE_SIZE
    patch_size: int = DEFAULT_PATCH_SIZE


@dataclass(frozen=True)
class PredictionConfig:
    image_path: Path
    checkpoint_path: Path = DEFAULT_CHECKPOINT
    data_dir: Path = DEFAULT_DATA_DIR
    class_names: tuple[str, ...] | None = None
    top_k: int = DEFAULT_TOP_K
    output_path: Path | None = None
    device: str = "auto"
    image_size: int = DEFAULT_IMAGE_SIZE
    patch_size: int = DEFAULT_PATCH_SIZE


@dataclass(frozen=True)
class CleanupConfig:
    data_dir: Path = DEFAULT_DATA_DIR
    dry_run: bool = False
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")

