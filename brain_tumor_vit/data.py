from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .config import DEFAULT_TEST_SPLIT, DEFAULT_TRAIN_SPLIT
from .filesystem import require_directory


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class DataBundle:
    train_dataset: ImageFolder
    val_dataset: ImageFolder
    train_loader: DataLoader
    val_loader: DataLoader
    class_names: list[str]


def build_train_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def split_path(data_dir: Path, split_name: str) -> Path:
    return data_dir / split_name


def discover_class_names(data_dir: Path, split_name: str = DEFAULT_TRAIN_SPLIT) -> list[str]:
    split_dir = split_path(data_dir, split_name)
    require_directory(split_dir, f"{split_name} split")
    class_names = sorted(
        path.name for path in split_dir.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    if not class_names:
        raise ValueError(f"No class directories found in {split_dir}")
    return class_names


def create_datasets(data_dir: Path, image_size: int = 224) -> tuple[ImageFolder, ImageFolder]:
    train_dir = split_path(data_dir, DEFAULT_TRAIN_SPLIT)
    val_dir = split_path(data_dir, DEFAULT_TEST_SPLIT)
    require_directory(train_dir, "training split")
    require_directory(val_dir, "testing split")

    train_dataset = ImageFolder(train_dir, transform=build_train_transform(image_size))
    val_dataset = ImageFolder(val_dir, transform=build_eval_transform(image_size))
    if train_dataset.classes != val_dataset.classes:
        raise ValueError(
            "Training and testing classes do not match. "
            f"Training={train_dataset.classes}, Testing={val_dataset.classes}"
        )
    return train_dataset, val_dataset


def create_dataloaders(
    data_dir: Path,
    *,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 0,
    seed: int = 42,
) -> DataBundle:
    train_dataset, val_dataset = create_datasets(data_dir, image_size=image_size)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return DataBundle(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_loader=train_loader,
        val_loader=val_loader,
        class_names=list(train_dataset.classes),
    )

