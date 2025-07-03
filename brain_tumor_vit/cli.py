from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

from . import __version__
from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT,
    DEFAULT_DATA_DIR,
    DEFAULT_EPOCHS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PATCH_SIZE,
    DEFAULT_REPORT_DIR,
    DEFAULT_TRAIN_SPLIT,
    DEFAULT_TOP_K,
    CleanupConfig,
    EvaluationConfig,
    PredictionConfig,
    TrainingConfig,
)
from .filesystem import require_directory, require_training_layout


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brain-tumor-vit",
        description="Train and run a Vision Transformer for brain tumor MRI classification.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    train = subparsers.add_parser("train", help="Train the ViT classifier.")
    train.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    train.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    train.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    train.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    train.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    train.add_argument("--device", default="auto")
    train.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    train.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    train.set_defaults(handler=_handle_train)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a checkpoint on the testing split.")
    evaluate.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    evaluate.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    evaluate.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    evaluate.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    evaluate.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    evaluate.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    evaluate.set_defaults(handler=_handle_evaluate)

    predict = subparsers.add_parser("predict", help="Predict the class for one image.")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    predict.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    predict.add_argument("--class-names", help="Comma-separated class names if data/Training is unavailable.")
    predict.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    predict.add_argument("--output", type=Path)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    predict.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    predict.set_defaults(handler=_handle_predict)

    cleanup = subparsers.add_parser("cleanup", help="Find or remove duplicate dataset images.")
    cleanup.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    cleanup.add_argument("--dry-run", action="store_true")
    cleanup.add_argument("--extensions", nargs="+", default=[".jpg", ".jpeg", ".png"])
    cleanup.set_defaults(handler=_handle_cleanup)

    diagnose = subparsers.add_parser("diagnose", help="Print environment and dataset diagnostics.")
    diagnose.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    diagnose.set_defaults(handler=_handle_diagnose)

    return parser


def _handle_train(args) -> int:
    require_training_layout(args.data_dir)
    from .train import train_model

    train_model(
        TrainingConfig(
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            num_workers=args.num_workers,
            checkpoint_path=args.checkpoint,
            report_dir=args.report_dir,
            device=args.device,
            image_size=args.image_size,
            patch_size=args.patch_size,
        )
    )
    return 0


def _handle_evaluate(args) -> int:
    require_training_layout(args.data_dir)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    from .evaluate import evaluate_model

    evaluate_model(
        EvaluationConfig(
            data_dir=args.data_dir,
            checkpoint_path=args.checkpoint,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            report_dir=args.report_dir,
            device=args.device,
            image_size=args.image_size,
            patch_size=args.patch_size,
        )
    )
    return 0


def _handle_predict(args) -> int:
    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.class_names is None:
        require_directory(args.data_dir / DEFAULT_TRAIN_SPLIT, "training split")

    from .predict import parse_class_names, predict_image

    predict_image(
        PredictionConfig(
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            class_names=parse_class_names(args.class_names),
            top_k=args.top_k,
            output_path=args.output,
            device=args.device,
            image_size=args.image_size,
            patch_size=args.patch_size,
        )
    )
    return 0


def _handle_cleanup(args) -> int:
    from .cleanup import cleanup_duplicates, print_cleanup_report

    config = CleanupConfig(
        data_dir=args.data_dir,
        dry_run=args.dry_run,
        extensions=tuple(args.extensions),
    )
    groups = cleanup_duplicates(config)
    print_cleanup_report(groups, dry_run=args.dry_run)
    return 0


def _handle_diagnose(args) -> int:
    print(f"brain-tumor-vit: {__version__}")
    print(f"python: {platform.python_version()}")
    print(f"platform: {platform.platform()}")
    for split in ("Training", "Testing"):
        split_dir = args.data_dir / split
        status = "found" if split_dir.is_dir() else "missing"
        print(f"{split}: {status} ({split_dir})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0

    try:
        return args.handler(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
