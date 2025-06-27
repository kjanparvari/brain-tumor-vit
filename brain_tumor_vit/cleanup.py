from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import CleanupConfig, DEFAULT_TEST_SPLIT, DEFAULT_TRAIN_SPLIT
from .filesystem import require_directory
from .tables import PrettyTable


@dataclass(frozen=True)
class DuplicateGroup:
    digest: str
    keep: Path
    duplicates: tuple[Path, ...]


def compute_hash(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.md5()
    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def iter_image_files(
    data_dir: Path,
    *,
    splits: Iterable[str] = (DEFAULT_TRAIN_SPLIT, DEFAULT_TEST_SPLIT),
    extensions: Iterable[str] = (".jpg", ".jpeg", ".png"),
):
    normalized_extensions = tuple(extension.lower() for extension in extensions)
    for split in splits:
        split_dir = data_dir / split
        require_directory(split_dir, f"{split} split")
        for path in sorted(split_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in normalized_extensions:
                yield path


def find_duplicate_files(config: CleanupConfig) -> list[DuplicateGroup]:
    by_hash: dict[str, list[Path]] = {}
    for file_path in iter_image_files(config.data_dir, extensions=config.extensions):
        by_hash.setdefault(compute_hash(file_path), []).append(file_path)

    groups: list[DuplicateGroup] = []
    for digest, paths in sorted(by_hash.items()):
        if len(paths) > 1:
            groups.append(DuplicateGroup(digest=digest, keep=paths[0], duplicates=tuple(paths[1:])))
    return groups


def cleanup_duplicates(config: CleanupConfig) -> list[DuplicateGroup]:
    groups = find_duplicate_files(config)
    if not config.dry_run:
        for group in groups:
            for duplicate in group.duplicates:
                duplicate.unlink()
    return groups


def print_cleanup_report(groups: list[DuplicateGroup], dry_run: bool) -> None:
    table = PrettyTable(["Hash", "Keep", "Duplicate"])
    duplicate_count = 0
    for group in groups:
        for duplicate in group.duplicates:
            duplicate_count += 1
            table.add_row([group.digest[:12], str(group.keep), str(duplicate)])

    print(table if duplicate_count else "No duplicates found.")
    action = "would be removed" if dry_run else "removed"
    print(f"Duplicate files {action}: {duplicate_count}")
