import os
from collections.abc import Iterator

from overdrive.data.catalog import DatasetCatalog
from overdrive.data.catalog import MetadataCatalog
from .imagenet_categories import IMAGENET_CATEGORIES

__all__ = [
    "load_imagenet",
    "register_imagenet",
]

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def _class_folders(directory: str) -> list[str]:
    with os.scandir(directory) as entries:
        return sorted(entry.name for entry in entries if not entry.name.startswith(".") and entry.is_dir())


def _iter_image_ids(split_dir: str, relative_dir: str) -> Iterator[str]:
    """
    Yield image paths relative to the split directory.
    """
    with os.scandir(os.path.join(split_dir, relative_dir)) as entries:
        for entry in sorted(entries, key=lambda item: item.name):
            if entry.name.startswith("."):
                continue
            relative_path = os.path.join(relative_dir, entry.name)
            if entry.is_dir(follow_symlinks=False):
                yield from _iter_image_ids(split_dir, relative_path)
            elif entry.name.lower().endswith(_IMAGE_EXTENSIONS) and entry.is_file():
                yield relative_path


def load_imagenet(dirname: str | os.PathLike[str], split: str, *, dataset_name: str | None = None) -> list[dict]:
    """
    Index images under ``dirname/split/<class>/`` as classification dataset dicts.

    Sorted training folder names define the category IDs. A standalone validation
    split uses its own folders. Each record contains the file name, a split-relative
    image ID, and the image-level category ID. When a dataset name is supplied,
    its metadata receives the display names in category ID order.
    """
    split_dir = os.path.join(dirname, split)
    split_folders = _class_folders(split_dir)
    class_folders = split_folders
    train_dir = os.path.join(dirname, "train")
    if split != "train" and os.path.isdir(train_dir):
        class_folders = _class_folders(train_dir)
        unknown = sorted(set(split_folders).difference(class_folders))
        if unknown:
            raise ValueError(f"Unknown class directories in '{split_dir}' relative to '{train_dir}': {', '.join(unknown)}")

    class_to_id = {folder: i for i, folder in enumerate(class_folders)}
    records = []
    for folder in split_folders:
        category_id = class_to_id[folder]
        for image_id in _iter_image_ids(split_dir, folder):
            records.append(
                {
                    "file_name": os.path.join(split_dir, image_id),
                    "image_id": image_id,
                    "category_id": category_id,
                }
            )

    if not records:
        raise ValueError(f"No images found under '{split_dir}'. Expected images in class subdirectories.")

    if dataset_name is not None:
        MetadataCatalog.get(dataset_name).thing_classes = [IMAGENET_CATEGORIES.get(folder, folder) for folder in class_folders]
    return records


def register_imagenet(name: str, dirname: str | os.PathLike[str], split: str) -> None:
    """Register a folder-based ImageNet split for lazy loading."""
    DatasetCatalog.register(name, lambda: load_imagenet(dirname, split, dataset_name=name))
    MetadataCatalog.get(name).set(image_root=os.path.join(dirname, split), split=split)
