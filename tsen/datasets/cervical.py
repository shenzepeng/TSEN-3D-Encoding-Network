"""Dataset classes for cervical screening images.

TSEN is data-format agnostic: datasets are described by plain CSV
manifests so that any public dataset (NIH, Intel & MobileODT Kaggle, ...)
can be converted with a simple script (see ``scripts/``).

Manifest format (training / evaluation)::

    image,label[,image_b]
    images/0001.jpg,0,images/0001_post.jpg
    images/0002.jpg,1,

* ``image``   -- path to the (first) view, absolute or relative to ``root``.
* ``label``   -- integer class label.
* ``image_b`` -- optional path to the second view of the stereo pair
                 (e.g. the post-acetic-acid image). Rows with a valid
                 ``image_b`` are returned as ``((view_a, view_b), label)``.

For unlabeled data, :class:`InferenceDataset` accepts either an image
folder or a CSV manifest with an ``image`` column.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class CervicalDataset(Dataset):
    """Labeled cervical screening dataset described by a CSV manifest.

    Args:
        manifest: path to the CSV manifest.
        root: root directory prepended to relative image paths.
        transform: transform applied to the first view.
        transform_b: transform applied to the second view (defaults to
            ``transform``). Pass an eval transform here when the second
            view should not be augmented.
    """

    def __init__(
        self,
        manifest: str,
        root: str = "",
        transform: Optional[Callable] = None,
        transform_b: Optional[Callable] = None,
    ) -> None:
        self.root = root
        self.records = pd.read_csv(manifest)
        missing = {"image", "label"} - set(self.records.columns)
        if missing:
            raise ValueError(f"Manifest {manifest} is missing columns: {sorted(missing)}")
        self.stereo = "image_b" in self.records.columns
        self.transform = transform
        self.transform_b = transform_b if transform_b is not None else transform

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, path: str) -> Image.Image:
        if self.root and not os.path.isabs(path):
            path = os.path.join(self.root, path)
        return Image.open(path).convert("RGB")

    def __getitem__(self, index: int):
        row = self.records.iloc[index]
        image_a = self._load(str(row["image"]))
        label = int(row["label"])

        has_pair = self.stereo and pd.notna(row.get("image_b")) and str(row.get("image_b")).strip() != ""
        if has_pair:
            image_b = self._load(str(row["image_b"]))
            if self.transform is not None:
                image_a = self.transform(image_a)
            if self.transform_b is not None:
                image_b = self.transform_b(image_b)
            return (image_a, image_b), label

        if self.transform is not None:
            image_a = self.transform(image_a)
        return image_a, label


class InferenceDataset(Dataset):
    """Unlabeled images from a folder or a CSV manifest (column ``image``).

    Returns ``(image_tensor, image_path)`` tuples.
    """

    def __init__(self, data_path: str, root: str = "", transform: Optional[Callable] = None) -> None:
        self.root = root
        self.transform = transform
        if os.path.isdir(data_path):
            self.paths = sorted(
                os.path.join(data_path, name)
                for name in os.listdir(data_path)
                if os.path.splitext(name)[1].lower() in IMG_EXTENSIONS
            )
        elif os.path.isfile(data_path) and data_path.lower().endswith(".csv"):
            records = pd.read_csv(data_path)
            if "image" not in records.columns:
                raise ValueError(f"Manifest {data_path} must contain an 'image' column")
            self.paths = [str(p) for p in records["image"].tolist()]
        else:
            raise ValueError(f"--data_path must be an image folder or a CSV manifest, got: {data_path}")
        if not self.paths:
            raise ValueError(f"No images found at {data_path}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        load_path = path
        if self.root and not os.path.isabs(load_path):
            load_path = os.path.join(self.root, load_path)
        image = Image.open(load_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, path
