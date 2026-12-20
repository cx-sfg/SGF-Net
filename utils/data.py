"""Strict relative-path pairing and grayscale image loading."""

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm"}


def _image_names(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Image directory must exist and not be a symlink: {root}")
    names = set()
    for directory, subdirs, files in os.walk(root, followlinks=False):
        subdirs[:] = [name for name in subdirs if not (Path(directory) / name).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if path.suffix.lower() in _IMAGE_EXTENSIONS and not path.is_symlink() and path.is_file():
                names.add(path.relative_to(root).as_posix())
    return names


class PairedImageDataset(Dataset):
    """Pair visible/infrared files by their exact relative paths, including suffixes."""

    def __init__(self, vis_dir, ir_dir, img_size=256):
        if not isinstance(img_size, int) or isinstance(img_size, bool) or img_size <= 0:
            raise ValueError("img_size must be a positive integer")
        self.vis_dir = Path(vis_dir)
        self.ir_dir = Path(ir_dir)
        self.img_size = img_size
        vis_names = _image_names(self.vis_dir)
        ir_names = _image_names(self.ir_dir)
        if not vis_names and not ir_names:
            raise ValueError(f"No supported images in directories: {self.vis_dir}, {self.ir_dir}")
        if vis_names != ir_names:
            missing_ir = sorted(vis_names - ir_names)
            missing_vis = sorted(ir_names - vis_names)
            raise ValueError(
                f"Unpaired images: missing infrared in {self.ir_dir} "
                f"({len(missing_ir)}): {missing_ir[:5]}; "
                f"missing visible in {self.vis_dir} ({len(missing_vis)}): {missing_vis[:5]}"
            )
        self.relative_names = sorted(vis_names)

    def __len__(self):
        return len(self.relative_names)

    def _load(self, path):
        with Image.open(path) as image:
            image = image.convert("L").resize(
                (self.img_size, self.img_size), resample=Image.Resampling.BILINEAR
            )
            array = np.array(image, dtype=np.float32, copy=True)
        return torch.from_numpy(array).unsqueeze(0).div(255.0)

    def __getitem__(self, index):
        name = self.relative_names[index]
        return self._load(self.vis_dir / name), self._load(self.ir_dir / name), name
