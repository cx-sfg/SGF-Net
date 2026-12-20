"""Image output utilities."""

from pathlib import Path

import cv2
import numpy as np
import torch


def save_image(tensor, path):
    """Save one image using the original min-max, uint8 and JPEG pipeline."""
    path = Path(path)
    if path.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError("save_image requires an explicit .jpg or .jpeg output path")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("save_image expects a torch.Tensor")
    image = tensor.detach()
    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError("save_image accepts only a single image, not multiple batches")
        image = image[0]
    if image.ndim == 3:
        if image.shape[0] == 1:
            image = image[0]
        elif image.shape[0] == 3:
            image = image.permute(1, 2, 0)
        else:
            raise ValueError("save_image accepts only 1 or 3 channels")
    elif image.ndim != 2:
        raise ValueError("Expected [H,W], [1,H,W], [3,H,W], or a single-image batch")
    if any(size == 0 for size in image.shape):
        raise ValueError("save_image cannot save an empty image")
    array = image.cpu().numpy()
    minimum = array.min()
    maximum = array.max()
    if maximum > minimum:
        array = (array - minimum) / (maximum - minimum)
    else:
        array = np.zeros_like(array)
    array = (array * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), array):
        raise OSError(f"Failed to save image: {path}")
