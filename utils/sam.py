"""Optional SAM masks, initialized only when explicitly requested."""

import importlib
from pathlib import Path

import numpy as np
import torch


class SAMMaskProvider:
    def __init__(self, checkpoint, model_type="vit_h", device="cpu"):
        self.checkpoint = checkpoint
        self.model_type = model_type
        self.device = device
        self._predictor = None

    def _initialize(self):
        if self.checkpoint is None or not Path(self.checkpoint).is_file():
            raise FileNotFoundError(f"SAM checkpoint does not exist: {self.checkpoint}")
        try:
            sam = importlib.import_module("segment_anything")
            if not hasattr(sam, "sam_model_registry"):
                # The repository's outer directory is a namespace package.
                sam = importlib.import_module("segment_anything.segment_anything")
            registry = sam.sam_model_registry
            predictor_class = sam.SamPredictor
        except (ImportError, AttributeError, RuntimeError) as exc:
            raise RuntimeError(
                "SAM is unavailable. Use the vendored segment_anything package or an "
                "installed segment-anything package with its required dependencies. "
                f"Import failed: {exc}"
            ) from exc
        if self.model_type not in registry:
            raise ValueError(f"Unknown SAM model type: {self.model_type}")
        try:
            model = registry[self.model_type](checkpoint=str(self.checkpoint))
            model.to(self.device)
            model.eval()
            self._predictor = predictor_class(model)
        except Exception as exc:
            raise RuntimeError(
                f"Could not initialize SAM ({self.model_type}) from {self.checkpoint} "
                f"on {self.device}; check checkpoint compatibility and dependencies: {exc}"
            ) from exc

    @torch.no_grad()
    def __call__(self, visible_batch):
        if visible_batch.ndim != 4 or visible_batch.shape[1] != 1:
            raise ValueError("SAMMaskProvider expects a grayscale batch [B,1,H,W]")
        if self._predictor is None:
            device = torch.device(self.device)
            devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
            # Initializing frozen SAM must not advance the training RNG.
            with torch.random.fork_rng(devices=devices):
                self._initialize()
        output = torch.zeros_like(visible_batch)
        images = visible_batch.detach().cpu()
        if images.dtype == torch.bfloat16:
            images = images.float()
        images = images.numpy()
        for index, image in enumerate(images):
            rgb = np.repeat((image[0] * 255).astype(np.uint8)[..., None], 3, axis=-1)
            self._predictor.set_image(rgb)
            masks, _, _ = self._predictor.predict()
            if masks.any():
                output[index, 0] = torch.as_tensor(
                    masks[0], device=visible_batch.device, dtype=visible_batch.dtype
                )
        return output
