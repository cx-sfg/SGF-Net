import torch
from torch import nn

from .sa_aff import SAAFF
from .se_hfr import SEHFR
from .sg_cfa import SGCFA


class SGFNet(nn.Module):
    def __init__(self, img_size=256, small_window=16, large_window=26):
        super().__init__()
        if type(small_window) is not int or type(large_window) is not int or (small_window, large_window) != (16, 26):
            raise ValueError('SGFNet supports only small_window=16 and large_window=26')
        if type(img_size) is not int or img_size < 32 or img_size % 16 != 0:
            raise ValueError('img_size must be an integer >= 32 divisible by 16')
        self.img_size = img_size
        self.small_window = small_window
        self.large_window = large_window
        self.se_hfr = SEHFR()
        self.sg_cfa = SGCFA(small_window, large_window)
        self.sa_aff = SAAFF()

    def _validate_inputs(self, *images):
        shape = None
        device = None
        dtype = None
        for image in images:
            if not isinstance(image, torch.Tensor):
                raise TypeError('Inputs must be torch.Tensor images')
            if image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 1:
                raise ValueError('Inputs must have nonempty BCHW shape with one channel')
            if image.shape[2:] != (self.img_size, self.img_size):
                raise ValueError(f'Inputs must be square with spatial size {self.img_size}')
            if not image.is_floating_point():
                raise TypeError('Inputs must have a floating-point dtype')
            if shape is not None and image.shape != shape:
                raise ValueError('All input images must have the same shape')
            if device is not None and image.device != device:
                raise ValueError('All input images must be on the same device')
            if dtype is not None and image.dtype != dtype:
                raise ValueError('All input images must have the same dtype')
            shape = image.shape
            device = image.device
            dtype = image.dtype

    def forward(self, vis, ir):
        self._validate_inputs(vis, ir)
        features = self.se_hfr(vis, ir)
        correspondence = self.sg_cfa(features['repr_vis'], features['repr_ir'])
        outputs = self.sa_aff(features['vis_features'], features['ir_features'], correspondence)
        outputs['correspondence'] = correspondence
        return outputs

    def forward_training(self, vis, ir, vis_deformed, ir_deformed):
        self._validate_inputs(vis, ir, vis_deformed, ir_deformed)
        outputs = self.se_hfr.forward_training(vis, ir, vis_deformed, ir_deformed)
        correspondence = self.sg_cfa(outputs['repr_vis'], outputs['repr_ir_deformed'])
        outputs.update(self.sa_aff(outputs['vis_features'], outputs['ir_features'], correspondence))
        outputs['correspondence'] = correspondence
        return outputs
