import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.window_ops import dynamic_window_partition


def intensity_loss(vis, ir, fused):
    assert vis.size() == ir.size() == fused.size()
    return F.l1_loss(fused, ir) + F.l1_loss(fused, vis)


class SobelXY(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weightx', torch.tensor([
            [-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.],
        ]).reshape(1, 1, 3, 3))
        self.register_buffer('weighty', torch.tensor([
            [1., 2., 1.], [0., 0., 0.], [-1., -2., -1.],
        ]).reshape(1, 1, 3, 3))

    def forward(self, image):
        return F.conv2d(image, self.weightx, padding=1).abs() + F.conv2d(image, self.weighty, padding=1).abs()


class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel = SobelXY()

    def forward(self, vis, ir, fused):
        target = torch.maximum(self.sobel(vis[:, :1]), self.sobel(ir[:, :1]))
        return F.l1_loss(self.sobel(fused[:, :1]), target)


class CorrelationLoss(nn.Module):
    def forward(self, first, second):
        first = first - first.mean(dim=[2, 3], keepdim=True)
        second = second - second.mean(dim=[2, 3], keepdim=True)
        numerator = (first * second).sum()
        denominator = first.square().sum().sqrt() * second.square().sum().sqrt()
        return numerator / denominator


class CorrespondenceLoss(nn.Module):
    def __init__(self, img_size=256):
        super().__init__()
        self.height = img_size
        self.width = img_size

    def forward(self, correspondence, index_r):
        windows, batch_size, fixed_area, moving_area = correspondence.shape
        device = correspondence.device
        small = int(math.sqrt(fixed_area))
        large = int(math.sqrt(moving_area))
        base_index = torch.arange(self.height * self.width, device=device).reshape(self.height, self.width)
        base_index = base_index.repeat(1, 1, 1, 1).float()
        fixed_indices = nn.Unfold(kernel_size=(small, small), stride=small)(base_index)
        moving_indices = dynamic_window_partition(base_index, large, small, is_bewindow=False)
        relative_fixed = torch.arange(small * small, device=device)
        negative_log = torch.zeros(windows, batch_size, device=device)
        absolute_error = torch.zeros(windows, batch_size, device=device)
        for batch in range(batch_size):
            for window in range(windows):
                moving_absolute = moving_indices[0, :, window]
                fixed_absolute = fixed_indices[0, :, window]
                matches = (moving_absolute.unsqueeze(1) == index_r[batch, 1, :]).nonzero(as_tuple=True)
                corresponding_moving = moving_absolute[matches[0]]
                corresponding_fixed = index_r[batch, 0, :][matches[1]]
                inside = (fixed_absolute.unsqueeze(1) == corresponding_fixed).nonzero(as_tuple=True)
                fixed_absolute_inside = fixed_absolute[inside[0]]
                fixed_relative_inside = relative_fixed[inside[0]]
                moving_absolute_inside = corresponding_moving[inside[1]]
                moving_relative_inside = matches[0][inside[1]]
                nonzero = torch.logical_or(fixed_absolute_inside != 0, moving_absolute_inside != 0).nonzero()
                fixed_nonzero = fixed_relative_inside[nonzero]
                moving_nonzero = moving_relative_inside[nonzero]
                indices = torch.cat([fixed_nonzero.permute(1, 0), moving_nonzero.permute(1, 0)], dim=0)
                target = torch.sparse_coo_tensor(
                    indices, torch.ones(indices.size(1), device=device), (small * small, large * large),
                ).to_dense()
                assert target.abs().sum() != 0
                predicted = correspondence[window, batch]
                clipped = torch.clamp(predicted, 1e-6, 1 - 1e-6)
                negative_log[window, batch] = (-1 / fixed_nonzero.size(0)) * (clipped.log() * target).sum()
                absolute_error[window, batch] = F.l1_loss(predicted, target)
        return negative_log.mean(), absolute_error.mean()


class MaskConsistencyLoss(nn.Module):
    def forward(self, prediction, target):
        intersection = (prediction * target).sum()
        union = prediction.sum() + target.sum()
        return 1 - (2 * intersection + 1.0) / (union + 1.0)


class FusionObjective(nn.Module):
    def __init__(self, img_size=256):
        super().__init__()
        self.gradient = GradientLoss()
        self.correlation = CorrelationLoss()
        self.correspondence = CorrespondenceLoss(img_size)
        self.mask = MaskConsistencyLoss()

    def forward(self, outputs, vis, ir, vis_deformed, ir_deformed, index_r, mask_target):
        primary = self.gradient(vis, ir, outputs['fusion_primary']) + intensity_loss(vis, ir, outputs['fusion_primary'])
        primary = primary + self.gradient(vis_deformed, ir_deformed, outputs['fusion_primary_deformed']) + intensity_loss(vis_deformed, ir_deformed, outputs['fusion_primary_deformed'])
        auxiliary = self.gradient(vis, ir, outputs['fusion_auxiliary']) + intensity_loss(vis, ir, outputs['fusion_auxiliary'])
        auxiliary = auxiliary + self.gradient(vis_deformed, ir_deformed, outputs['fusion_auxiliary_deformed']) + intensity_loss(vis_deformed, ir_deformed, outputs['fusion_auxiliary_deformed'])
        vis_dictionary = -self.correlation(outputs['repr_vis'], outputs['primary_features'].detach()) - self.correlation(outputs['repr_vis_deformed'], outputs['primary_deformed_features'].detach())
        ir_dictionary = -self.correlation(outputs['repr_ir'], outputs['primary_features'].detach()) - self.correlation(outputs['repr_ir_deformed'], outputs['primary_deformed_features'].detach())
        same = F.mse_loss(outputs['repr_vis'], outputs['repr_ir']) + F.mse_loss(outputs['repr_vis_deformed'], outputs['repr_ir_deformed'])
        aligned = self.gradient(vis, ir, outputs['fused']) + intensity_loss(vis, ir, outputs['fused'])
        correspondence, correspondence_l1 = self.correspondence(outputs['correspondence'], index_r)
        mask = self.mask(outputs['mask'], mask_target)
        terms = {
            'fusion_primary': primary,
            'dictionary': 2 * (vis_dictionary + ir_dictionary + same),
            'fusion_aligned': aligned,
            'correspondence': 4 * (correspondence + correspondence_l1),
            'fusion_auxiliary': auxiliary,
            'mask': 0.5 * mask,
        }
        total = terms['fusion_primary'] + terms['dictionary'] + terms['fusion_aligned'] + terms['correspondence'] + terms['fusion_auxiliary'] + terms['mask']
        return total, terms
