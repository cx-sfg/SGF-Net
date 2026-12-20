from torch import nn

from .window_ops import feature_reorganization


class SAAFF(nn.Module):
    def __init__(self):
        super().__init__()
        self.D = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=4, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=4, out_channels=1, kernel_size=(3, 3), stride=1),
        )
        self.mask_predictor = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=4, out_channels=1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, vis_features, ir_features, correspondence):
        aligned_ir = feature_reorganization(correspondence, ir_features)
        x = vis_features + aligned_ir
        fusion_out = self.D(x)
        mask_pred = self.mask_predictor(x)
        return {'fused': fusion_out, 'mask': mask_pred, 'aligned_ir': aligned_ir}
