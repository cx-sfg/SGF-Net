import torch
from torch import nn


class BFE(nn.Module):
    def __init__(self):
        super().__init__()
        self.B = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=1, out_channels=4, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=4, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.B(x)


class ME(nn.Module):
    def __init__(self):
        super().__init__()
        self.E = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=32, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.E(x)


class ReconstructionDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.D_0 = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(8),
        )
        self.D = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=32, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=4, kernel_size=(3, 3), stride=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=4, out_channels=1, kernel_size=(3, 3), stride=1),
        )

    def forward(self, x):
        out_f = self.D_0(x)
        out = self.D(out_f)
        return out, out_f


class FeatureEnhancement(nn.Module):
    def __init__(self):
        super().__init__()
        self.E = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(8),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(16),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(8),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(8),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.E(x)


class DRE(nn.Module):
    def __init__(self):
        super().__init__()
        element_size = 4
        self.element_size = element_size
        channel = 8
        l_n = 16
        c_n = 16
        self.Dictionary = nn.Parameter(
            torch.FloatTensor(l_n * c_n, 1, element_size * element_size * channel),
            requires_grad=True,
        )
        nn.init.uniform_(self.Dictionary, 0, 1)
        self.unflod_win = nn.Unfold(kernel_size=(element_size, element_size), stride=element_size)
        self.CA = nn.MultiheadAttention(embed_dim=element_size * element_size * channel, num_heads=1, dropout=0)
        self.flod_win_1 = nn.Fold(
            output_size=(l_n * element_size, c_n * element_size),
            kernel_size=(element_size, element_size), stride=element_size,
        )

    def forward(self, x):
        size = x.size()
        flod_win = nn.Fold(
            output_size=(size[2], size[3]),
            kernel_size=(self.element_size, self.element_size), stride=self.element_size,
        )
        D = self.Dictionary.repeat(1, size[0], 1)
        x_w = self.unflod_win(x).permute(2, 0, 1)
        q = x_w
        k = D
        v = D
        a = self.CA(q, k, v)[0]
        representation = flod_win(a.permute(1, 2, 0))
        visible_D = self.flod_win_1(self.Dictionary.permute(1, 2, 0))
        return representation, visible_D


class SEHFR(nn.Module):
    def __init__(self):
        super().__init__()
        self.bfe = BFE()
        self.me_vis = ME()
        self.me_ir = ME()
        self.auxiliary_decoder = ReconstructionDecoder()
        self.me_shared = ME()
        self.primary_decoder = ReconstructionDecoder()
        self.enhance_vis = FeatureEnhancement()
        self.enhance_ir = FeatureEnhancement()
        self.dre_vis = DRE()
        self.dre_ir = DRE()

    def forward(self, vis, ir):
        vis_1 = self.bfe(vis)
        ir_1 = self.bfe(ir)
        vis_fe = self.me_vis(vis_1)
        ir_fe = self.me_ir(ir_1)
        vis_f = self.me_shared(vis_1)
        ir_f = self.me_shared(ir_1)
        vis_e_f = self.enhance_vis(vis_f)
        ir_e_f = self.enhance_ir(ir_f)
        repr_vis, _ = self.dre_vis(vis_e_f)
        repr_ir, _ = self.dre_ir(ir_e_f)
        return {
            'vis_features': vis_fe,
            'ir_features': ir_fe,
            'repr_vis': repr_vis,
            'repr_ir': repr_ir,
        }

    def forward_training(self, vis, ir, vis_d, ir_d):
        vis_1 = self.bfe(vis)
        vis_d_1 = self.bfe(vis_d)
        ir_1 = self.bfe(ir)
        ir_d_1 = self.bfe(ir_d)

        vis_fe = self.me_vis(vis_1)
        ir_fe = self.me_ir(ir_1)
        simple_fusion_f_1 = vis_fe + ir_fe
        fusion_image_1, fusion_f_1 = self.auxiliary_decoder(simple_fusion_f_1)
        vis_d_fe = self.me_vis(vis_d_1)
        ir_d_fe = self.me_ir(ir_d_1)
        simple_fusion_d_f_1 = vis_d_fe + ir_d_fe
        fusion_d_image_1, fusion_d_f_1 = self.auxiliary_decoder(simple_fusion_d_f_1)

        vis_f = self.me_shared(vis_1)
        ir_f = self.me_shared(ir_1)
        simple_fusion_f = vis_f + ir_f
        fusion_image, fusion_f = self.primary_decoder(simple_fusion_f)
        vis_d_f = self.me_shared(vis_d_1)
        ir_d_f = self.me_shared(ir_d_1)
        simple_fusion_d_f = vis_d_f + ir_d_f
        fusion_d_image, fusion_d_f = self.primary_decoder(simple_fusion_d_f)

        vis_e_f = self.enhance_vis(vis_f)
        ir_e_f = self.enhance_ir(ir_f)
        vis_d_e_f = self.enhance_vis(vis_d_f)
        ir_d_e_f = self.enhance_ir(ir_d_f)

        repr_vis, _ = self.dre_vis(vis_e_f)
        repr_ir, _ = self.dre_ir(ir_e_f)
        repr_vis_deformed, _ = self.dre_vis(vis_d_e_f)
        repr_ir_deformed, _ = self.dre_ir(ir_d_e_f)
        return {
            'fusion_primary': fusion_image,
            'fusion_primary_deformed': fusion_d_image,
            'primary_features': fusion_f,
            'primary_deformed_features': fusion_d_f,
            'fusion_auxiliary': fusion_image_1,
            'fusion_auxiliary_deformed': fusion_d_image_1,
            'repr_vis': repr_vis,
            'repr_ir': repr_ir,
            'repr_vis_deformed': repr_vis_deformed,
            'repr_ir_deformed': repr_ir_deformed,
            'vis_features': vis_fe,
            'ir_features': ir_d_fe,
        }
