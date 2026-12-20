import math

import torch
from torch import nn
from torch.nn import functional as F

from .window_ops import dynamic_window_partition, window_partition


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        device = x.device
        x = x + self.pe[:, :x.size(1)].to(device)
        return self.dropout(x)


class HCMAB(nn.Module):
    def __init__(self):
        super().__init__()
        self.LargeScaleEncoder = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=4, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(4),
            nn.PReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=4, out_channels=4, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(4),
            nn.PReLU(),
        )
        self.SmallScaleEncoder = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=4, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(4),
            nn.PReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=4, out_channels=4, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(4),
            nn.PReLU(),
        )
        self.mapping_l2s = nn.Sequential(
            nn.Linear(64, 16),
            nn.GELU(),
            nn.Linear(16, 4),
        )
        self.mapping_s2l = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 64),
        )
        self.Decoder = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(8),
            nn.PReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(16),
            nn.PReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(16),
            nn.PReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(in_channels=16, out_channels=8, kernel_size=(3, 3), stride=1),
            nn.InstanceNorm2d(8),
        )
        self.largesize = 4
        self.smallsize = 1
        self.dropout = 0.1
        self.channel = 4
        self.SA_large = nn.MultiheadAttention(self.largesize * self.largesize * self.channel, 1, self.dropout)
        self.SA_small = nn.MultiheadAttention(self.smallsize * self.smallsize * self.channel, 1, self.dropout)
        self.CA_large = nn.MultiheadAttention(self.largesize * self.largesize * self.channel, 1, self.dropout)
        self.CA_small = nn.MultiheadAttention(self.smallsize * self.smallsize * self.channel, 1, self.dropout)

    def self_attention(self, input_s, MHA):
        embeding_dim = input_s.size()[2]
        if MHA.training:
            PE = PositionalEncoding(embeding_dim, self.dropout).train()
        else:
            PE = PositionalEncoding(embeding_dim, self.dropout).eval()
        input_pe = PE(input_s)
        q = input_pe
        k = input_pe
        v = input_s
        a = MHA(q, k, v)[0]
        enhance = a + input_s
        return enhance

    def cross_attention(self, query, key_value, MHA):
        embeding_dim = query.size()[2]
        if MHA.training:
            PE = PositionalEncoding(embeding_dim, self.dropout).train()
        else:
            PE = PositionalEncoding(embeding_dim, self.dropout).eval()
        q_pe = PE(query)
        kv_pe = PE(key_value)
        q = q_pe
        k = kv_pe
        v = key_value
        a = MHA(q, k, v)[0]
        enhance = a + query
        return enhance

    def forward(self, input):
        window_size = input.size()[3]
        flod_win_l = nn.Fold(
            output_size=(window_size, window_size), kernel_size=(self.largesize, self.largesize),
            stride=self.largesize,
        )
        flod_win_s = nn.Fold(
            output_size=(window_size, window_size), kernel_size=(self.smallsize, self.smallsize),
            stride=self.smallsize,
        )
        unflod_win_l = nn.Unfold(kernel_size=(self.largesize, self.largesize), stride=self.largesize)
        unflod_win_s = nn.Unfold(kernel_size=(self.smallsize, self.smallsize), stride=self.smallsize)
        large_scale_f = self.LargeScaleEncoder(input)
        small_scale_f = self.SmallScaleEncoder(input)
        large_scale_f_w = unflod_win_l(large_scale_f).permute(2, 0, 1)
        small_scale_f_w = unflod_win_s(small_scale_f).permute(2, 0, 1)
        large_scale_f_w_s = self.self_attention(large_scale_f_w, self.SA_large)
        small_scale_f_w_s = self.self_attention(small_scale_f_w, self.SA_small)
        l_size = large_scale_f_w_s.size()
        s_size = small_scale_f_w_s.size()
        large_scale_f_w_s_map2s = self.mapping_l2s(
            large_scale_f_w_s.reshape(l_size[0] * l_size[1], l_size[2]),
        ).reshape(l_size[0], l_size[1], s_size[2])
        small_scale_f_w_s_map2l = self.mapping_s2l(
            small_scale_f_w_s.reshape(s_size[0] * s_size[1], s_size[2]),
        ).reshape(s_size[0], s_size[1], l_size[2])
        large_scale_f_w_s_c = self.cross_attention(large_scale_f_w_s, small_scale_f_w_s_map2l, self.CA_large)
        small_scale_f_w_s_c = self.cross_attention(small_scale_f_w_s, large_scale_f_w_s_map2s, self.CA_small)
        large_scale_f_s_c = flod_win_l(large_scale_f_w_s_c.permute(1, 2, 0))
        small_scale_f_s_c = flod_win_s(small_scale_f_w_s_c.permute(1, 2, 0))
        enhance_f = torch.cat([large_scale_f_s_c, small_scale_f_s_c], dim=1)
        enhance_f = self.Decoder(enhance_f)
        return enhance_f


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.unflod_win_1 = nn.Unfold(kernel_size=(1, 1), stride=1)

    def c_similarity(self, s, r):
        B, Nt, E = s.shape
        s = s / math.sqrt(E)
        attn = torch.bmm(s, r.transpose(-2, -1))
        attn = F.softmax(attn, dim=-1)
        return attn

    def forward(self, fixed_window, moving_window):
        fixed_patch = self.unflod_win_1(fixed_window).permute(0, 2, 1)
        moving_patch = self.unflod_win_1(moving_window).permute(0, 2, 1)
        similarity = self.c_similarity(fixed_patch, moving_patch)
        return similarity


class SGCMP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hcmab_vis = HCMAB()
        self.hcmab_ir = HCMAB()

    def forward(self, fixed_windows, moving_windows):
        assert fixed_windows.size()[0] == moving_windows.size()[0]
        att = Attention()
        device = fixed_windows.device
        window_nums, batch_size, _, window_size_f, _ = fixed_windows.size()
        window_size_m = moving_windows.size()[3]
        similaritys = torch.zeros(
            (window_nums, batch_size, int(window_size_f * window_size_f), int(window_size_m * window_size_m)),
            device=device,
        )
        for i in range(window_nums):
            fixed_window = fixed_windows[i, :, :, :, :]
            moving_window = moving_windows[i, :, :, :, :]
            fixed_enhance = self.hcmab_vis(fixed_window)
            moving_enhance = self.hcmab_ir(moving_window)
            similarity = att(fixed_enhance, moving_enhance)
            similaritys[i, :, :, :] = similarity
        return similaritys


class SGCFA(nn.Module):
    def __init__(self, small_window=16, large_window=26):
        super().__init__()
        if type(small_window) is not int or type(large_window) is not int or (small_window, large_window) != (16, 26):
            raise ValueError('SGCFA supports only small_window=16 and large_window=26')
        self.small_window = small_window
        self.large_window = large_window
        self.sgcmp = SGCMP()

    def forward(self, repr_vis, repr_ir):
        moving_windows = dynamic_window_partition(repr_ir, self.large_window, self.small_window)
        fixed_windows = window_partition(repr_vis, self.small_window, self.small_window)
        return self.sgcmp(fixed_windows, moving_windows)
