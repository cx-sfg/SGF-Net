import math

import torch
from torch import nn
from torch.nn import functional as F


def window_partition(x, window_size, stride):
    batch_size, channel, height, weight = x.size()
    unfold_win = nn.Unfold(kernel_size=(window_size, window_size), stride=stride)
    x_windows = unfold_win(x)
    x_out_windows = x_windows.reshape(
        batch_size, channel, window_size, window_size, x_windows.size()[2],
    ).permute(4, 0, 1, 2, 3)
    return x_out_windows


class WindowReconstruction(nn.Module):
    def __init__(self, height, weight, window_size, stride, channel):
        super().__init__()
        self.channel = channel
        self.window_size = window_size
        self.flod_win = nn.Fold(output_size=(height, weight), kernel_size=(window_size, window_size), stride=stride)

    def forward(self, x_windows):
        size = x_windows.size()
        x_out = x_windows.permute(1, 2, 3, 4, 0)
        x_out = x_out.reshape(size[1], self.channel * self.window_size * self.window_size, size[0])
        r_out = self.flod_win(x_out)
        return r_out


def feature_reorganization(similaritys, x):
    device = similaritys.device
    windows_num, batch_size, sw_size_pow2, lw_size_pow2 = similaritys.size()
    sw_size = int(math.sqrt(sw_size_pow2))
    lw_size = int(math.sqrt(lw_size_pow2))
    _, channel, height, weight = x.size()
    fold = nn.Fold(output_size=(sw_size, sw_size), kernel_size=(1, 1), stride=1)
    unflod_win = nn.Unfold(kernel_size=(1, 1), stride=1)
    resume_sw = WindowReconstruction(height, weight, sw_size, sw_size, channel)
    x_windows = dynamic_window_partition(x, lw_size, sw_size)
    sample_windows = torch.zeros(windows_num, batch_size, channel, sw_size, sw_size, device=device)
    for i in range(windows_num):
        for j in range(batch_size):
            x_window = x_windows[i, j, :, :, :].unsqueeze(dim=0)
            x_patchs = unflod_win(x_window).permute(0, 2, 1)
            similarity = similaritys[i, j]
            sample_patch = torch.bmm(similarity.unsqueeze(dim=0), x_patchs).permute(0, 2, 1)
            sample_window = fold(sample_patch)
            sample_windows[i, j, :, :, :] = sample_window.squeeze(dim=0)
    sample = resume_sw(sample_windows)
    return sample


def dynamic_window_partition(x, large_window_size, small_window_size, is_bewindow=True):
    batch_size, channel, height, weight = x.size()
    padding_num = int((large_window_size - small_window_size) / 2)
    center_unfold = nn.Unfold(kernel_size=(large_window_size, large_window_size), stride=small_window_size)
    x_center_w = center_unfold(F.pad(x, pad=[padding_num, padding_num, padding_num, padding_num]))
    corner_unfold = nn.Unfold(
        kernel_size=(large_window_size, large_window_size),
        stride=(height - large_window_size, weight - large_window_size),
    )
    x_corner_w = corner_unfold(x)
    top_bottom_unfold = nn.Unfold(
        kernel_size=(large_window_size, large_window_size),
        stride=(height - large_window_size, small_window_size),
    )
    x_top_bottom_w = top_bottom_unfold(F.pad(x, pad=[padding_num, padding_num, 0, 0]))
    left_right_unfold = nn.Unfold(
        kernel_size=(large_window_size, large_window_size),
        stride=(small_window_size, weight - large_window_size),
    )
    x_left_right_w = left_right_unfold(F.pad(x, pad=[0, 0, padding_num, padding_num]))
    weight_block_num = int(weight / small_window_size)
    height_block_num = int(height / small_window_size)
    m = torch.ones((1, 1, height_block_num, weight_block_num))
    m_unfold = nn.Unfold(kernel_size=(2, 2), stride=1)
    m_fold = nn.Fold(output_size=(height_block_num, weight_block_num), kernel_size=(2, 2), stride=1)
    mask = m_fold(m_unfold(m))
    mask[:, :, 0, :] = 3
    mask[:, :, height_block_num - 1, :] = 3
    mask[:, :, height_block_num - 1, weight_block_num - 1] = 1
    mask[:, :, 0, weight_block_num - 1] = 1
    mask[:, :, height_block_num - 1, 0] = 1
    mask[:, :, 0, 0] = 1
    windows = torch.zeros_like(x_center_w)
    lr_index = 2
    tb_index = 1
    corner_index = 0
    for i in range(height_block_num):
        for j in range(weight_block_num):
            index = i * weight_block_num + j
            c = mask[0, 0, i, j]
            if c == 4:
                windows[:, :, index] = x_center_w[:, :, index]
            elif c == 2:
                windows[:, :, index] = x_left_right_w[:, :, lr_index]
                lr_index += 1
            elif c == 3:
                if tb_index == weight_block_num - 1:
                    tb_index += 2
                windows[:, :, index] = x_top_bottom_w[:, :, tb_index]
                tb_index += 1
            elif c == 1:
                windows[:, :, index] = x_corner_w[:, :, corner_index]
                corner_index += 1
    if is_bewindow:
        out_windows = windows.reshape(
            batch_size, channel, large_window_size, large_window_size, windows.size()[2],
        ).permute(4, 0, 1, 2, 3)
    else:
        out_windows = windows
    return out_windows
