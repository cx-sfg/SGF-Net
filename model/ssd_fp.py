import torch
from torch import nn
from torch.nn import functional as F
import kornia
from kornia.filters.kernels import get_gaussian_kernel2d


class AffineTransform(nn.Module):
    def __init__(self, degrees=0, translate=0.1, return_warp=False):
        super().__init__()
        self.trs = kornia.augmentation.RandomAffine(degrees, (translate, translate), return_transform=True, p=1)
        self.return_warp = return_warp

    def forward(self, input):
        device = input.device
        batch_size, _, height, weight = input.shape
        warped, affine_param = self.trs(input)
        T = torch.FloatTensor([[2. / weight, 0, -1],
                               [0, 2. / height, -1],
                               [0, 0, 1]]).repeat(batch_size, 1, 1).to(device)
        theta = torch.inverse(torch.bmm(torch.bmm(T, affine_param), torch.inverse(T)))
        base = kornia.utils.create_meshgrid(height, weight, device=device).to(input.dtype)
        grid = F.affine_grid(theta[:, :2, :], size=input.size(), align_corners=False)
        disp = grid - base
        if self.return_warp:
            warped_grid_sample = F.grid_sample(input, grid)
            return warped_grid_sample, disp
        else:
            return disp


class ElasticTransform(nn.Module):
    def __init__(self, kernel_size=63, sigma=32, align_corners=False, mode="bilinear", return_warp=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.align_corners = align_corners
        self.mode = mode
        self.return_warp = return_warp

    def forward(self, input):
        batch_size, _, height, weight = input.shape
        device = input.device
        noise = torch.rand(batch_size, 2, height, weight, device=device) * 2 - 1
        if self.return_warp:
            warped, disp = self.elastic_transform2d(input, noise)
            return warped, disp
        else:
            disp = self.elastic_transform2d(input, noise)
            return disp

    def elastic_transform2d(self, image: torch.Tensor, noise: torch.Tensor):
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"Input image is not torch.Tensor. Got {type(image)}")
        if not isinstance(noise, torch.Tensor):
            raise TypeError(f"Input noise is not torch.Tensor. Got {type(noise)}")
        if not len(image.shape) == 4:
            raise ValueError(f"Invalid image shape, we expect BxCxHxW. Got: {image.shape}")
        if not len(noise.shape) == 4 or noise.shape[1] != 2:
            raise ValueError(f"Invalid noise shape, we expect Bx2xHxW. Got: {noise.shape}")
        device = image.device
        kernel_x = get_gaussian_kernel2d((self.kernel_size, self.kernel_size), (self.sigma, self.sigma))[None]
        kernel_y = get_gaussian_kernel2d((self.kernel_size, self.kernel_size), (self.sigma, self.sigma))[None]
        disp_x = noise[:, :1].to(device)
        disp_y = noise[:, 1:].to(device)
        disp_x = kornia.filters.filter2D(disp_x, kernel=kernel_y, border_type="constant")
        disp_y = kornia.filters.filter2D(disp_y, kernel=kernel_x, border_type="constant")
        disp = torch.cat([disp_x, disp_y], dim=1).permute(0, 2, 3, 1)
        if self.return_warp:
            b, c, h, w = image.shape
            base = kornia.utils.create_meshgrid(h, w, device=image.device).to(image.dtype)
            grid = (base + disp).clamp(-1, 1)
            warped = F.grid_sample(image, grid, align_corners=self.align_corners, mode=self.mode)
            return warped, disp
        else:
            return disp


class SSDFP(nn.Module):
    def __init__(self, ET_kernel_size=101, ET_kernel_sigma=16, AT_translate=0.01):
        super().__init__()
        self.affine = AffineTransform(translate=AT_translate)
        self.elastic = ElasticTransform(kernel_size=ET_kernel_size, sigma=ET_kernel_sigma)

    def generate_grid(self, input):
        device = input.device
        batch_size, _, height, weight = input.size()
        affine_disp = self.affine(input)
        elastic_disp = self.elastic(input)
        base = kornia.utils.create_meshgrid(height, weight).to(dtype=input.dtype).repeat(batch_size, 1, 1, 1).to(device)
        grid = base + affine_disp + elastic_disp
        return grid

    def make_transform_matrix(self, grid):
        device = grid.device
        batch_size, height, weight, _ = grid.size()
        grid_s = torch.zeros_like(grid)
        grid_s[:, :, :, 0] = ((grid[:, :, :, 0] / 2) + 0.5) * (weight - 1)
        grid_s[:, :, :, 1] = ((grid[:, :, :, 1] / 2) + 0.5) * (height - 1)
        grid_s = torch.round(grid_s).to(dtype=torch.int64)
        base_s = kornia.utils.create_meshgrid(height, weight, normalized_coordinates=False).to(dtype=grid.dtype).repeat(
            batch_size, 1, 1, 1).to(device)
        x_index = base_s.reshape([batch_size, height * weight, 2]).to(dtype=torch.int64)
        y_index = grid_s.reshape([batch_size, height * weight, 2]).to(dtype=torch.int64)
        x_index_o = x_index[:, :, 0] + x_index[:, :, 1] * height
        y_index_o = y_index[:, :, 0] + y_index[:, :, 1] * height
        mask_x_min = (y_index[:, :, 0] > -1).to(torch.int64).unsqueeze(dim=-1).repeat(1, 1, 2)
        mask_y_min = (y_index[:, :, 1] > -1).to(torch.int64).unsqueeze(dim=-1).repeat(1, 1, 2)
        mask_x_max = (y_index[:, :, 0] < weight).to(torch.int64).unsqueeze(dim=-1).repeat(1, 1, 2)
        mask_y_max = (y_index[:, :, 1] < height).to(torch.int64).unsqueeze(dim=-1).repeat(1, 1, 2)
        mask = torch.mul(torch.mul(mask_x_min, mask_y_min), torch.mul(mask_x_max, mask_y_max))
        x_index_o = torch.mul(x_index_o, mask[:, :, 0])
        y_index_o = torch.mul(y_index_o, mask[:, :, 0])
        filler = mask[:, :, 0].to(dtype=torch.float32)
        index = torch.cat([x_index_o.unsqueeze(dim=1), y_index_o.unsqueeze(dim=1)], dim=1)
        index_r = torch.cat([y_index_o.unsqueeze(dim=1), x_index_o.unsqueeze(dim=1)], dim=1)
        return index, index_r, filler

    def forward(self, image_1, image_2):
        assert image_1.size() == image_2.size()
        grid = self.generate_grid(image_1)
        index, index_r, filler = self.make_transform_matrix(grid)
        image_1_warp = F.grid_sample(image_1, grid, align_corners=False, mode='bilinear')
        image_2_warp = F.grid_sample(image_2, grid, align_corners=False, mode='bilinear')
        return image_1_warp, image_2_warp, index, index_r, filler
