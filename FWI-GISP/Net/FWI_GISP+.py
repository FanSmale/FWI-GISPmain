
"""
FWI-GISP+ for SEG

Created on Jan 2025

@author: Dora Liu

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LogPolarTransform(nn.Module):
    def __init__(self, output_size=(128, 128), interpolation='bilinear', radius_scale=1.0, alpha=1.0, center_ratio=(0.5, 0.25)):
        super(LogPolarTransform, self).__init__()
        self.output_size = output_size
        self.interpolation = interpolation
        self.radius_scale = radius_scale
        self.alpha = alpha
        self.center_ratio = center_ratio  # 新增属性

    def forward(self, x):
        B, C, H, W = x.size()
        out_h, out_w = self.output_size

        center_x = W * self.center_ratio[0]
        center_y = H * self.center_ratio[1]
        max_radius = 0.5 * min(H, W) * self.radius_scale

        theta = torch.linspace(0, 2 * math.pi, out_w, device=x.device)
        log_r = torch.linspace(0, 1, out_h, device=x.device) ** self.alpha
        r_linear = torch.exp(log_r * math.log(max_radius + 1)) - 1

        x_grid = center_x + r_linear[:, None] * torch.cos(theta)[None, :]
        y_grid = center_y + r_linear[:, None] * torch.sin(theta)[None, :]

        x_grid = 2.0 * x_grid / (W - 1) - 1.0
        y_grid = 2.0 * y_grid / (H - 1) - 1.0

        grid = torch.stack([x_grid, y_grid], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
        out = F.grid_sample(x, grid, mode=self.interpolation, align_corners=True)
        return out

    def inverse(self, x, output_size):
        B, C, H_log, W_log = x.size()
        out_h, out_w = output_size

        center_x = out_w * self.center_ratio[0]
        center_y = out_h * self.center_ratio[1]
        max_radius = 0.5 * min(out_h, out_w) * self.radius_scale

        y = torch.linspace(0, out_h - 1, out_h, device=x.device)
        x_ = torch.linspace(0, out_w - 1, out_w, device=x.device)
        y_grid, x_grid = torch.meshgrid(y, x_, indexing='ij')

        x_centered = x_grid - center_x
        y_centered = y_grid - center_y

        r = torch.sqrt(x_centered ** 2 + y_centered ** 2)
        theta = torch.atan2(y_centered, x_centered)
        theta = torch.where(theta < 0, theta + 2 * math.pi, theta)

        log_r = torch.log(r + 1) / math.log(max_radius + 1)
        log_r = torch.clamp(log_r, 0, 1) ** (1 / self.alpha)

        u = theta / (2 * math.pi) * 2 - 1
        v = log_r * 2 - 1

        grid = torch.stack([u, v], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
        out = F.grid_sample(x, grid, mode=self.interpolation, align_corners=True)
        return out


class MILPE(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 output_size=(128, 128), interpolation='bilinear', radius_scale=1.5, alpha=1.0,
                 center_ratio=(0.5, 0.55)):
        super(MILPE, self).__init__()
        self.logpolar = LogPolarTransform(
            output_size=output_size,
            interpolation=interpolation,
            radius_scale=radius_scale,
            alpha=alpha,
            center_ratio=center_ratio
        )
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding)

    def forward(self, x):
        x_log = self.logpolar(x)
        x_conv = self.conv(x_log)
        x_inv = self.logpolar.inverse(x_conv, output_size=(x.shape[2], x.shape[3]))
        return x_inv


class ConvNeXtBlock(nn.Module):
    expansion = 4

    def __init__(self, in_dim, out_dim, stride=1, downsample=None):
        super().__init__()
        self.downsample = downsample
        self.stride = stride
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.expanded_dim = out_dim * self.expansion


        self.dwconv = nn.Conv2d(in_dim, in_dim, kernel_size=7, padding=3, groups=in_dim, stride=stride)
        self.norm = nn.InstanceNorm2d(in_dim)


        self.pwconv1 = nn.Conv2d(in_dim, 4 * out_dim, kernel_size=1)
        self.act = nn.GELU()


        self.pwconv2 = nn.Conv2d(4 * out_dim, self.expanded_dim, kernel_size=1)


        self.gamma = nn.Parameter(torch.ones((self.expanded_dim, 1, 1)), requires_grad=True)

    def forward(self, x):
        shortcut = x
        if self.downsample is not None:
            shortcut = self.downsample(x)

        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if x.shape[2:] != shortcut.shape[2:]:
            x = F.interpolate(x, size=shortcut.shape[2:], mode='bilinear', align_corners=False)

        return shortcut + self.gamma * x


class BasicResidualBlock(nn.Module):
    expansion = 4  # 输出通道是 out_channels*expansion

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity
        out = self.relu(out)
        return out

class SeisNetR(nn.Module):
    def __init__(self, block, layers, in_channels=29):
        super(SeisNetR, self).__init__()
        self.in_channels = 64
        self.relu = nn.ReLU(inplace=True)


        self.down_conv_a = nn.Conv2d(in_channels, 64, kernel_size=7, stride=(2, 2), padding=3, bias=False)
        self.down_bn_a = nn.BatchNorm2d(64)


        self.down_conv_b = nn.Conv2d(64, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False)
        self.down_bn_b = nn.BatchNorm2d(64)
        self.mellin_conv = MILPE(
            # your setting
        )
        self.layer1 = self._make_layer(block, 64, layers[0], stride=(2, 2))

        self.layer2 = self._make_layer(block, 128, layers[1], stride=(1, 1))

        self.layer3 = self._make_layer(block, 256, layers[2], stride=(1, 1))

        self.downsample_x = nn.Sequential(
            nn.Conv2d(1024, 1024, kernel_size=3, stride=2, padding=1, bias=False),  # 50x35 -> 25x18
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, kernel_size=(3,2), stride=1, padding=0, bias=False),  # 25x18 -> 25x19
            nn.ReLU(inplace=True)
        )

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # [B,29,400,301]
        x = self.down_conv_a(x)      # -> [B,64,200,150]
        x = self.down_bn_a(x)
        x = self.relu(x)
        skip1 = x

        x = self.down_conv_b(x)      # -> [B,64,100,75]
        x = self.down_bn_b(x)
        x = self.relu(x)

        x = self.mellin_conv(x)

        skip2 = x

        x = self.layer1(x)           # -> [B,256,50,35]
        skip3 = x

        x = self.layer2(skip3)       # -> [B,512,50,35]
        x = self.layer3(x)           # -> [B,1024,50,35]

        x = self.downsample_x(x)     # -> [B,1024,25,19]

        return x, skip1, skip2, skip3





class LightASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates):
        super(LightASPP, self).__init__()
        self.convs = nn.ModuleList()
        self.convs.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        for rate in atrous_rates:
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        outputs = [conv(x) for conv in self.convs]
        return self.project(torch.cat(outputs, dim=1))

class CBAMLayer(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super(CBAMLayer, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x


class SCSEModule2d(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SCSEModule2d, self).__init__()

        self.channel_excitation = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),
            nn.Tanh(),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.spatial_excitation = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        cse_weight = self.channel_excitation(x)  # [B, C, 1, 1]
        sse_weight = self.spatial_excitation(x)  # [B, 1, H, W]

        return x * cse_weight + x * sse_weight


class SubPixelConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, upscale_factor=2):
        super(SubPixelConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * (upscale_factor ** 2),
                              kernel_size=3, padding=1, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.bn(x)
        x = self.relu(x)
        return x



class SEGGISP(nn.Module):
    def __init__(self, in_channels=29, n_classes=1, atrous_rates=[6,12]):
        super().__init__()
        self.backbone = SeisNetR(ConvNeXtBlock, [3,4,6], in_channels=in_channels)
        self.attention_high = CBAMLayer(1024)
        self.attention_mid = CBAMLayer(256)
        self.attention_skip2 = SCSEModule2d(64)
        self.attention_skip1 = SCSEModule2d(64)

        self.aspp = LightASPP(1024, 128, atrous_rates)
        self.post_aspp_attention = CBAMLayer(128)


        # Decoder blocks（
        self.decoder_stage1 = nn.Sequential(
            SubPixelConvBlock(128,128),
            nn.Conv2d(128 + 256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

        )
        self.decoder_stage2 = nn.Sequential(
            SubPixelConvBlock(256,128),
            nn.Conv2d(128 + 64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )


        self.decoder_stage3 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, n_classes, 1)
        )
        self.up_width = nn.ConvTranspose2d(
            in_channels=1,
            out_channels=1,
            kernel_size=(1, 2),
            stride=(1, 2),
            padding=0,
            output_padding=(0, 0),
            bias=False
        )

    def forward(self, x, label_dsp_dim=(201, 301)):
        # Backbone
        x, skip1, skip2, skip3 = self.backbone(x)


        # Attention
        x = self.attention_high(x)
        skip3 = self.attention_mid(skip3)
        skip2 = self.attention_skip2(skip2)
        skip1 = self.attention_skip1(skip1)


        x = self.aspp(x)                 # [B,128,6,9]
        x = self.post_aspp_attention(x)

        # ---------- Decoder Stage 1 ----------
        x = self.decoder_stage1[0](x)
        x = F.interpolate(x, size=skip3.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip3], dim=1)
        x = self.decoder_stage1[1:](x)

        # ---------- Decoder Stage 2 ----------
        x = self.decoder_stage2[0](x)
        x = F.interpolate(x, size=skip2.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip2], dim=1)
        x = self.decoder_stage2[1:](x)

        # ---------- Decoder Stage 3 ----------
        x = F.interpolate(x, size=skip1.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip1], dim=1)
        x = self.decoder_stage3(x)

        x = self.up_width(x)  # [B,1,200,302]
        if x.shape[2:] != label_dsp_dim:
            x = F.interpolate(x, size=label_dsp_dim, mode='bilinear', align_corners=False)

        return x

############################################
#       Loss Function for FWI-GISP    #
############################################


def gaussian_window(window_size, sigma, channel):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    g = g[:, None] * g[None, :]
    window = g.expand(channel, 1, window_size, window_size).contiguous()
    return window

class SSIM(nn.Module):
    def __init__(self, window_size=11, sigma=1.5, channel=1, eps=1e-6):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.eps = eps
        self.channel = channel
        self.register_buffer("window", gaussian_window(window_size, sigma, channel))

    def forward(self, x, y):
        window = self.window.to(x.device).type_as(x)

        mu_x = F.conv2d(x, window, padding=self.window_size // 2, groups=self.channel)
        mu_y = F.conv2d(y, window, padding=self.window_size // 2, groups=self.channel)

        sigma_x = F.conv2d(x * x, window, padding=self.window_size // 2, groups=self.channel) - mu_x ** 2
        sigma_y = F.conv2d(y * y, window, padding=self.window_size // 2, groups=self.channel) - mu_y ** 2
        sigma_xy = F.conv2d(x * y, window, padding=self.window_size // 2, groups=self.channel) - mu_x * mu_y

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                   ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2) + self.eps)

        return ssim_map.mean()



class Internal(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, channel=1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.ssim = SSIM(channel=channel)

    def forward(self, pred, target):
        l2_loss = F.mse_loss(pred, target)
        ssim_loss = 1 - self.ssim(pred, target)
        return self.alpha * l2_loss + self.beta * ssim_loss



class Edge(nn.Module):
    def __init__(self, lam=1.0, eps=1e-6, coarse_weight=0.3):
        super().__init__()
        self.lam = lam
        self.eps = eps
        self.coarse_weight = coarse_weight

        sx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
        sy = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32)
        self.register_buffer("sobel_x", sx.view(1,1,3,3))
        self.register_buffer("sobel_y", sy.view(1,1,3,3))
    def _gradient_mag(self, x):
        C = x.shape[1]
        kx = self.sobel_x.repeat(C, 1, 1, 1).to(x.device).type(x.dtype)
        ky = self.sobel_y.repeat(C, 1, 1, 1).to(x.device).type(x.dtype)

        gx = F.conv2d(x, kx, padding=1, groups=C)
        gy = F.conv2d(x, ky, padding=1, groups=C)
        return torch.sqrt(gx * gx + gy * gy + self.eps)

    @torch.no_grad()
    def _edge_map(self, x):
        fine = self._gradient_mag(x)
        coarse = self._gradient_mag(F.avg_pool2d(x, kernel_size=3, stride=1, padding=1))

        fine = fine / fine.amax(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        coarse = coarse / coarse.amax(dim=(2, 3), keepdim=True).clamp_min(self.eps)

        edge = (1 - self.coarse_weight) * fine + self.coarse_weight * coarse

        return edge

    def forward(self, pred, target):
        err = torch.abs(pred - target)  # L1 误差
        edge = self._edge_map(target)
        w = 1.0 + self.lam * edge
        loss = (w * err).sum() / (w.sum() + self.eps)

        return loss


############################

############################
class DSPLoss(nn.Module):
    def __init__(self, lam=1.0, alpha=1.0, beta=1.0,
                 start_balance=0.2, end_balance=0.8, max_epochs=100, channel=1):
        """
        动态混合损失函数：训练初期重内部(L2+SSIM)，后期重边界(EdgeWeighted)
        """
        super().__init__()
        self.edge_loss = Edge(lam=lam)
        self.sp_loss = Internal(alpha=alpha, beta=beta, channel=channel)
        self.start_balance = start_balance
        self.end_balance = end_balance
        self.max_epochs = max_epochs
        self.cur_epoch = 0

    def update_epoch(self, epoch):
        self.cur_epoch = epoch

    def forward(self, pred, target):
        progress = min(self.cur_epoch / self.max_epochs, 1.0)
        balance = self.start_balance + (self.end_balance - self.start_balance) * \
                  (0.5 - 0.5 * math.cos(progress * math.pi))

        # loss_edge = self.edge_loss(pred, target)   # 边界
        loss_edge, w_map = self.edge_loss(pred, target, return_map=True)
        loss_inside = self.sp_loss(pred, target)   # 内部 (L2+SSIM)

        loss = balance * loss_edge + (1 - balance) * loss_inside
        return loss, balance, w_map
