"""Standalone Split-FP16 2D-Accelerated RGBA VAE & Latent Format for Qwen-Image-2.1."""

import base64
import hashlib
import io
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


LATENTS_MEAN = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
]

LATENTS_STD = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
]

LATENT_RGB_FACTORS = [
    [-0.0158, -0.0115, -0.0174], [ 0.0030,  0.0120,  0.0027], [ 0.0637,  0.0470, -0.0127], [ 0.0360,  0.0661, -0.0030],
    [ 0.0159,  0.0181,  0.0082], [ 0.0132,  0.0326,  0.0169], [ 0.0191,  0.0261,  0.0136], [-0.0146, -0.0276, -0.0361],
    [ 0.0187, -0.0024, -0.0072], [-0.1059, -0.0090,  0.0350], [-0.0195, -0.0226, -0.0138], [-0.0295,  0.0024, -0.0215],
    [ 0.0191, -0.0393, -0.0001], [-0.0144, -0.0166, -0.0272], [ 0.0389,  0.0430,  0.0445], [-0.0153, -0.0336,  0.0031],
    [ 0.0339,  0.0122,  0.0220], [-0.0136, -0.0078, -0.0120], [-0.0340, -0.0282, -0.0245], [-0.0133, -0.0176, -0.0133],
    [ 0.0109, -0.0087,  0.0096], [-0.0010,  0.0044,  0.0016], [ 0.0301,  0.0053,  0.0361], [-0.0281, -0.0205, -0.0032],
    [-0.0725,  0.0002,  0.0160], [-0.0036,  0.0158,  0.0807], [ 0.0087,  0.0040, -0.0053], [-0.0260,  0.0183, -0.0077],
    [-0.0039, -0.0035, -0.0107], [-0.0026,  0.0172,  0.0237], [ 0.0088,  0.0078,  0.0078], [-0.0087, -0.0310, -0.0122],
    [-0.0027,  0.0018,  0.0094], [-0.0064,  0.0292, -0.0256], [ 0.0594,  0.1049,  0.1180], [ 0.0103, -0.0103, -0.0026],
    [-0.0091,  0.0025, -0.0015], [ 0.0178,  0.0243,  0.0292], [-0.0063, -0.0012,  0.0202], [ 0.0452,  0.0246,  0.0143],
    [ 0.0149,  0.0270,  0.0052], [ 0.1484,  0.0801,  0.0804], [-0.0120,  0.0040,  0.0010], [ 0.0181,  0.0051, -0.0021],
    [ 0.0132,  0.0050,  0.0019], [ 0.0291,  0.0020,  0.0092], [ 0.0066, -0.0410, -0.1314], [-0.1153, -0.0629, -0.0802],
    [ 0.0258,  0.0378,  0.0298], [ 0.0375,  0.1139,  0.0468], [-0.0142, -0.0126, -0.0276], [ 0.0339,  0.0153,  0.0138],
    [ 0.0346,  0.0211,  0.0267], [ 0.0369, -0.0431, -0.0993], [-0.0052, -0.0092,  0.0056], [-0.0279,  0.0410, -0.0357],
    [ 0.0036,  0.0017, -0.0083], [-0.0441, -0.0367, -0.0454], [-0.0001, -0.0092, -0.0001], [-0.0222, -0.0183, -0.0051],
    [ 0.0039,  0.0053, -0.0184], [-0.0094, -0.0075, -0.0143], [-0.0066, -0.0088, -0.0063], [ 0.0220,  0.0074,  0.0100],
]
LATENT_RGB_BIAS = [-0.1228, -0.1869, -0.3083]


def latent_process_in(z: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(LATENTS_MEAN, device=z.device, dtype=z.dtype).view(1, 64, 1, 1)
    std = torch.tensor(LATENTS_STD, device=z.device, dtype=z.dtype).view(1, 64, 1, 1)
    return (z - mean) / std


def latent_process_out(z: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(LATENTS_MEAN, device=z.device, dtype=z.dtype).view(1, 64, 1, 1)
    std = torch.tensor(LATENTS_STD, device=z.device, dtype=z.dtype).view(1, 64, 1, 1)
    return z * std + mean


_LATENT_RGB_CACHE: dict = {}


def decode_latent_preview_b64(denoised_latent: torch.Tensor, max_side: int = 320) -> Optional[str]:
    try:
        with torch.no_grad():
            lat = denoised_latent[0].detach()  # [64, H, W] on GPU or CPU
            dev_key = str(lat.device)
            fb = _LATENT_RGB_CACHE.get(dev_key)
            if fb is None:
                fb = (
                    torch.tensor(LATENT_RGB_FACTORS, device=lat.device, dtype=torch.float32),
                    torch.tensor(LATENT_RGB_BIAS, device=lat.device, dtype=torch.float32),
                )
                _LATENT_RGB_CACHE[dev_key] = fb
            factors, bias = fb
            rgb = torch.einsum("chw,cr->hwr", lat.float(), factors) + bias
            rgb = (((rgb + 1.0) * 0.5).clamp_(0.0, 1.0) * 255.0).to(torch.uint8)
            arr = rgb.cpu().numpy()
            pil = Image.fromarray(arr)
            w, h = pil.size
            scale = max_side / max(1, max(w, h))
            pil = pil.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=82)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def latent_to_preview_rgb_u8(denoised_latent: torch.Tensor) -> Optional[np.ndarray]:
    """Projects [1, 64, H, W] latent -> tiny [H, W, 3] uint8 numpy array (for async PIL/JPEG encoding)."""
    try:
        with torch.no_grad():
            lat = denoised_latent[0].detach()
            dev_key = str(lat.device)
            fb = _LATENT_RGB_CACHE.get(dev_key)
            if fb is None:
                fb = (
                    torch.tensor(LATENT_RGB_FACTORS, device=lat.device, dtype=torch.float32),
                    torch.tensor(LATENT_RGB_BIAS, device=lat.device, dtype=torch.float32),
                )
                _LATENT_RGB_CACHE[dev_key] = fb
            factors, bias = fb
            rgb = torch.einsum("chw,cr->hwr", lat.float(), factors) + bias
            rgb = (((rgb + 1.0) * 0.5).clamp_(0.0, 1.0) * 255.0).to(torch.uint8)
            return rgb.cpu().numpy()
    except Exception:
        return None


def rgb_u8_to_preview_b64(arr: np.ndarray, max_side: int = 320) -> Optional[str]:
    try:
        pil = Image.fromarray(arr)
        w, h = pil.size
        scale = max_side / max(1, max(w, h))
        pil = pil.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


# -----------------------------------------------------------------------------
# 2D-Accelerated Wan2.2 / Qwen-Image-2.1 VAE Architecture (temporal_kernel = 1)
# -----------------------------------------------------------------------------

STRIP_ELEMS = 2 ** 22  # Tighter strip ceiling (~8 MB fp16) keeps peak VRAM <380 MiB alongside resident DiT!


def strip_apply(fn, x: torch.Tensor, scale: int = 1, halo: int = 1, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    n = -(-x.numel() * scale * scale // STRIP_ELEMS)
    if n <= 1 and out is None:
        return fn(x)
    add = out is not None
    size = x.shape[-2]
    step = -(-size // n)
    for a in range(0, size, step):
        b = min(size, a + step)
        lo = max(0, a - halo)
        y = fn(x.narrow(-2, lo, min(size, b + halo) - lo)).narrow(-2, (a - lo) * scale, (b - a) * scale)
        if out is None:
            out = y.new_empty(*y.shape[:-2], size * scale, y.shape[-1])
        dst = out.narrow(-2, a * scale, (b - a) * scale)
        if add:
            dst.add_(y)
        else:
            dst.copy_(y)
    return out


class FastCausalConv3d(nn.Module):
    """Loads 5D Conv3d weights [O, I, kT, kH, kW] and executes fast 2D cuDNN conv when T=1 & kT=1."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding, padding)
        self.stride_2d = (stride[1], stride[2])
        self.pad_2d = (padding[1], padding[2])
        self.stride_3d = stride
        self._t_pad = 2 * padding[0]
        self.pad_3d = (0, padding[1], padding[2])
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, *kernel_size, dtype=torch.float16), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_channels, dtype=torch.float16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] == 1:
            # Fast 2D cuDNN TensorCore path! For kT > 1 with causal zero pad, only the last temporal slice [-1] multiplies x!
            w2d = self.weight[:, :, -1, :, :]
            y2d = F.conv2d(x.squeeze(2), w2d, self.bias, stride=self.stride_2d, padding=self.pad_2d)
            return y2d.unsqueeze(2)
        if self._t_pad > 0:
            x = F.pad(x, (0, 0, 0, 0, self._t_pad, 0))
        return F.conv3d(x, self.weight, self.bias, stride=self.stride_3d, padding=self.pad_3d)


class RMSNormVAE(nn.Module):
    def __init__(self, dim: int, images: bool = True):
        super().__init__()
        bdims = (1, 1) if images else (1, 1, 1)
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones((dim, *bdims), dtype=torch.float16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma


def conv3x3_t1(in_dim: int, out_dim: int) -> FastCausalConv3d:
    return FastCausalConv3d(in_dim, out_dim, (1, 3, 3), padding=(0, 1, 1))


class ResampleVAE(nn.Module):
    def __init__(self, dim: int, mode: str, temporal_kernel: int = 1):
        super().__init__()
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1, dtype=torch.float16),
            )
            if mode == "upsample3d":
                self.time_conv = FastCausalConv3d(dim, dim * 2, (temporal_kernel, 1, 1), padding=(temporal_kernel // 2, 0, 0))
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2), dtype=torch.float16),
            )
            if mode == "downsample3d":
                self.time_conv = FastCausalConv3d(dim, dim, (temporal_kernel, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.squeeze(2) if t == 1 else x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        if self.mode in ("upsample2d", "upsample3d"):
            x2d = strip_apply(self.resample, x2d, scale=2)
        else:
            x2d = self.resample(x2d)
        return x2d.unsqueeze(2) if t == 1 else x2d.reshape(b, t, -1, x2d.shape[-2], x2d.shape[-1]).permute(0, 2, 1, 3, 4)


class ResidualBlockVAE(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temporal_kernel: int = 1):
        super().__init__()
        self.residual = nn.Sequential(
            RMSNormVAE(in_dim, images=False),
            nn.SiLU(),
            conv3x3_t1(in_dim, out_dim),
            RMSNormVAE(out_dim, images=False),
            nn.SiLU(),
            nn.Identity(),  # matches Sequential index 5 (Dropout) in safetensors keys (.residual.6.weight)!
            conv3x3_t1(out_dim, out_dim),
        )
        self.shortcut = FastCausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return strip_apply(lambda s: self.residual(s).add_(self.shortcut(s)), x, halo=2)


class AttentionBlockVAE(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNormVAE(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, dtype=torch.float16)
        self.proj = nn.Conv2d(dim, dim, 1, dtype=torch.float16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, t, h, w = x.shape
        x2d = x.squeeze(2)
        qkv = self.to_qkv(self.norm(x2d)).reshape(b, 3, c, h * w).permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv[:, 0].unsqueeze(1), qkv[:, 1].unsqueeze(1), qkv[:, 2].unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1).permute(0, 2, 1).reshape(b, c, h, w)
        return self.proj(out).unsqueeze(2) + identity


class AvgDown3DVAE(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        x = x.view(B, C, T // self.factor_t, self.factor_t, H // self.factor_s, self.factor_s, W // self.factor_s, self.factor_s)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(B, self.out_channels, self.group_size, T // self.factor_t, H // self.factor_s, W // self.factor_s)
        return x.mean(dim=2)


class DupUp3DVAE(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = True) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        B, _, T, H, W = x.shape
        x = x.view(B, self.out_channels, self.factor_t, self.factor_s, self.factor_s, T, H, W)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(B, self.out_channels, T * self.factor_t, H * self.factor_s, W * self.factor_s)
        if first_chunk and self.factor_t > 1:
            x = x[:, :, self.factor_t - 1:, :, :]
        return x


class DownResidualBlockVAE(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, mult: int, temperal_downsample: bool, down_flag: bool):
        super().__init__()
        self.avg_shortcut = AvgDown3DVAE(in_dim, out_dim, factor_t=2 if temperal_downsample else 1, factor_s=2 if down_flag else 1)
        layers = []
        for _ in range(mult):
            layers.append(ResidualBlockVAE(in_dim, out_dim))
            in_dim = out_dim
        if down_flag:
            layers.append(ResampleVAE(out_dim, "downsample3d" if temperal_downsample else "downsample2d"))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsamples(x) + self.avg_shortcut(x)


class UpResidualBlockVAE(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, mult: int, temperal_upsample: bool, up_flag: bool):
        super().__init__()
        self.avg_shortcut = DupUp3DVAE(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2 if up_flag else 1) if up_flag else None
        layers = []
        for _ in range(mult):
            layers.append(ResidualBlockVAE(in_dim, out_dim))
            in_dim = out_dim
        if up_flag:
            layers.append(ResampleVAE(out_dim, "upsample3d" if temperal_upsample else "upsample2d"))
        self.upsamples = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_main = self.upsamples(x)
        if self.avg_shortcut is not None:
            return strip_apply(lambda s: self.avg_shortcut(s, True), x, scale=self.avg_shortcut.factor_s, halo=0, out=x_main)
        return x_main


class EncoderSubmodule(nn.Module):
    def __init__(self, dim: int = 96, z_dim: int = 64, dim_mult=(1, 2, 4, 8, 8), num_res_blocks: int = 2,
                 temperal_downsample=(False, True, True, True), image_channels: int = 4):
        super().__init__()
        dims = [dim * u for u in [1] + list(dim_mult)]
        self.encoder = nn.Module()
        self.encoder.conv1 = conv3x3_t1(image_channels, dims[0])
        downs = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_down = temperal_downsample[i] if i < len(temperal_downsample) else False
            downs.append(DownResidualBlockVAE(in_d, out_d, num_res_blocks, t_down, down_flag=(i != len(dim_mult) - 1)))
        self.encoder.downsamples = nn.Sequential(*downs)
        self.encoder.middle = nn.Sequential(ResidualBlockVAE(out_d, out_d), AttentionBlockVAE(out_d), ResidualBlockVAE(out_d, out_d))
        self.encoder.head = nn.Sequential(RMSNormVAE(out_d, images=False), nn.SiLU(), conv3x3_t1(out_d, z_dim * 2))
        self.conv1 = FastCausalConv3d(z_dim * 2, z_dim * 2, 1)

    def forward(self, x_4d: torch.Tensor) -> torch.Tensor:
        x = x_4d.unsqueeze(2)
        x = strip_apply(self.encoder.conv1, x, halo=1)
        x = self.encoder.downsamples(x)
        x = self.encoder.middle(x)
        x = self.encoder.head(x)
        mu = self.conv1(x).chunk(2, dim=1)[0].squeeze(2)
        return mu


class DecoderSubmodule(nn.Module):
    def __init__(self, dec_dim: int = 144, z_dim: int = 64, dim_mult=(1, 2, 4, 8, 8), num_res_blocks: int = 2,
                 temperal_upsample=(True, True, True, False), image_channels: int = 4):
        super().__init__()
        dims = [dec_dim * u for u in [dim_mult[-1]] + list(dim_mult)[::-1]]
        self.conv2 = FastCausalConv3d(z_dim, z_dim, 1)
        self.decoder = nn.Module()
        self.decoder.conv1 = conv3x3_t1(z_dim, dims[0])
        self.decoder.middle = nn.Sequential(ResidualBlockVAE(dims[0], dims[0]), AttentionBlockVAE(dims[0]), ResidualBlockVAE(dims[0], dims[0]))
        ups = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_up = temperal_upsample[i] if i < len(temperal_upsample) else False
            ups.append(UpResidualBlockVAE(in_d, out_d, num_res_blocks + 1, t_up, up_flag=(i != len(dim_mult) - 1)))
        self.decoder.upsamples = nn.Sequential(*ups)
        self.decoder.head = nn.Sequential(RMSNormVAE(out_d, images=False), nn.SiLU(), conv3x3_t1(out_d, image_channels))

    def forward(self, z_4d: torch.Tensor) -> torch.Tensor:
        x = self.conv2(z_4d.unsqueeze(2))
        x = self.decoder.conv1(x)
        x = self.decoder.middle(x)
        x = self.decoder.upsamples(x)
        x = strip_apply(self.decoder.head, x, halo=1)
        return x.squeeze(2)


class SplitQwen21VAE:
    """Split Encoder/Decoder FP16 VAE keeping <380 MiB transient GPU VRAM and caching encoded reference latents."""

    def __init__(self, vae_path: str | Path, device: str = "cuda", pin_on_init: bool = False):
        self.device = torch.device(device)
        sd = st.load_file(str(vae_path), device="cpu")
        enc_dim = sd["encoder.conv1.weight"].shape[0]
        dec_dim = sd["decoder.head.0.gamma"].shape[0]
        img_ch = sd["decoder.head.2.weight"].shape[0]

        self.enc = EncoderSubmodule(dim=enc_dim, z_dim=64, image_channels=img_ch)
        self.dec = DecoderSubmodule(dec_dim=dec_dim, z_dim=64, image_channels=img_ch)

        enc_sd = {k: v.to(torch.float16) for k, v in sd.items() if k.startswith("encoder.") or k.startswith("conv1.")}
        dec_sd = {k: v.to(torch.float16) for k, v in sd.items() if k.startswith("decoder.") or k.startswith("conv2.")}
        self.enc.load_state_dict(enc_sd, strict=True)
        self.dec.load_state_dict(dec_sd, strict=True)
        self.enc.eval()
        self.dec.eval()
        del sd, enc_sd, dec_sd

        if pin_on_init:
            for p in self.enc.parameters():
                p.data = p.data.pin_memory()
            for p in self.dec.parameters():
                p.data = p.data.pin_memory()

        # Keep permanent CPU weight references so GPU unload is 0ms (no D2H copy or re-pinning!)
        self._enc_cpu_params = [p.data for p in self.enc.parameters()]
        self._dec_cpu_params = [p.data for p in self.dec.parameters()]

        self._ref_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    def _stage_to_gpu(self, mod: nn.Module, cpu_params: list):
        for p, cpu_t in zip(mod.parameters(), cpu_params):
            p.data = cpu_t.to(self.device, non_blocking=True)

    def _restore_cpu(self, mod: nn.Module, cpu_params: list):
        for p, cpu_t in zip(mod.parameters(), cpu_params):
            p.data = cpu_t
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_pil_to_ref_latent(self, pil_img: Image.Image, target_w: int, target_h: int, img_hash: str = "") -> torch.Tensor:
        cache_key = f"{img_hash}_{target_w}x{target_h}" if img_hash else ""
        if cache_key and cache_key in self._ref_cache:
            self._ref_cache.move_to_end(cache_key)
            return self._ref_cache[cache_key].to(self.device, dtype=torch.float16, non_blocking=True)

        if pil_img.size != (target_w, target_h):
            pil_img = pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

        if pil_img.mode == "RGBA":
            arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        else:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
            alpha = np.ones((target_h, target_w, 1), dtype=np.float32)
            arr = np.concatenate([rgb, alpha], axis=-1)

        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float16)
        x = x * 2.0 - 1.0

        self._stage_to_gpu(self.enc, self._enc_cpu_params)
        try:
            raw_z = self.enc(x)
            norm_z = latent_process_in(raw_z)
        finally:
            self._restore_cpu(self.enc, self._enc_cpu_params)

        if cache_key:
            if len(self._ref_cache) >= 16:
                self._ref_cache.popitem(last=False)
            self._ref_cache[cache_key] = norm_z.cpu()
        return norm_z

    @torch.inference_mode()
    def decode_latent_to_pil(self, samples: torch.Tensor, keep_alpha: bool = False) -> Image.Image:
        raw_z = latent_process_out(samples.to(self.device, dtype=torch.float16))
        self._stage_to_gpu(self.dec, self._dec_cpu_params)
        try:
            out = self.dec(raw_z)
            out = ((out.float() + 1.0) * 0.5).clamp_(0.0, 1.0)
            arr = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        finally:
            self._restore_cpu(self.dec, self._dec_cpu_params)

        if keep_alpha and arr.shape[-1] == 4:
            return Image.fromarray(arr, mode="RGBA")
        return Image.fromarray(arr[:, :, :3], mode="RGB")
