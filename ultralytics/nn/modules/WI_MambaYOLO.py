import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial
from typing import Callable, Any

from .common_utils_mbyolo import *
from .mamba_yolo import SS2D, LSBlock

__all__ = ( "WSI_Stem", "C2S_IWT", "F_CVM", "F_CVSBlock", "F_CVXBlock")


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class HaarWaveletDownsampling(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        pad_h = H % 2
        pad_w = W % 2
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        x00 = x[..., 0::2, 0::2]
        x01 = x[..., 0::2, 1::2]
        x10 = x[..., 1::2, 0::2]
        x11 = x[..., 1::2, 1::2]

        x_LL = (x00 + x01 + x10 + x11) * 0.5
        x_LH = (-x00 - x01 + x10 + x11) * 0.5
        x_HL = (-x00 + x01 - x10 + x11) * 0.5
        x_HH = (x00 - x01 - x10 + x11) * 0.5

        return torch.cat([x_LL, x_LH, x_HL, x_HH], dim=1)

class C2S_IWT(nn.Module):
    def __init__(self, upscale_factor=2):
        super().__init__()
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=upscale_factor)

    def forward(self, ll, lh, hl, hh, orig_h=None, orig_w=None):
        x00 = (ll - lh - hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll + lh + hl + hh) * 0.5

        out = torch.cat([x00, x01, x10, x11], dim=1)

        out = self.pixel_shuffle(out)

        if orig_h is not None and orig_w is not None:
            if out.shape[2] != orig_h or out.shape[3] != orig_w:
                out = out[:, :, :orig_h, :orig_w]

        return out

    def forward_concat(self, concat_features, orig_h=None, orig_w=None):
        ll, lh, hl, hh = concat_features.chunk(4, dim=1)
        return self.forward(ll, lh, hl, hh, orig_h, orig_w)



class WSI_Stem(nn.Module):
    def __init__(self, inp=3, embed_dim=64, ks=3):
        super().__init__()
        self.hidden_dims = embed_dim // 2

        self.main_path = nn.Sequential(
            nn.Conv2d(inp, self.hidden_dims, kernel_size=ks, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.hidden_dims),
            nn.GELU(),
            nn.Conv2d(self.hidden_dims, embed_dim, kernel_size=ks, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU()
        )

        self.dwt = HaarWaveletDownsampling()

        self.edge_proj = nn.Sequential(
            nn.Conv2d(9, 1, kernel_size=3, stride=1, padding=1, bias=True),
            nn.Sigmoid()
        )
        self.mask_pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x_main = self.main_path(x)
        x_dwt = self.dwt(x)
        ll, lh, hl, hh = x_dwt.chunk(4, dim=1)
        high_freq_edges = torch.cat([lh, hl, hh], dim=1)
        edge_mask = self.edge_proj(high_freq_edges)
        edge_mask_aligned = self.mask_pool(edge_mask)
        out = x_main * (1.0 + edge_mask_aligned)
        return out

class F_CVM(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., channels_first=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        hidden_features = int(2 * hidden_features / 3)
        self.fc1 = nn.Conv2d(in_features, hidden_features * 2, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, bias=True,
                                groups=hidden_features)

        self.high_proj = nn.Sequential(
            nn.Conv2d(in_features * 3, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x, high_freq=None):
        x1, v = self.fc1(x).chunk(2, dim=1)

        if high_freq is not None:
            freq_gate_up = F.interpolate(high_freq, size=x1.shape[2:], mode='bilinear', align_corners=False)
            x1 = x1 * self.high_proj(freq_gate_up)

        x_fused = self.act(self.dwconv(x1) + x1) * v
        x_fused = self.drop(x_fused)
        out = self.fc2(x_fused)
        out = self.drop(out)
        return out

class F_CVSBlock(nn.Module):
    def __init__(
            self,
            in_channels: int = 0,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(LayerNorm2d, eps=1e-6),
            ssm_d_state: int = 16,
            ssm_ratio=2.0,
            ssm_rank_ratio=2.0,
            ssm_dt_rank: Any = "auto",
            ssm_act_layer=nn.SiLU,
            ssm_conv: int = 3,
            ssm_conv_bias=True,
            ssm_drop_rate: float = 0,
            ssm_init="v0",
            forward_type="v2",
            mlp_ratio=4.0,
            mlp_act_layer=nn.GELU,
            mlp_drop_rate: float = 0.0,
            use_checkpoint: bool = False,
            post_norm: bool = False,
            **kwargs,
    ):
        super().__init__()
        self.ssm_branch = ssm_ratio > 0
        self.mlp_branch = mlp_ratio > 0
        self.use_checkpoint = use_checkpoint
        self.post_norm = post_norm

        self.proj_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU()
        )

        self.lsblock = LSBlock(hidden_dim, hidden_dim)

        if self.ssm_branch:
            self.dwt = HaarWaveletDownsampling()
            self.idwt = C2S_IWT()

            self.norm_ll = norm_layer(hidden_dim)
            self.ss2d_ll = SS2D(
                d_model=hidden_dim, d_state=ssm_d_state, ssm_ratio=ssm_ratio, ssm_rank_ratio=ssm_rank_ratio,
                dt_rank=ssm_dt_rank, act_layer=ssm_act_layer, d_conv=ssm_conv, conv_bias=ssm_conv_bias,
                dropout=ssm_drop_rate, initialize=ssm_init, forward_type=forward_type,
            )

            self.align_ll = nn.Sequential(
                norm_layer(hidden_dim),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=False)
            )

            self.high_freq_conv = nn.Sequential(
                nn.Conv2d(hidden_dim * 3, hidden_dim * 3, kernel_size=3, padding=1, groups=hidden_dim * 3, bias=False),
                nn.BatchNorm2d(hidden_dim * 3),
                nn.GELU(),
                nn.Conv2d(hidden_dim * 3, hidden_dim * 3, kernel_size=1, bias=False)
            )

            self.freq_gate = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True),
                nn.Sigmoid()
            )
            nn.init.constant_(self.freq_gate[0].bias, 0.0)
            self.gate_scale = nn.Parameter(torch.zeros(1, 1, 1, 1))

        self.drop_path = DropPath(drop_path) if 'DropPath' in globals() else nn.Identity()

        if self.mlp_branch:
            self.norm2 = norm_layer(hidden_dim)
            mlp_hidden_dim = int(hidden_dim * mlp_ratio)
            self.mlp = F_CVM(
                in_features=hidden_dim, hidden_features=mlp_hidden_dim, act_layer=mlp_act_layer,
                drop=mlp_drop_rate, channels_first=False
            )

    def forward(self, input: torch.Tensor):
        x = self.proj_conv(input)
        skip = x
        high_out_pass = None

        if self.ssm_branch:
            x_dwt = self.dwt(x)
            ll, lh, hl, hh = x_dwt.chunk(4, dim=1)

            high_freq = torch.cat([lh, hl, hh], dim=1)
            high_out = self.high_freq_conv(high_freq)
            high_out_pass = high_out

            ll_out = self.ss2d_ll(self.norm_ll(ll))
            ll_out_aligned = self.align_ll(ll_out)

            max_pool = torch.max(high_out, dim=1, keepdim=True)[0]
            avg_pool = torch.mean(high_out, dim=1, keepdim=True)
            pool_cat = torch.cat([max_pool, avg_pool], dim=1)
            gate_map = self.freq_gate(pool_cat)

            lh_out, hl_out, hh_out = high_out.chunk(3, dim=1)
            B, C, H, W = x.shape
            ssm_out = self.idwt(ll_out_aligned, lh_out, hl_out, hh_out, orig_h=H, orig_w=W)

            gate_map_up = F.interpolate(gate_map, size=ssm_out.shape[2:], mode='bilinear', align_corners=False)
            ssm_out = self.lsblock(ssm_out) * (1.0 + self.gate_scale * gate_map_up)
            x = skip + self.drop_path(ssm_out)

        if self.mlp_branch:
            x = x + self.drop_path(self.mlp(self.norm2(x), high_freq=high_out_pass))

        return x


class F_CVXBlock(nn.Module):
    def __init__(
            self,
            in_channels: int = 0,
            hidden_dim: int = 0,
            n: int = 1,
            mlp_ratio=4.0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(LayerNorm2d, eps=1e-6),
            ssm_d_state: int = 16,
            ssm_ratio=2.0,
            ssm_rank_ratio=2.0,
            ssm_dt_rank: Any = "auto",
            ssm_act_layer=nn.SiLU,
            ssm_conv: int = 3,
            ssm_conv_bias=True,
            ssm_drop_rate: float = 0,
            ssm_init="v0",
            forward_type="v2",
            mlp_act_layer=nn.GELU,
            mlp_drop_rate: float = 0.0,
            use_checkpoint: bool = False,
            post_norm: bool = False,
            **kwargs,
    ):
        super().__init__()

        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU()
        ) if in_channels != hidden_dim else nn.Identity()

        self.hidden_dim = hidden_dim

        self.dwt = HaarWaveletDownsampling()
        self.idwt = C2S_IWT()

        self.norm_ll = norm_layer(hidden_dim)
        self.ss2d_ll = nn.Sequential(*(SS2D(
            d_model=self.hidden_dim, d_state=ssm_d_state, ssm_ratio=ssm_ratio, ssm_rank_ratio=ssm_rank_ratio,
            dt_rank=ssm_dt_rank, act_layer=ssm_act_layer, d_conv=ssm_conv, conv_bias=ssm_conv_bias,
            dropout=ssm_drop_rate, initialize=ssm_init, forward_type=forward_type,
        ) for _ in range(n)))

        self.align_ll = nn.Sequential(
            norm_layer(hidden_dim),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=False)
        )

        self.high_freq_conv = nn.Sequential(
            nn.Conv2d(hidden_dim * 3, hidden_dim * 3, kernel_size=3, padding=1, groups=hidden_dim * 3, bias=False),
            nn.BatchNorm2d(hidden_dim * 3),
            nn.GELU(),
            nn.Conv2d(hidden_dim * 3, hidden_dim * 3, kernel_size=1, groups=3, bias=False)
        )

        self.freq_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True),
            nn.Sigmoid()
        )
        nn.init.constant_(self.freq_gate[0].bias, 0.0)
        self.gate_scale = nn.Parameter(torch.zeros(1, 1, 1, 1))

        self.drop_path = DropPath(drop_path) if 'DropPath' in globals() else nn.Identity()
        self.lsblock = LSBlock(hidden_dim, hidden_dim)

        self.mlp_branch = mlp_ratio > 0
        if self.mlp_branch:
            self.norm2 = norm_layer(hidden_dim)
            mlp_hidden_dim = int(hidden_dim * mlp_ratio)
            self.mlp = F_CVM(
                in_features=hidden_dim, hidden_features=mlp_hidden_dim, act_layer=mlp_act_layer,
                drop=mlp_drop_rate, channels_first=False
            )

    def forward(self, input):
        x = self.in_proj(input)
        skip = x
        high_out_pass = None

        x_dwt = self.dwt(x)
        ll, lh, hl, hh = x_dwt.chunk(4, dim=1)

        high_freq = torch.cat([lh, hl, hh], dim=1)
        high_out = self.high_freq_conv(high_freq)
        high_out_pass = high_out

        ll_out = self.ss2d_ll(self.norm_ll(ll))
        ll_out_aligned = self.align_ll(ll_out)

        max_pool = torch.max(high_out, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(high_out, dim=1, keepdim=True)
        pool_cat = torch.cat([max_pool, avg_pool], dim=1)
        gate_map = self.freq_gate(pool_cat)

        lh_out, hl_out, hh_out = high_out.chunk(3, dim=1)
        B, C, H, W = x.shape
        ssm_out = self.idwt(ll_out_aligned, lh_out, hl_out, hh_out, orig_h=H, orig_w=W)

        gate_map_up = F.interpolate(gate_map, size=ssm_out.shape[2:], mode='bilinear', align_corners=False)
        ssm_out = self.lsblock(ssm_out) * (1.0 + self.gate_scale * gate_map_up)

        x = skip + self.drop_path(ssm_out)

        if self.mlp_branch:
            x = x + self.drop_path(self.mlp(self.norm2(x), high_freq=high_out_pass))

        return x