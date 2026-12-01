"""Vision Mamba (Vim, Zhu et al. 2024) re-implemented on stock mamba_ssm 2.x kernels.

The official code ships a patched mamba_ssm ("bimamba v2"). Its bidirectional
mixer is out_proj((fwd(x) + flip(bwd(flip(x)))) / 2); because out_proj is linear
this equals the sum of two stock `mamba_inner_fn` calls that each use out_proj/2
without bias, plus the bias once. The architecture follows
`vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from mamba_ssm.ops.selective_scan_interface import mamba_inner_fn, selective_scan_ref
from timm.layers import DropPath, trunc_normal_

from common import ROOT

CONFIGS = {"tiny": dict(embed_dim=192, depth=24, ckpt=("hustvl/Vim-tiny-midclstok", "vim_t_midclstok_76p1acc.pth"))}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class BiMamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        d_inner = expand * d_model
        dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        for sfx in ("", "_b"):
            setattr(self, f"conv1d{sfx}", nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1))
            setattr(self, f"x_proj{sfx}", nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False))
            setattr(self, f"dt_proj{sfx}", nn.Linear(dt_rank, d_inner, bias=True))
            setattr(self, f"A{sfx}_log", nn.Parameter(torch.log(A.clone())))
            setattr(self, f"D{sfx}", nn.Parameter(torch.ones(d_inner)))

    def _direction_ref(self, xz, sfx, w_out):
        """Pure-PyTorch path (CPU benchmarking / export attempts)."""
        conv, xp, dtp = getattr(self, f"conv1d{sfx}"), getattr(self, f"x_proj{sfx}"), getattr(self, f"dt_proj{sfx}")
        A = -torch.exp(getattr(self, f"A{sfx}_log").float())
        L, n, r = xz.shape[-1], A.shape[-1], dtp.weight.shape[1]
        x, z = xz.chunk(2, dim=1)
        x = F.silu(conv(x)[..., :L])
        dbl = xp(rearrange(x, "b d l -> b l d"))
        dt = dtp.weight @ rearrange(dbl[..., :r], "b l r -> b r l")
        Bm, Cm = rearrange(dbl[..., r:r + n], "b l n -> b n l"), rearrange(dbl[..., -n:], "b l n -> b n l")
        y = selective_scan_ref(x, dt, A, Bm, Cm, getattr(self, f"D{sfx}").float(), z=z,
                               delta_bias=dtp.bias.float(), delta_softplus=True)
        return F.linear(rearrange(y, "b d l -> b l d"), w_out)

    def _direction(self, xz, sfx, w_out):
        if not xz.is_cuda:
            return self._direction_ref(xz, sfx, w_out)
        return mamba_inner_fn(
            xz, getattr(self, f"conv1d{sfx}").weight, getattr(self, f"conv1d{sfx}").bias,
            getattr(self, f"x_proj{sfx}").weight, getattr(self, f"dt_proj{sfx}").weight,
            w_out, None, -torch.exp(getattr(self, f"A{sfx}_log").float()), None, None,
            getattr(self, f"D{sfx}").float(), delta_bias=getattr(self, f"dt_proj{sfx}").bias.float(),
            delta_softplus=True)

    def forward(self, h):  # h: (B, L, D)
        xz = rearrange(self.in_proj(h), "b l d -> b d l")
        w = self.out_proj.weight / 2
        return self._direction(xz, "", w) + self._direction(xz.flip(-1), "_b", w).flip(1)


class Block(nn.Module):
    def __init__(self, d, drop_path):
        super().__init__()
        self.mixer = BiMamba(d)
        self.norm = RMSNorm(d)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, h, residual):
        residual = h.float() if residual is None else residual + self.drop_path(h).float()
        return self.mixer(self.norm(residual.to(self.norm.weight.dtype))), residual


class Vim(nn.Module):
    def __init__(self, embed_dim, depth, num_classes=1000, drop_path=0.0, img_size=224, patch=16):
        super().__init__()
        n = (img_size // patch) ** 2
        self.token_position = n // 2
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, embed_dim, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.layers = nn.ModuleList(Block(embed_dim, r) for r in dpr)
        self.drop_path = DropPath(dpr[-1]) if dpr[-1] > 0 else nn.Identity()
        self.norm_f = RMSNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)

    def forward_tokens(self, x):
        x = rearrange(self.patch_embed.proj(x), "b d h w -> b (h w) d")
        p = self.token_position
        x = torch.cat([x[:, :p], self.cls_token.expand(x.shape[0], -1, -1), x[:, p:]], 1) + self.pos_embed
        h, res = x, None
        for layer in self.layers:
            h, res = layer(h, res)
        return self.norm_f((res + self.drop_path(h).float()).to(self.norm_f.weight.dtype))

    def forward(self, x):
        return self.head(self.forward_tokens(x)[:, self.token_position])


def build_vim(variant, num_classes, drop_path, pretrained):
    cfg = CONFIGS[variant]
    m = Vim(cfg["embed_dim"], cfg["depth"], 1000, drop_path)
    if pretrained:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(*cfg["ckpt"], local_dir=ROOT / "weights" / "vim")
        sd = torch.load(path, map_location="cpu", weights_only=False)
        m.load_state_dict(sd.get("model", sd))
    m.head = nn.Linear(cfg["embed_dim"], num_classes)
    return m
