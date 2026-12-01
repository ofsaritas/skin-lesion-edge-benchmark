"""DermGate-Lite: reparameterisable edge backbone + DGX gated dilated cross-scan mixer
+ metadata feature tokens + perceptually bounded (JND) input adapter.

Pre-registration Amendment 3. Building blocks are cited in the paper:
dilated re-parameterisation (UniRepLKNet), partial convolution (FasterNet),
tanh-sigmoid gating (WaveNet / gated CNN), cross-scan (VMamba), feature
tokenizer (FT-Transformer), zero-initialised residual scale (LayerScale/ReZero),
bounded JND residual x + a*JND(x)*tanh(.) (image watermarking).
"""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from meta import N_SEX, N_SITE

DILATIONS = (1, 2, 4, 8)
K = 3


def create_timm(name, pretrained, **kw):
    """timm model; drops drop_path_rate for architectures that do not support it (e.g. RepViT)."""
    try:
        return timm.create_model(name, pretrained=pretrained, **kw)
    except TypeError:
        kw.pop("drop_path_rate", None)
        return timm.create_model(name, pretrained=pretrained, **kw)


class DGX(nn.Module):
    """Gated dilated cross-scan mixer over B x N x d tokens (first n_img tokens form an H x W grid)."""

    def __init__(self, d, partial=0.25, causal=False, directions=4, use_ssm=False, dropout=0.1):
        super().__init__()
        self.cp = max(8, int(d * partial))
        self.causal, self.directions = causal, directions
        self.branches = nn.ModuleList(nn.Conv1d(self.cp, self.cp, K, dilation=r, groups=self.cp, bias=False) for r in DILATIONS)
        self.fused = None  # single large-kernel conv after reparameterisation
        self.pw = nn.Linear(d, 2 * d)
        self.alpha = nn.Parameter(torch.zeros(d))  # zero-initialised residual scale
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)
        self.ssm = None
        if use_ssm:
            from mamba_ssm.modules.mamba_simple import Mamba
            self.ssm_norm = nn.LayerNorm(d)
            self.ssm = Mamba(d_model=d)
            self.ssm_alpha = nn.Parameter(torch.zeros(d))
        self._orders = {}

    def orders(self, h, w, n, device):
        key = (h, w, n, device)
        if key not in self._orders:
            grid = torch.arange(h * w, device=device).view(h, w)
            meta = torch.arange(h * w, n, device=device)
            seqs = [grid.flatten(), grid.t().flatten(), grid.flatten().flip(0), grid.t().flatten().flip(0)][: self.directions]
            perm = torch.stack([torch.cat([s, meta]) for s in seqs])        # D x N
            inv = torch.argsort(perm, dim=1)
            self._orders[key] = (perm, inv)
        return self._orders[key]

    def _conv(self, x):  # x: (B*D) x cp x N
        span = (K - 1) * max(DILATIONS)
        if self.fused is not None:
            pad = (span, 0) if self.causal else (span // 2, span // 2)
            return F.conv1d(F.pad(x, pad), self.fused, groups=self.cp)
        out = 0
        for r, conv in zip(DILATIONS, self.branches):
            s = (K - 1) * r
            pad = (s, 0) if self.causal else (s // 2, s // 2)
            out = out + conv(F.pad(x, pad))
        return out

    @torch.no_grad()
    def reparameterize(self):
        """Fold the parallel dilated branches into one non-dilated kernel (exact)."""
        span = (K - 1) * max(DILATIONS)
        w = torch.zeros(self.cp, 1, span + 1, device=self.pw.weight.device)
        for r, conv in zip(DILATIONS, self.branches):
            s = (K - 1) * r
            off = span - s if self.causal else (span - s) // 2
            w[:, :, off: off + s + 1: r] += conv.weight
        self.fused = nn.Parameter(w, requires_grad=False)

    def forward(self, z, h, w, gate=None):
        b, n, d = z.shape
        perm, inv = self.orders(h, w, n, z.device)
        nd = perm.shape[0]
        seq = z[:, perm]                                       # B x D x N x d
        x = seq[..., : self.cp].reshape(b * nd, n, self.cp).transpose(1, 2)
        y = self._conv(x).transpose(1, 2).reshape(b, nd, n, self.cp)
        mixed = torch.cat([y, seq[..., self.cp:]], -1)          # partial conv: other channels pass through
        u1, u2 = self.pw(mixed).chunk(2, -1)
        out = torch.tanh(u1) * torch.sigmoid(u2)
        out = torch.gather(out, 2, inv.view(1, nd, n, 1).expand(b, nd, n, d)).mean(1)  # undo scans, average directions
        scale = self.alpha if gate is None else self.alpha * gate.unsqueeze(1)
        z = z + self.drop(scale * out)
        if self.ssm is not None:
            z = z + self.ssm_alpha * self.ssm(self.ssm_norm(z))
        return self.norm(z)


class FeatureTokenizer(nn.Module):
    """FT-Transformer style tokens for age (numeric), sex and site (categorical); index 0 / NaN = missing."""

    def __init__(self, d):
        super().__init__()
        self.age_w, self.age_b = nn.Parameter(torch.randn(d) * 0.02), nn.Parameter(torch.zeros(d))
        self.age_missing = nn.Parameter(torch.zeros(d))
        self.sex = nn.Embedding(N_SEX, d)
        self.site = nn.Embedding(N_SITE, d)
        self.pos = nn.Parameter(torch.zeros(3, d))
        nn.init.normal_(self.sex.weight, std=0.02)
        nn.init.normal_(self.site.weight, std=0.02)

    def forward(self, m):
        age = m["age"].unsqueeze(1) * self.age_w + self.age_b
        age = torch.where(m["age_missing"].unsqueeze(1), self.age_missing.expand_as(age), age)
        return torch.stack([age, self.sex(m["sex"]), self.site(m["site"])], 1) + self.pos


class DermGate(nn.Module):
    def __init__(self, backbone, d=128, l_img=2, l_fuse=1, causal=False, directions=4, use_ssm=False,
                 num_classes=7, pretrained=True, drop_path=0.05):
        super().__init__()
        self.backbone = create_timm(backbone, pretrained, num_classes=0, global_pool="", drop_path_rate=drop_path)
        self.norm_mean, self.norm_std = self.backbone.pretrained_cfg["mean"], self.backbone.pretrained_cfg["std"]
        c = self.backbone.num_features
        kw = dict(causal=causal, directions=directions, use_ssm=use_ssm)
        self.proj = nn.Sequential(nn.Linear(c, d), nn.LayerNorm(d))
        self.img_blocks = nn.ModuleList(DGX(d, **kw) for _ in range(l_img))
        self.img_head = nn.Linear(d, num_classes)
        self.tok = FeatureTokenizer(d)
        self.meta_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.meta_head = nn.Linear(d, num_classes)
        self.meta_gate = nn.Linear(d, d)
        self.fuse_blocks = nn.ModuleList(DGX(d, **kw) for _ in range(l_fuse))
        self.fuse_head = nn.Linear(d, num_classes)
        self.concat_head = nn.Linear(2 * d, num_classes)

    def image_tokens(self, x):
        f = self.backbone(x)
        h, w = f.shape[-2:]
        z = self.proj(f.flatten(2).transpose(1, 2))
        for blk in self.img_blocks:
            z = blk(z, h, w)
        return z, h, w

    def meta_tokens(self, meta):
        t = self.tok(meta)
        return t + self.meta_mlp(t)

    def forward(self, x, meta=None, mode="fusion"):
        if mode == "meta":
            return self.meta_head(self.meta_tokens(meta).mean(1))
        z, h, w = self.image_tokens(x)
        if mode == "image":
            return self.img_head(z.mean(1))
        m = self.meta_tokens(meta)
        if mode == "concat":
            return self.concat_head(torch.cat([z.mean(1), m.mean(1)], -1))
        gate = torch.sigmoid(self.meta_gate(m.mean(1)))
        seq = torch.cat([z, m], 1)
        for blk in self.fuse_blocks:
            seq = blk(seq, h, w, gate)
        return self.fuse_head(seq.mean(1))

    def trainable(self, stage):
        """Parameter groups that are optimised in each training stage (others frozen)."""
        groups = {
            "image": ["backbone", "proj", "img_blocks", "img_head"],
            "warmup": ["proj", "img_blocks", "img_head"],
            "meta": ["tok", "meta_mlp", "meta_head"],
            "fusion": ["meta_gate", "fuse_blocks", "fuse_head"],
            "concat": ["concat_head"],
            "joint": ["backbone", "proj", "img_blocks", "tok", "meta_mlp", "meta_gate", "fuse_blocks", "fuse_head"],
        }[stage]
        for n, p in self.named_parameters():
            p.requires_grad = n.split(".")[0] in groups
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def reparameterize(self):
        from timm.utils.model import reparameterize_model
        self.backbone = reparameterize_model(self.backbone)
        for m in self.modules():
            if isinstance(m, DGX):
                m.reparameterize()
        return self


# ---------------- perceptually bounded input adapter ----------------
def jnd_map(x):
    """Pixel-domain JND (luminance adaptation + texture masking, NAMM-style) for x in [0,1]; returns B x 1 x H x W in [0,1] units."""
    y = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]) * 255.0
    bg = F.avg_pool2d(F.pad(y, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
    la = torch.where(bg <= 127, 17.0 * (1 - torch.sqrt(bg / 127.0 + 1e-6)) + 3.0, 3.0 / 128.0 * (bg - 127.0) + 3.0)
    kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device).view(1, 1, 3, 3)
    yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
    grad = torch.sqrt(F.conv2d(yp, kx) ** 2 + F.conv2d(yp, kx.transpose(-1, -2)) ** 2 + 1e-6)
    tm = 0.117 * grad
    return (la + tm - 0.3 * torch.minimum(la, tm)) / 255.0


class JNDAdapter(nn.Module):
    """x' = x + alpha * JND(x) * tanh(h(x)); last layer zero-initialised so the adapter starts as identity."""

    def __init__(self, alpha=1.0, width=16):
        super().__init__()
        self.alpha = alpha
        self.h = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                               nn.Conv2d(width, 3, 3, padding=1))
        nn.init.zeros_(self.h[-1].weight)
        nn.init.zeros_(self.h[-1].bias)

    def forward(self, x):
        return (x + self.alpha * jnd_map(x) * torch.tanh(self.h(x))).clamp(0, 1)
