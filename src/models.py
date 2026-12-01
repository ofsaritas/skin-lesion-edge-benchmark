"""Model registry: family x size tier, all ImageNet-1K pretrained unless marked."""
import sys
from dataclasses import dataclass, field

import timm
import torch
import torch.nn as nn

from common import ROOT

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Spec:
    family: str            # CNN | Transformer | SSM | SSM-free control
    tier: str              # S | M | L | XL
    label: str             # name used in the paper
    timm_name: str = None
    timm_kwargs: dict = field(default_factory=dict)
    vmamba: tuple = None   # (builder, checkpoint file)
    vim: str = None        # Vim variant
    drop_path: float = 0.1
    pretrain: str = "IN-1K"


REGISTRY = {
    # --- S tier (~5M) ---
    "mobilenetv3_l": Spec("CNN", "S", "MobileNetV3-L", "mobilenetv3_large_100.ra_in1k", drop_path=0.05),
    "efficientnet_b0": Spec("CNN", "S", "EfficientNet-B0", "efficientnet_b0.ra_in1k", drop_path=0.05),
    "mobilevit_s": Spec("Transformer", "S", "MobileViT-S", "mobilevit_s.cvnets_in1k", drop_path=0.05),
    "vim_ti": Spec("SSM", "S", "Vim-Ti", vim="tiny", drop_path=0.05),
    # --- M tier (~25-30M) ---
    "convnext_t": Spec("CNN", "M", "ConvNeXt-T", "convnext_tiny.fb_in1k"),
    "swinv2_t": Spec("Transformer", "M", "SwinV2-T", "swinv2_tiny_window8_256.ms_in1k", dict(img_size=224, window_size=7)),
    "vmamba_t": Spec("SSM", "M", "VMamba-T", vmamba=("vmamba_tiny_s1l8", "vssm1_tiny_0230s_ckpt_epoch_264.pth")),
    "mambaout_t": Spec("SSM-free control", "M", "MambaOut-T", "mambaout_tiny.in1k"),
    # --- L tier (~88M) ---
    "convnext_b": Spec("CNN", "L", "ConvNeXt-B", "convnext_base.fb_in1k", drop_path=0.2),
    "swinv2_b": Spec("Transformer", "L", "SwinV2-B", "swinv2_base_window8_256.ms_in1k", dict(img_size=224, window_size=7), drop_path=0.2),
    "vmamba_b": Spec("SSM", "L", "VMamba-B", vmamba=("vmamba_base_s2l15", "vssm_base_0229_ckpt_epoch_237.pth"), drop_path=0.2),
    # --- modern edge baselines (Amendment 3) ---
    "repvit_m0_9": Spec("CNN (reparam)", "S", "RepViT-M0.9", "repvit_m0_9.dist_300e_in1k", drop_path=0.05),
    "mobileone_s1": Spec("CNN (reparam)", "S", "MobileOne-S1", "mobileone_s1.apple_in1k", drop_path=0.05),
    "mobilenetv4_s": Spec("CNN", "S", "MobileNetV4-Conv-S", "mobilenetv4_conv_small.e2400_r224_in1k", drop_path=0.05),
    "starnet_s2": Spec("CNN", "S", "StarNet-S2", "starnet_s2.in1k", drop_path=0.05),
    "fasternet_t0": Spec("CNN", "S", "FasterNet-T0", "fasternet_t0.in1k", drop_path=0.05),
    # --- proposed model; logits come from runs/dermgate, built by dermgate.py (not by build()) ---
    "dermgate_v5": Spec("DermGate (ours)", "S", "DermGate-Lite (first run)"),
    "dermgate2_v5": Spec("DermGate (ours)", "S", "DermGate-Lite"),
    # --- upper bound (larger pretraining) ---
    "swinv2_l": Spec("Transformer", "XL", "SwinV2-L", "swinv2_large_window12to16_192to256.ms_in22k_ft_in1k",
                     dict(img_size=224, window_size=14), drop_path=0.3, pretrain="IN-22K"),
}


def _set_drop_path(model, rate):
    """Rescale the stochastic-depth schedule so its maximum equals `rate`."""
    dps = [m for m in model.modules() if type(m).__name__ == "DropPath"]
    top = max((m.drop_prob for m in dps), default=0.0)
    for m in dps:
        m.drop_prob = m.drop_prob / top * rate if top > 0 else 0.0


def _vmamba(builder, ckpt, num_classes, drop_path, pretrained):
    path = str(ROOT / "third_party" / "VMamba" / "classification" / "models")
    if path not in sys.path:
        sys.path.insert(0, path)
    import vmamba
    m = getattr(vmamba, builder)()
    if pretrained:
        sd = torch.load(ROOT / "weights" / "vmamba" / ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(sd.get("model", sd))
    m.classifier.head = nn.Linear(m.classifier.head.in_features, num_classes)
    _set_drop_path(m, drop_path)
    return m


def enable_vmamba_cpu():
    """VMamba's scan helpers assume CUDA; route CPU tensors to its pure-PyTorch fallbacks."""
    import vmamba
    import csm_triton
    if getattr(vmamba, "_cpu_patched", False):
        return
    scan, merge, ss = vmamba.cross_scan_fn, vmamba.cross_merge_fn, vmamba.selective_scan_fn

    def cpu_scan(x, *a, **k):
        return scan(x, *a, **k) if x.is_cuda else csm_triton.CrossScanF.apply(
            x, k.get("in_channel_first", True), k.get("out_channel_first", True), k.get("one_by_one", False), k.get("scans", 0))

    def cpu_merge(y, *a, **k):
        return merge(y, *a, **k) if y.is_cuda else csm_triton.CrossMergeF.apply(
            y, k.get("in_channel_first", True), k.get("out_channel_first", True), k.get("one_by_one", False), k.get("scans", 0))

    def cpu_ss(u, *a, **k):
        if not u.is_cuda:
            k["backend"] = "torch"
        return ss(u, *a, **k)

    vmamba.cross_scan_fn, vmamba.cross_merge_fn, vmamba.selective_scan_fn = cpu_scan, cpu_merge, cpu_ss
    vmamba._cpu_patched = True


def build(key, num_classes=7, pretrained=True):
    s = REGISTRY[key]
    if s.vmamba:
        m = _vmamba(*s.vmamba, num_classes, s.drop_path, pretrained)
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif s.vim:
        from vim import build_vim
        m = build_vim(s.vim, num_classes, s.drop_path, pretrained)
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        from dermgate import create_timm
        m = create_timm(s.timm_name, pretrained, num_classes=num_classes, drop_path_rate=s.drop_path, **s.timm_kwargs)
        mean, std = m.pretrained_cfg["mean"], m.pretrained_cfg["std"]
    m.norm_mean, m.norm_std = tuple(mean), tuple(std)
    return m
