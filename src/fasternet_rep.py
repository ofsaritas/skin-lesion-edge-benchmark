"""FasterNet-T0 whose partial 3x3 has train-time branches that fold into one kernel.

The 3x3 on the mixed channels is the ImageNet weight. Two extra branches sit beside
it and start at zero, so step 0 matches the pretrained network:

  y = conv3x3(x) + conv1x1(x) + gamma * x

At inference `reparameterize` adds the 1x1 and the identity into the center of the
3x3. The phone graph is a stock FasterNet. No causal pad: a one-sided kernel
survives folding as zeros and drops context without saving a memory pass.
"""
import torch
import torch.nn as nn

from models import build


class RepPartialConv3(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.dim_conv3 = src.dim_conv3
        self.dim_untouched = src.dim_untouched
        self.partial_conv3 = src.partial_conv3
        c = self.dim_conv3
        self.branch_1x1 = nn.Conv2d(c, c, 1, bias=False)
        nn.init.zeros_(self.branch_1x1.weight)
        self.branch_id = nn.Parameter(torch.zeros(1))
        self.fused = False

    def forward(self, x):
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        y = self.partial_conv3(x1)
        if not self.fused:
            y = y + self.branch_1x1(x1) + self.branch_id * x1
        return torch.cat((y, x2), 1)

    @torch.no_grad()
    def reparameterize(self):
        if self.fused:
            return
        w = self.partial_conv3.weight
        w[:, :, 1, 1] += self.branch_1x1.weight[:, :, 0, 0]
        eye = torch.eye(self.dim_conv3, device=w.device, dtype=w.dtype)
        w[:, :, 1, 1] += self.branch_id.to(w.dtype) * eye
        self.fused = True


def _swap(root, name, new):
    parent = root
    parts = name.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def install_branches(model):
    from timm.models.fasternet import Partial_conv3
    for name, mod in list(model.named_modules()):
        if isinstance(mod, Partial_conv3):
            _swap(model, name, RepPartialConv3(mod))
    return model


def build_student(pretrained=True):
    model = build("fasternet_t0", num_classes=6, pretrained=pretrained)
    return install_branches(model)


@torch.no_grad()
def fold_into_stock(student):
    """Fold branches and return a stock FasterNet-T0 with a 6-way head."""
    student.eval()
    for m in student.modules():
        if isinstance(m, RepPartialConv3):
            m.reparameterize()
    stock = build("fasternet_t0", num_classes=6, pretrained=False)
    src = student.state_dict()
    mapped = {k: src[k] for k in stock.state_dict()}
    stock.load_state_dict(mapped)
    return stock.eval()


def _check():
    torch.manual_seed(0)
    student = build_student(pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    y_train = student(x)
    stock = fold_into_stock(student)
    y_fold = stock(x)
    err = (y_train - y_fold).abs().max().item()
    if err > 1e-4:
        raise SystemExit(f"fold mismatch {err}")
    print(f"fold_ok max_abs {err:.3e}")


if __name__ == "__main__":
    _check()
