"""Clinical metrics, temperature scaling and DeLong test, shared by all analyses."""
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from common import CLASSES, MALIGNANT

MEL = CLASSES.index("MEL")


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    """Single scalar T minimising validation NLL."""
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp())


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def threshold_at_spec(score, positive, spec):
    """Lowest threshold whose specificity on (score, positive) is >= spec."""
    neg = np.sort(score[~positive])
    return neg[min(int(np.ceil(spec * len(neg))), len(neg) - 1)] if len(neg) else 0.5


def malignant_score(p):
    return p[:, MALIGNANT].sum(1)


def is_malignant(y):
    return np.isin(y, MALIGNANT)


def clinical(p, y, mel_thr=None):
    """All per-set metrics. `mel_thr` maps spec level -> P(MEL) threshold fixed on validation."""
    present = np.unique(y)
    pred = p.argmax(1)
    out = {
        "bacc": balanced_accuracy_score(y, pred),
        "acc": (pred == y).mean(),
        "macro_f1": f1_score(y, pred, labels=present, average="macro", zero_division=0),
        "ece": ece(p, y),
        "brier": ((p - np.eye(len(CLASSES))[y]) ** 2).sum(1).mean(),
    }
    aucs = [roc_auc_score(y == c, p[:, c]) for c in present if 0 < (y == c).sum() < len(y)]
    out["macro_auc"] = float(np.mean(aucs)) if aucs else np.nan
    mal = is_malignant(y)
    out["malignant_auc"] = roc_auc_score(mal, malignant_score(p)) if 0 < mal.sum() < len(y) else np.nan
    for c in present:
        out[f"recall_{CLASSES[c]}"] = (pred[y == c] == c).mean()
    if (y == MEL).any():
        out["mel_auc"] = roc_auc_score(y == MEL, p[:, MEL])
        for spec, thr in (mel_thr or {}).items():
            hit = p[:, MEL] >= thr
            out[f"mel_sens@{spec}"] = hit[y == MEL].mean()
            out[f"mel_spec@{spec}"] = (~hit[y != MEL]).mean()
    return out


# ---------------- DeLong (Sun & Xu 2014 fast implementation) ----------------
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(y, s1, s2):
    """Two-sided p-value and AUCs for two correlated ROC curves."""
    pos, neg = y.astype(bool), ~y.astype(bool)
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.concatenate([s[pos], s[neg]]))
        auc = tz[:m].sum() / m / n - (m + 1) / 2 / n
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.array(v01)), np.cov(np.array(v10))
    var = (sx / m + sy / n)
    d = aucs[0] - aucs[1]
    se = np.sqrt(var[0, 0] + var[1, 1] - 2 * var[0, 1])
    p = 2 * stats.norm.sf(abs(d) / se) if se > 0 else 1.0
    return p, aucs[0], aucs[1]
