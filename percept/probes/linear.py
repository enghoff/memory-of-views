"""Training probes on frozen features.

A probe is a linear map (or, as the secondary check, a two-layer network with
one hidden layer) from a standardised feature vector to a target, trained with
Adam and a weight-decay value chosen on the validation rows. Three losses:
"logistic" for 0/1 targets (with an optional mask of the entries that count),
"regress" for real targets, and "masked" for real targets where only some
entries count. Linear probes are solved exactly -- ridge regression in closed
form, logistic regression to convergence with L-BFGS -- so that a probe's
score reflects the representation, not how long its optimiser ran.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

import os


def _xpu_works() -> bool:
    """Whether Intel's XPU is present and gets a copy and a product exactly
    right. On this project's desktop (Arc 130V, torch 2.14) it crashed in fused
    kernels and then returned wrong results without any error until its driver
    was updated to 32.0.101.9150 on 2026-10-20; a rollback would bring that
    back silently, so it is checked every time."""
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False
    a = torch.randn(256, 256, generator=torch.Generator().manual_seed(0))
    try:
        b = a.to("xpu")
        return bool(torch.equal(b.cpu(), a) and torch.allclose((b @ b).cpu(), a @ a, rtol=1e-3, atol=1e-3))
    except RuntimeError:
        return False


def _choose_device() -> str:
    """PERCEPT_DEVICE if set; otherwise CUDA, then a working XPU, then the CPU."""
    asked = os.environ.get("PERCEPT_DEVICE")
    if asked == "xpu" and not _xpu_works():
        raise RuntimeError("the XPU is missing or returns wrong results; refusing to use it")
    if asked:
        return asked
    if torch.cuda.is_available():
        return "cuda"
    return "xpu" if _xpu_works() else "cpu"


DEVICE = _choose_device()
# Optimisers' multi-tensor paths: the default everywhere since the XPU driver
# fix (they crashed it before). Kept as a name so callers need not change.
FOREACH = None


@dataclass
class Fitted:
    model: nn.Module
    mean: torch.Tensor
    std: torch.Tensor
    loss: str
    weight_decay: float
    val_loss: float

    @torch.no_grad()
    def predict(self, x: np.ndarray, batch: int = 4096) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(x), batch):
            # On the device the probe was fitted on, which a probe loaded in
            # another process need not share with DEVICE there.
            xb = torch.as_tensor(x[i:i + batch], dtype=torch.float32, device=self.mean.device)
            y = self.model((xb - self.mean) / self.std)
            if self.loss == "logistic":
                y = torch.sigmoid(y)
            out.append(y.float().cpu().numpy())
        return np.concatenate(out)


def _loss(kind, pred, y, mask):
    if kind == "logistic":
        if mask is None:
            return nn.functional.binary_cross_entropy_with_logits(pred, y)
        m = mask.float()
        l = nn.functional.binary_cross_entropy_with_logits(pred, y, reduction="none")
        return (l * m).sum() / m.sum().clamp_min(1.0)
    if kind == "regress":
        return nn.functional.mse_loss(pred, y)
    m = mask.float()
    return ((pred - y) ** 2 * m).sum() / m.sum().clamp_min(1.0)


def _batches(n, size, rng):
    order = rng.permutation(n)
    for i in range(0, n, size):
        yield order[i:i + size]


class _Affine(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False)

    def forward(self, x):
        return x @ self.weight + self.bias


RIDGE = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # penalties, as fractions of the mean feature variance


def _ridge(xt, yt, xv, yv, mt, mv, scales=RIDGE):
    """Closed-form ridge regression, the penalty chosen on validation.

    Unmasked: one eigendecomposition of the features' Gram matrix serves every
    penalty. Masked: outputs sharing a mask are solved together on the rows
    that count, in the dual form when there are fewer rows than features.
    The penalty is scaled by the mean feature variance, so one grid suits any
    feature set. The large products run in single precision on the device; the
    eigendecompositions run in double precision on the CPU.
    Returns (model, validation loss, penalty)."""
    x = xt
    n, d = x.shape
    unit = float((x ** 2).sum()) / (n * d)
    cpu64 = lambda t: t.double().cpu()
    W = torch.zeros(d, yt.shape[1], device=x.device)
    b = torch.zeros(yt.shape[1], device=x.device)
    if mt is None:
        groups = [(torch.ones(n, dtype=torch.bool, device=x.device), list(range(yt.shape[1])))]
    else:
        keys = {}
        for j in range(yt.shape[1]):
            keys.setdefault(mt[:, j].cpu().numpy().tobytes(), []).append(j)
        groups = [(mt[:, cols[0]].bool(), cols) for cols in keys.values()]
    candidates = {s: (W.clone(), b.clone()) for s in scales}
    for rows, cols in groups:
        if rows.sum() < 2:
            continue
        xr = x[rows]
        yr = yt[rows][:, cols]
        mu = yr.mean(0)
        yc = yr - mu
        if len(xr) < d:                                    # dual
            evals, U = torch.linalg.eigh(cpu64(xr @ xr.T))
            proj = U.T @ cpu64(yc)
            for s in scales:
                alpha = U @ (proj / (evals + s * unit * n)[:, None])
                candidates[s][0][:, cols] = xr.T @ alpha.float().to(x.device)
                candidates[s][1][cols] = mu
        else:                                              # primal
            evals, V = torch.linalg.eigh(cpu64(xr.T @ xr))
            proj = V.T @ cpu64(xr.T @ yc)
            for s in scales:
                candidates[s][0][:, cols] = (V @ (proj / (evals + s * unit * n)[:, None])).float().to(x.device)
                candidates[s][1][cols] = mu
    best = None
    for s, (w, bb) in candidates.items():
        model = _Affine(w, bb)
        with torch.no_grad():
            vl = float(_loss("masked" if mv is not None else "regress", model(xv), yv, mv))
        if best is None or vl < best[1]:
            best = (model, vl, s)
    return best


def _fit_linear(xt, yt, xv, yv, loss, mt, mv, penalties, max_iter, seed):
    """A linear probe is convex: solve it to convergence, full batch, with
    L-BFGS and an L2 penalty on the weights, for each penalty in turn."""
    best = None
    torch.manual_seed(seed)
    model = nn.Linear(xt.shape[1], yt.shape[1]).to(DEVICE)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    for lam in sorted(penalties, reverse=True):     # strongest first; each warm-starts the next
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=max_iter, history_size=20,
                                tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = _loss(loss, model(xt), yt, mt) + 0.5 * lam * (model.weight ** 2).sum()
            l.backward()
            return l

        opt.step(closure)
        with torch.no_grad():
            vl = float(_loss(loss, model(xv), yv, mv))
        if best is None or vl < best[1]:
            snapshot = nn.Linear(xt.shape[1], yt.shape[1]).to(DEVICE)
            snapshot.load_state_dict(model.state_dict())
            best = (snapshot, vl, lam)
    return best


def fit(x_train, y_train, x_val, y_val, loss: str, mask_train=None, mask_val=None,
        hidden: int = 0, decays=(1e-4, 1e-3, 1e-2), epochs: int = 60,
        batch: int = 512, lr: float = 1e-3, patience: int = 6, seed: int = 0,
        penalties=(1e-4, 1e-3, 1e-2), max_iter: int = 150) -> Fitted:
    """Fit a probe; keep the regularisation best on validation. Linear probes
    (`hidden` 0) are solved to convergence with L-BFGS over `penalties`;
    two-layer probes are trained with Adam over `decays`, stopping early on
    validation."""
    x_train = np.asarray(x_train, np.float32)
    mean = torch.as_tensor(x_train.mean(0), device=DEVICE)
    # A feature (nearly) constant in training would be divided by ~0 and explode
    # wherever it does vary at test time: floor each scale at a tenth of the
    # median feature's.
    sd = x_train.std(0)
    floor = 0.1 * np.median(sd[sd > 0]) if (sd > 0).any() else 1.0
    std = torch.as_tensor(np.maximum(sd, floor), device=DEVICE)
    xt = (torch.as_tensor(x_train, device=DEVICE) - mean) / std
    xv = (torch.as_tensor(np.asarray(x_val, np.float32), device=DEVICE) - mean) / std
    yt = torch.as_tensor(np.asarray(y_train, np.float32), device=DEVICE)
    yv = torch.as_tensor(np.asarray(y_val, np.float32), device=DEVICE)
    mt = None if mask_train is None else torch.as_tensor(mask_train, device=DEVICE)
    mv = None if mask_val is None else torch.as_tensor(mask_val, device=DEVICE)
    d_in, d_out = xt.shape[1], yt.shape[1]
    if hidden == 0 and loss in ("regress", "masked"):
        model, vl, lam = _ridge(xt, yt, xv, yv, mt, mv)
        return Fitted(model.to(DEVICE), mean, std, loss, lam, vl)
    if hidden == 0:
        model, vl, lam = _fit_linear(xt, yt, xv, yv, loss, mt, mv, penalties, max_iter, seed)
        return Fitted(model, mean, std, loss, lam, vl)
    best = None
    for wd in decays:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = (nn.Linear(d_in, d_out) if hidden == 0 else
                 nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, foreach=FOREACH)
        best_here, state, stale = np.inf, None, 0
        for _ in range(epochs):
            model.train()
            for idx in _batches(len(xt), batch, rng):
                idx = torch.as_tensor(idx, device=DEVICE)
                l = _loss(loss, model(xt[idx]), yt[idx], None if mt is None else mt[idx])
                opt.zero_grad()
                l.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = float(_loss(loss, model(xv), yv, mv))
            if vl < best_here - 1e-6:
                best_here, stale = vl, 0
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        model.load_state_dict(state)
        if best is None or best_here < best.val_loss:
            best = Fitted(model, mean, std, loss, wd, best_here)
    return best
