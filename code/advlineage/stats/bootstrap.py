"""Statistics on item-level 0/1 records (protocol section 6).

All functions take numpy arrays aligned on the same items. Bootstrap: non-parametric, items resampled with
replacement, B = 10000, fixed seed.
"""
from __future__ import annotations

import numpy as np

B = 10000
SEED = 20261110


def _rng(seed=None):
    return np.random.default_rng(SEED if seed is None else seed)


def mean_ci(x, b: int = B, seed=None, alpha: float = 0.05) -> dict:
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return dict(n=0, mean=float("nan"), lo=float("nan"), hi=float("nan"))
    idx = _rng(seed).integers(0, n, size=(b, n))
    boot = x[idx].mean(axis=1)
    return dict(n=int(n), mean=float(x.mean()), lo=float(np.quantile(boot, alpha / 2)), hi=float(np.quantile(boot, 1 - alpha / 2)))


def inheritance_rate(src, tgt, valid=None, min_den: int = 50, b: int = B, seed=None, alpha: float = 0.05) -> dict:
    """IR = P(target success | source success) on items valid for both; bootstrap over the source-success items."""
    src, tgt = np.asarray(src, dtype=bool), np.asarray(tgt, dtype=bool)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        src, tgt = src[v], tgt[v]
    den = int(src.sum())
    out = dict(n_valid=int(src.size), n_source_success=den, reported=den >= min_den)
    if den == 0:
        out.update(ir=float("nan"), lo=float("nan"), hi=float("nan"))
        return out
    ci = mean_ci(tgt[src].astype(float), b, seed, alpha)
    out.update(ir=ci["mean"], lo=ci["lo"], hi=ci["hi"])
    return out


def paired_diff(a, b_, b: int = B, seed=None, alpha: float = 0.05) -> dict:
    """Paired bootstrap of mean(a) - mean(b_) on the same items; one-sided p-value for diff <= 0."""
    a, b_ = np.asarray(a, dtype=float), np.asarray(b_, dtype=float)
    assert a.shape == b_.shape
    n = a.size
    d = a - b_
    idx = _rng(seed).integers(0, n, size=(b, n))
    boot = d[idx].mean(axis=1)
    return dict(n=int(n), diff=float(d.mean()), lo=float(np.quantile(boot, alpha / 2)), hi=float(np.quantile(boot, 1 - alpha / 2)),
                p_le0=float((1 + (boot <= 0).sum()) / (b + 1)), discordant=float((d != 0).mean()))


def paired_ir_diff(src_a, tgt_a, src_b, tgt_b, b: int = B, seed=None, alpha: float = 0.05) -> dict:
    """Difference of two inheritance rates measured on the same items (resampling items, recomputing both ratios)."""
    sa, ta, sb, tb = (np.asarray(v, dtype=float) for v in (src_a, tgt_a, src_b, tgt_b))
    n = sa.size
    idx = _rng(seed).integers(0, n, size=(b, n))

    def ratio(s, t):
        den = s[idx].sum(axis=1)
        return np.where(den > 0, (s[idx] * t[idx]).sum(axis=1) / np.maximum(den, 1), np.nan)

    boot = ratio(sa, ta) - ratio(sb, tb)
    boot = boot[~np.isnan(boot)]
    point = (sa * ta).sum() / max(sa.sum(), 1) - (sb * tb).sum() / max(sb.sum(), 1)
    return dict(n=int(n), diff=float(point), lo=float(np.quantile(boot, alpha / 2)), hi=float(np.quantile(boot, 1 - alpha / 2)),
                p_le0=float((1 + (boot <= 0).sum()) / (boot.size + 1)))


def holm(pvals) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def _rank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size)
    r[order] = np.arange(1, x.size + 1)
    for v in np.unique(x):                      # average ranks for ties
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y) -> float:
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_report(x, y, n_perm: int = 10000, seed=None) -> dict:
    """Spearman rho with leave-one-out range and a two-sided permutation p-value (model-pair level analyses)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = x.size
    rho = spearman(x, y)
    loo = [spearman(np.delete(x, i), np.delete(y, i)) for i in range(n)] if n > 3 else []
    rng = _rng(seed)
    perm = np.array([spearman(x, rng.permutation(y)) for _ in range(n_perm)]) if n > 2 else np.array([np.nan])
    p = float((1 + (np.abs(perm) >= abs(rho)).sum()) / (n_perm + 1)) if n > 2 else float("nan")
    return dict(n=int(n), rho=rho, loo_min=float(np.nanmin(loo)) if loo else float("nan"),
                loo_max=float(np.nanmax(loo)) if loo else float("nan"), perm_p=p)


def power_paired(discordant: float, diff: float, n: int, alpha: float = 0.05, sims: int = 4000, seed=None) -> float:
    """Simulated power of the paired bootstrap lower bound > 0 for a difference `diff` given the discordance rate."""
    rng = _rng(seed)
    p_plus = (discordant + diff) / 2
    p_minus = (discordant - diff) / 2
    if p_minus < 0 or p_plus > 1:
        return float("nan")
    hits = 0
    for _ in range(sims):
        u = rng.random(n)
        d = np.where(u < p_plus, 1.0, np.where(u < p_plus + p_minus, -1.0, 0.0))
        se = d.std(ddof=1) / np.sqrt(n)
        hits += d.mean() - 1.96 * se > 0            # normal approximation of the bootstrap interval
    return hits / sims
