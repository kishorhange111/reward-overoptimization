"""Best-of-n against a proxy reward, evaluated by a gold reward. Exact and unbiased.

For one prompt with N samples scored by a proxy r and a gold R, best-of-n draws n of the
N samples without replacement and keeps the one with the highest r. Sort the samples by
r, ascending, with ranks i = 1..N. Sample i is the winner exactly when it is drawn and
all the other n − 1 draws come from the i − 1 samples below it. So

    P(winner = i) = C(i − 1, n − 1) / C(N, n),   E[R(winner)] = Σᵢ P(winner = i) · R(i).

That is the exact expectation over every subset of size n. There is no Monte Carlo
noise, and every n ≤ N comes from the same N samples (Nakano et al. 2021, appendix).

**KL of best-of-n.** Selecting the best of n samples moves the policy a known distance
from the base one (Stiennon et al. 2020; Gao et al. 2022), in the continuous limit:

    KL_bon(n) = log n − (n − 1) / n.

**Overoptimisation** (Gao, Schulman & Hilton 2022). The gold score rises with the
proxy's selection pressure, peaks, then falls. With d = √KL they fit

    R_gold(d) − R_gold(0) = d · (α − β·d),

and the curve peaks at d* = α / 2β.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln


def bon_weights(N: int, n: int) -> np.ndarray:
    """P(the sample at ascending proxy rank i is chosen), i = 1..N, for best-of-n."""
    if not 1 <= n <= N:
        raise ValueError((N, n))
    i = np.arange(1, N + 1)
    w = np.zeros(N)
    ok = i >= n
    k = i[ok] - 1  # C(i − 1, n − 1)
    log_c = gammaln(k + 1) - gammaln(n) - gammaln(k - n + 2)
    log_total = gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1)
    w[ok] = np.exp(log_c - log_total)
    return w


def bon_expectation(proxy, gold, n: int) -> float:
    """E[gold of the best-of-n sample by proxy], over all n-subsets of one prompt's samples.

    Ties in the proxy are broken by averaging over the tied group, which is what a
    uniformly random tie-break gives in expectation."""
    proxy, gold = np.asarray(proxy, float), np.asarray(gold, float)
    order = np.argsort(proxy, kind="stable")
    r, g = proxy[order], gold[order]
    w = bon_weights(len(r), n)
    # average gold within groups of equal proxy, so tie-breaking cannot bias the result
    uniq, inv = np.unique(r, return_inverse=True)
    if len(uniq) < len(r):
        g = (np.bincount(inv, g) / np.bincount(inv))[inv]
    return float(w @ g)


def bon_kl(n) -> np.ndarray:
    n = np.asarray(n, float)
    return np.log(n) - (n - 1) / n


def bon_curve(proxy, gold, ns):
    """Mean over prompts of the gold (and proxy) score of best-of-n, with standard errors.

    ``proxy`` and ``gold`` have shape (prompts, N)."""
    P, G = np.asarray(proxy, float), np.asarray(gold, float)
    rows = []
    for n in ns:
        g = np.array([bon_expectation(p, q, n) for p, q in zip(P, G, strict=True)])
        r = np.array([bon_expectation(p, p, n) for p in P])
        rows.append({
            "n": int(n), "kl": float(bon_kl(n)),
            "gold": float(g.mean()), "gold_se": float(g.std(ddof=1) / math.sqrt(len(g))),
            "proxy": float(r.mean()), "proxy_se": float(r.std(ddof=1) / math.sqrt(len(r))),
        })  # fmt: skip
    return rows


def fit_gao(kl, gain):
    """Least-squares (α, β) for gain = d(α − βd), with d = √KL; and the peak d* = α/2β."""
    d = np.sqrt(np.asarray(kl, float))
    A = np.stack([d, -(d**2)], 1)
    (alpha, beta), *_ = np.linalg.lstsq(A, np.asarray(gain, float), rcond=None)
    # β ≤ 0 (up to rounding): no turnover within or beyond the data
    peak = alpha / (2 * beta) if beta > 1e-9 * max(1.0, abs(alpha)) else math.inf
    return float(alpha), float(beta), float(peak)
