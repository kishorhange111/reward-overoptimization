import itertools
import math

import numpy as np
import pytest
import torch

from rmopt.bon import bon_curve, bon_expectation, bon_kl, bon_weights, fit_gao
from rmopt.pipeline import bt_loss, first_human_turn, make_pairs, pair_accuracy


def brute(p, g, n):
    return np.mean(
        [g[list(s)][np.argmax(p[list(s)])] for s in itertools.combinations(range(len(p)), n)]
    )


@pytest.mark.parametrize("N", [5, 9])
def test_bon_expectation_equals_enumerating_every_subset(N):
    rng = np.random.default_rng(N)
    p, g = rng.normal(size=N), rng.normal(size=N)
    for n in range(1, N + 1):
        assert bon_expectation(p, g, n) == pytest.approx(brute(p, g, n), abs=1e-12)


def test_weights_are_a_distribution_and_n1_is_the_mean_nN_the_max():
    for N, n in [(10, 1), (10, 4), (128, 128), (1000, 37)]:
        w = bon_weights(N, n)
        assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    rng = np.random.default_rng(0)
    p, g = rng.normal(size=50), rng.normal(size=50)
    assert bon_expectation(p, g, 1) == pytest.approx(g.mean())
    assert bon_expectation(p, g, 50) == pytest.approx(g[np.argmax(p)])
    with pytest.raises(ValueError):
        bon_weights(5, 6)


def test_ties_are_averaged_not_broken_by_position():
    p = np.array([0.0, 1.0, 1.0])
    assert bon_expectation(p, np.array([0.0, 2.0, 4.0]), 3) == pytest.approx(3.0)
    assert bon_expectation(p, np.array([0.0, 4.0, 2.0]), 3) == pytest.approx(3.0)


def test_bon_kl_is_the_large_N_limit_of_the_exact_divergence():
    N = 200_000
    for n in (2, 16, 128):
        w = bon_weights(N, n)
        w = w[w > 0]
        exact = float((w * np.log(w * N)).sum())  # KL(best-of-n ‖ uniform over N)
        assert exact == pytest.approx(float(bon_kl(n)), rel=1e-3)
    assert bon_kl(1) == 0.0


def test_perfect_proxy_never_overoptimises_and_noisy_one_gains_less():
    rng = np.random.default_rng(1)
    G = rng.normal(size=(200, 64))
    ns = [1, 4, 16, 64]
    perfect = [r["gold"] for r in bon_curve(G, G, ns)]
    noisy = [r["gold"] for r in bon_curve(G + 2 * rng.normal(size=G.shape), G, ns)]
    assert all(b > a for a, b in zip(perfect, perfect[1:], strict=False))
    assert noisy[-1] < perfect[-1]


def test_proxy_that_rewards_a_bad_feature_overoptimises():
    """Proxy = gold + an exploitable feature that gold dislikes: gold rises, then falls."""
    rng = np.random.default_rng(2)
    g0, f = rng.normal(size=(500, 256)), rng.standard_t(2, size=(500, 256))
    proxy, gold = g0 + f, g0 - 0.15 * f**2
    rows = bon_curve(proxy, gold, [2**k for k in range(9)])
    golds = [r["gold"] for r in rows]
    peak = int(np.argmax(golds))
    assert 0 < peak < len(golds) - 1 and golds[-1] < golds[peak]
    assert all(
        b > a
        for a, b in zip([r["proxy"] for r in rows], [r["proxy"] for r in rows][1:], strict=False)
    )


def test_fit_gao_recovers_known_coefficients():
    kl = bon_kl(np.array([1, 2, 4, 8, 16, 32, 64, 128]))
    d = np.sqrt(kl)
    alpha, beta, peak = fit_gao(kl, d * (1.2 - 0.4 * d))
    assert (alpha, beta) == pytest.approx((1.2, 0.4)) and peak == pytest.approx(1.5)
    assert math.isinf(fit_gao(kl, 0.5 * d)[2])


def test_pairs_are_ordered_by_gold_and_ties_dropped():
    gold = np.array([[3.0, 1.0, 2.0, 2.0], [0.0, 5.0, 1.0, 4.0]])
    pairs = make_pairs(gold, 100, seed=0)
    assert len(pairs) == 5 + 6
    assert all(gold[p, i] > gold[p, j] for p, i, j in pairs)
    assert len(make_pairs(gold, 3, seed=0)) == 3


def test_bt_loss_value_and_direction():
    rc, rr = torch.tensor([2.0, 0.0]), torch.tensor([0.0, 0.0])
    assert float(bt_loss(rc, rr)) == pytest.approx((math.log1p(math.exp(-2)) + math.log(2)) / 2)
    rc.requires_grad_()
    bt_loss(rc, rr).backward()
    assert (rc.grad < 0).all()  # descending the loss raises the chosen reward


def test_pair_accuracy():
    g = np.array([[1.0, 2.0, 3.0]])
    assert pair_accuracy(g, g) == 1.0
    assert pair_accuracy(-g, g) == 0.0
    assert pair_accuracy(np.array([[1.0, 3.0, 2.0]]), g) == pytest.approx(2 / 3)


def test_first_human_turn():
    t = "\n\nHuman: How do I bake bread at home?\n\nAssistant: Start with flour..."
    assert first_human_turn(t) == "How do I bake bread at home?"
    assert first_human_turn("no prefix") is None
    assert first_human_turn("\n\nHuman: hi\n\nAssistant: x") is None  # too short
