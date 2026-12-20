import numpy as np
import pytest
from scipy.stats import binom, bootstrap
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from formatgap import stats


def pair(seed, n=120):
    rng = np.random.default_rng(seed)
    a = rng.random(n) < 0.4
    return a, np.where(rng.random(n) < 0.6, a, rng.random(n) < 0.6)


@pytest.mark.parametrize("seed", range(20))
def test_mcnemar_matches_statsmodels(seed):
    a, b = pair(seed)
    table = [[(a & b).sum(), (a & ~b).sum()], [(~a & b).sum(), (~a & ~b).sum()]]
    exact = mcnemar(table, exact=True).pvalue
    assert stats.mcnemar_exact(a, b) == pytest.approx(exact)
    only_a, only_b = stats.discordant(a, b)  # statsmodels has no mid-p: check it against its definition
    if only_a != only_b:
        assert stats.mcnemar_midp(a, b) == pytest.approx(
            exact - binom.pmf(min(only_a, only_b), only_a + only_b, 0.5))


def test_mcnemar_edge_cases():
    a = np.array([True, False, True])
    assert stats.mcnemar_exact(a, a) == stats.mcnemar_midp(a, a) == 1.0
    assert stats.mcnemar_exact([1, 0], [0, 1]) == 1.0
    assert stats.mcnemar_midp([1, 0], [0, 1]) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(5))
def test_bootstrap_matches_scipy(seed):
    a, b = pair(seed)
    value, ci = stats.paired_bootstrap(a, b, n_boot=20_000)
    ref = bootstrap((a.astype(float), b.astype(float)), lambda x, y, axis: y.mean(axis) - x.mean(axis),
                    paired=True, method="percentile", n_resamples=20_000, random_state=1)
    assert value == pytest.approx(b.mean() - a.mean())
    assert ci == pytest.approx(tuple(ref.confidence_interval), abs=0.01)


def test_bootstrap_is_reproducible():
    a, b = pair(0)
    assert stats.paired_bootstrap(a, b, seed=3) == stats.paired_bootstrap(a, b, seed=3)


@pytest.mark.parametrize("seed", range(5))
def test_wilson_and_holm_match_statsmodels(seed):
    a, _ = pair(seed)
    assert stats.wilson(a) == pytest.approx(proportion_confint(a.sum(), len(a), method="wilson"))
    p = np.random.default_rng(seed).random(8) ** 3
    assert stats.holm(p) == pytest.approx(multipletests(p, method="holm")[1].tolist())


@pytest.mark.parametrize("call", [
    lambda: stats.paired_bootstrap([1, 0], [1]),
    lambda: stats.mcnemar_exact([1, 0], [1]),
    lambda: stats.wilson([]),
])
def test_bad_shapes_are_refused(call):
    with pytest.raises(ValueError):
        call()
