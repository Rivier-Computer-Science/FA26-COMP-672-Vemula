"""Bootstrap statistics. The resampling unit is the utterance."""
import numpy as np


def _idx(n, B, seed):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def bootstrap_rate_ci(err, n, B=10000, seed=0):
    """Point estimate and 95% CI of sum(err)/sum(n) over utterances."""
    err, n = np.asarray(err, float), np.asarray(n, float)
    idx = _idx(len(n), B, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = err[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return err.sum() / n.sum(), lo, hi


def paired_bootstrap_diff(err_noisy, err_clean, n, B=10000, seed=0):
    """Paired difference (noisy - clean) in error rate on the SAME utterances.

    Both arrays are per-utterance error counts (already averaged over noise seeds);
    n is per-utterance reference-word count. Returns (diff, lo, hi) for a 95% CI.
    """
    a, c, n = (np.asarray(x, float) for x in (err_noisy, err_clean, n))
    idx = _idx(len(n), B, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (a[idx].sum(1) - c[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return (a.sum() - c.sum()) / n.sum(), lo, hi
