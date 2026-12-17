"""This module implements a collection of statistical functions for evaluating RL agents on SurRoL tasks.
The functions include interquartile mean (IQM), bootstrap confidence intervals, probability of improvement, and performance profiles."""


import numpy as np


def iqm(x):
    """Interquartile mean of all scores in x (flattened): the mean of the middle 50%.
    Less sensitive than the mean to one outlier seed, and less noisy than the median. With fewer than 4 scores it falls back to the plain mean.
    """
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if n >= 4 else float(x.mean())


def bootstrap_ci(scores, stat=iqm, n_boot=5000, alpha=0.05, rng=None):
    """Method for computing a bootstrap confidence interval for a statistic (default: interquartile mean) on the given scores.

    Scores: (n_runs, n_tasks) or (n_runs,). Runs are resampled with replacement *within* each task (stratification), the statistic 
    is computed on the flattened resample, and the alpha/2 and 1-alpha/2 percentiles are returned with the point estimate.
    """
    rng = rng or np.random.default_rng(0)
    s = np.asarray(scores, float)
    if s.ndim == 1:
        s = s[:, None]
    n, m = s.shape
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, (n, m))
        boots[b] = stat(np.take_along_axis(s, idx, axis=0))
    return stat(s), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def prob_improvement(x, y):
    """P(X > Y) for one task: the Mann-Whitney U statistic normalised to [0, 1] (ties count 1/2)."""
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())


def prob_improvement_ci(x, y, n_boot=5000, alpha=0.05, rng=None):
    """Bootstrap CI for P(X > Y), resampling runs of each method independently."""
    rng = rng or np.random.default_rng(0)
    x, y = np.asarray(x, float), np.asarray(y, float)
    boots = [prob_improvement(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(n_boot)]
    return prob_improvement(x, y), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def performance_profile(scores, taus):
    """Fraction of runs whose score exceeds each threshold tau (a run-score distribution, Agarwal et al. 2021)."""
    s = np.asarray(scores, float).ravel()
    return np.array([(s > t).mean() for t in taus])


def mean_ci_t(x, alpha=0.05):
    """Mean and Student-t confidence interval (used for learning-curve bands with few seeds)."""
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, m, m
    h = stats.t.ppf(1 - alpha / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def sample_efficiency(steps, success_curve, level=0.8):
    """First number of environment steps at which the success curve reaches `level` (np.inf if never)."""
    steps, c = np.asarray(steps), np.asarray(success_curve)
    hit = np.nonzero(c >= level)[0]
    return float(steps[hit[0]]) if len(hit) else np.inf
