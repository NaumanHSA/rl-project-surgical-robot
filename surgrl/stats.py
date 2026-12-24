"""Statistics for comparing RL agents over a few training seeds.

Interquartile mean (IQM), stratified bootstrap confidence intervals, probability of improvement and performance
profiles, as recommended by Agarwal et al. (2021), plus a Student-t interval for few seeds and an exact
Mann-Whitney test for comparing two methods. ``scripts/make_results_summary.py`` uses them for the summary tables.
"""

import numpy as np


def iqm(x) -> float:
    """Interquartile mean of all scores in x (flattened): the mean of the middle 50%.

    Less sensitive than the mean to one outlier seed, and less noisy than the median. With fewer than 4 scores it
    falls back to the plain mean.

    Args:
        x: Scores, any shape.

    Returns:
        The interquartile mean.
    """
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if n >= 4 else float(x.mean())


def bootstrap_ci(scores, stat=iqm, n_boot=5000, alpha=0.05, rng=None) -> tuple[float, float, float]:
    """Bootstrap confidence interval for a statistic (default: interquartile mean) of the scores.

    Runs are resampled with replacement *within* each task (stratification), the statistic is computed on the
    flattened resample, and the alpha/2 and 1-alpha/2 percentiles are returned with the point estimate.

    Args:
        scores: Array of shape (n_runs, n_tasks) or (n_runs,).
        stat: Function from an array of scores to one number.
        n_boot: Number of bootstrap resamples.
        alpha: 1 minus the confidence level (0.05 gives a 95% interval).
        rng: Random generator; seeded with 0 if None, so the interval is repeatable.

    Returns:
        A tuple (point estimate, lower bound, upper bound).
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


def prob_improvement(x, y) -> float:
    """P(X > Y) for one task: the Mann-Whitney U statistic normalised to [0, 1] (ties count 1/2).

    Args:
        x: Scores of method X, one per run.
        y: Scores of method Y, one per run.

    Returns:
        The probability that a random run of X beats a random run of Y.
    """
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())


def prob_improvement_ci(x, y, n_boot=5000, alpha=0.05, rng=None) -> tuple[float, float, float]:
    """Bootstrap CI for P(X > Y), resampling runs of each method independently.

    Args:
        x: Scores of method X, one per run.
        y: Scores of method Y, one per run.
        n_boot: Number of bootstrap resamples.
        alpha: 1 minus the confidence level.
        rng: Random generator; seeded with 0 if None.

    Returns:
        A tuple (point estimate, lower bound, upper bound).
    """
    rng = rng or np.random.default_rng(0)
    x, y = np.asarray(x, float), np.asarray(y, float)
    boots = [prob_improvement(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(n_boot)]
    return (
        prob_improvement(x, y),
        float(np.percentile(boots, 100 * alpha / 2)),
        float(np.percentile(boots, 100 * (1 - alpha / 2))),
    )


def performance_profile(scores, taus) -> np.ndarray:
    """Fraction of runs whose score exceeds each threshold tau (a run-score distribution, Agarwal et al. 2021).

    Args:
        scores: Scores, any shape.
        taus: Thresholds.

    Returns:
        One fraction per threshold.
    """
    s = np.asarray(scores, float).ravel()
    return np.array([(s > t).mean() for t in taus])


def mean_ci_t(x, alpha=0.05) -> tuple[float, float, float]:
    """Mean and Student-t confidence interval (used for learning-curve bands with few seeds).

    Args:
        x: One value per run.
        alpha: 1 minus the confidence level.

    Returns:
        A tuple (mean, lower bound, upper bound). With one run the bounds equal the mean.
    """
    from scipy import stats

    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, m, m
    h = stats.t.ppf(1 - alpha / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def mann_whitney_p(x, y) -> float:
    """Exact two-sided Mann-Whitney U test between two sets of runs (no normality assumption).

    With five seeds per method the smallest possible p-value is 0.008, so this is a test of whether every run of
    one method beats every run of the other, more or less.

    Args:
        x: Scores of method X, one per run.
        y: Scores of method Y, one per run.

    Returns:
        The p-value, or 1.0 when every score of both sets is the same.
    """
    from scipy import stats

    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.unique(np.concatenate([x, y])).size == 1:
        return 1.0
    return float(stats.mannwhitneyu(x, y, alternative='two-sided', method='exact').pvalue)


def sample_efficiency(steps, success_curve, level=0.8) -> float:
    """First number of environment steps at which the success curve reaches `level` (np.inf if never).

    Args:
        steps: Environment steps at each evaluation.
        success_curve: Success rate (0 to 1) at each evaluation.
        level: Success rate to reach.

    Returns:
        The step count, or ``np.inf`` if the curve never reaches the level.
    """
    steps, c = np.asarray(steps), np.asarray(success_curve)
    hit = np.nonzero(c >= level)[0]
    return float(steps[hit[0]]) if len(hit) else np.inf
