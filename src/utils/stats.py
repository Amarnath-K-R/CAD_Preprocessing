import logging

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Friedman test
# ---------------------------------------------------------------------------

def friedman_test(results_matrix: np.ndarray) -> tuple[float, float]:
    """
    Non-parametric test across k conditions.

    Args:
        results_matrix : (N, k) — rows=subjects (folds), cols=methods

    Returns:
        (chi2_statistic, p_value)
    """
    groups = [results_matrix[:, i] for i in range(results_matrix.shape[1])]
    stat, p = friedmanchisquare(*groups)
    return float(stat), float(p)


# ---------------------------------------------------------------------------
# Nemenyi post-hoc
# ---------------------------------------------------------------------------

def nemenyi_posthoc(results_matrix: np.ndarray, alpha: float = 0.05) -> pd.DataFrame:
    """
    Pairwise Nemenyi test after a significant Friedman result.
    Uses the critical difference approach (Demsar, 2006).

    Args:
        results_matrix : (N, k) array — rows=folds, cols=methods
        alpha          : significance level (0.05 or 0.10)

    Returns:
        DataFrame of pairwise p-values (approximate, based on rank differences)
    """
    if hasattr(results_matrix, "values"):
        results_matrix = results_matrix.values
    n, k = results_matrix.shape

    # Compute average ranks per method
    ranks = np.zeros_like(results_matrix, dtype=float)
    for i in range(n):
        ranks[i] = _rank_row(results_matrix[i])
    avg_ranks = ranks.mean(axis=0)

    # Standard error of rank difference
    se = np.sqrt(k * (k + 1) / (6 * n))

    # Build pairwise p-value matrix using normal approximation
    from scipy.stats import norm
    p_matrix = np.ones((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            z = abs(avg_ranks[i] - avg_ranks[j]) / se
            p = 2 * (1 - norm.cdf(z))   # two-tailed
            p_matrix[i, j] = p
            p_matrix[j, i] = p

    return pd.DataFrame(p_matrix)


def _rank_row(row: np.ndarray) -> np.ndarray:
    """Average ranks (ascending) for a 1D array."""
    temp = row.argsort()
    ranks = np.empty_like(temp, dtype=float)
    ranks[temp] = np.arange(1, len(row) + 1)
    return ranks


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank test (pairwise)
# ---------------------------------------------------------------------------

def wilcoxon_pairwise(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> tuple[float, float]:
    """
    Wilcoxon signed-rank test between two paired score vectors.

    Returns:
        (statistic, p_value)
    """
    if np.allclose(scores_a, scores_b):
        return 0.0, 1.0
    stat, p = wilcoxon(scores_a, scores_b, alternative="two-sided")
    return float(stat), float(p)


# ---------------------------------------------------------------------------
# Bonferroni correction
# ---------------------------------------------------------------------------

def bonferroni_correction(
    p_values: list[float],
    alpha: float = 0.05,
) -> list[bool]:
    """
    Returns list of booleans: True if significant after Bonferroni correction.
    """
    m = len(p_values)
    return [p < (alpha / m) for p in p_values]


# ---------------------------------------------------------------------------
# Spearman correlation
# ---------------------------------------------------------------------------

def spearman_correlation(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float]:
    """
    Returns:
        (rho, p_value)
    """
    result = spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)
