from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class MMDResult:
    mmd_squared: float
    p_value: float      # permutation test p-value
    significant: bool   # p < 0.05

    def __str__(self) -> str:
        sig = "SIGNIFICANT" if self.significant else "not significant"
        return f"MMD²={self.mmd_squared:.4f}  p={self.p_value:.4f}  ({sig})"


def _rbf_kernel(X: np.ndarray, Y: np.ndarray, bandwidth: float) -> np.ndarray:
    """RBF kernel matrix between rows of X and Y."""
    XX = np.sum(X**2, axis=1, keepdims=True)
    YY = np.sum(Y**2, axis=1, keepdims=True)
    sq_dists = XX + YY.T - 2 * X @ Y.T
    return np.exp(-sq_dists / (2 * bandwidth**2))


def _mmd_squared(X: np.ndarray, Y: np.ndarray, bandwidth: float) -> float:
    Kxx = _rbf_kernel(X, X, bandwidth)
    Kyy = _rbf_kernel(Y, Y, bandwidth)
    Kxy = _rbf_kernel(X, Y, bandwidth)
    n, m = len(X), len(Y)
    # Unbiased estimator: zero diagonal for same-sample terms
    np.fill_diagonal(Kxx, 0)
    np.fill_diagonal(Kyy, 0)
    return (Kxx.sum() / (n*(n-1)) + Kyy.sum() / (m*(m-1)) - 2*Kxy.mean())


def mmd_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_permutations: int = 200,
    bandwidth: float | None = None,
    seed: int = 42,
) -> MMDResult:
    """Two-sample MMD test. X and Y are feature matrices (n_samples × n_features).

    Uses median heuristic for bandwidth if not provided.
    Permutation test for p-value.
    """
    rng = np.random.default_rng(seed)

    # Median heuristic for bandwidth
    if bandwidth is None:
        Z = np.vstack([X, Y])
        dists = np.sqrt(((Z[:, None] - Z[None, :]) ** 2).sum(axis=-1))
        bandwidth = float(np.median(dists[dists > 0]))
        if bandwidth == 0:
            bandwidth = 1.0

    observed = _mmd_squared(X, Y, bandwidth)

    # Permutation test
    combined = np.vstack([X, Y])
    n = len(X)
    null_stats = []
    for _ in range(n_permutations):
        perm = rng.permutation(len(combined))
        X_perm = combined[perm[:n]]
        Y_perm = combined[perm[n:]]
        null_stats.append(_mmd_squared(X_perm, Y_perm, bandwidth))

    p_value = float(np.mean(np.array(null_stats) >= observed))
    return MMDResult(mmd_squared=float(observed), p_value=p_value, significant=p_value < 0.05)
