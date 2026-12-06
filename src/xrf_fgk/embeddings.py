"""Fresh, validated dimensionality-reduction embeddings.

NumPy float64, or a JAX backend selected per call; not a paper reproduction.
This is not the legacy reference implementation and does not reuse its code
paths. Memory for both methods is O(N*N) (global pairwise matrix); neither is
batched (see docs/api.md for the blocked-path rationale). Initial coordinates
come from a host NumPy RNG, so a fixed seed is identical across backends;
low-order float bits may differ on GPU.
"""
from dataclasses import dataclass

import numpy as np
import warnings

from ._validation import namespace as _namespace


def _warn_if_large(n, method):
    gb = n * n * 8 / 1e9
    if gb > 8.0:
        warnings.warn(
            f'{method} materializes a {n} x {n} float64 matrix (~{gb:.1f} GB). Consider a '
            'seeded subsample (~10000-20000 points) for large sets, or a blocked path '
            '(not implemented yet).', RuntimeWarning, stacklevel=3)


@dataclass(frozen=True)
class TsneResult:
    """Result of `fit_tsne`: coordinates (N, d), iteration count and convergence."""
    coordinates: np.ndarray
    n_iter: int
    converged: bool
    initial_loss: float
    final_loss: float


@dataclass(frozen=True)
class LaplacianResult:
    """Result of `fit_laplacian`: coordinates (N, d) and their eigenvalues."""
    coordinates: np.ndarray
    eigenvalues: np.ndarray


def _pairwise_sq_distances(X, xp):
    d2 = (xp.sum(X * X, axis=1, keepdims=True)
          + xp.sum(X * X, axis=1, keepdims=True).T
          - 2.0 * (X @ X.T))
    return xp.maximum(d2, 0.0)


def _zero_diag(a, xp):
    n = a.shape[0]
    return xp.where(xp.eye(n, dtype=bool), 0.0, a)


def _conditional_probabilities(d2, perplexity, xp):
    d2 = _zero_diag(d2, xp)
    n = d2.shape[0]
    target = np.log(perplexity)
    lo = xp.full(n, 1e-5, dtype=float)
    hi = xp.full(n, 1e5, dtype=float)
    for _ in range(100):
        mid = xp.sqrt(lo * hi)
        w = xp.exp(-d2 / (2.0 * mid[:, None] ** 2))
        w = _zero_diag(w, xp)
        z = w.sum(axis=1)
        p = xp.where(z[:, None] > 0.0, w / xp.maximum(z, 1e-300)[:, None], 0.0)
        entropy = -(p * xp.log(xp.maximum(p, 1e-300))).sum(axis=1)
        too_peaked = entropy < target
        lo = xp.where(too_peaked, mid, lo)
        hi = xp.where(too_peaked, hi, mid)
    sigma = xp.sqrt(lo * hi)
    w = xp.exp(-d2 / (2.0 * sigma[:, None] ** 2))
    w = _zero_diag(w, xp)
    z = w.sum(axis=1)
    return xp.where(z[:, None] > 0.0, w / xp.maximum(z, 1e-300)[:, None], 0.0)


def _conditional_q(Y, xp):
    yd2 = _pairwise_sq_distances(Y, xp)
    yd2 = _zero_diag(yd2, xp)
    q = 1.0 / (1.0 + yd2)
    q = _zero_diag(q, xp)
    total = q.sum()
    return q / total, yd2


def _kl_loss(P, q, xp):
    p_safe = P[P > 0.0]
    q_safe = xp.maximum(q[P > 0.0], 1e-300)
    return float(xp.sum(p_safe * (xp.log(p_safe) - xp.log(q_safe))))


def _validate_array(X, name='X'):
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f'{name} must be a 2D array, got shape {arr.shape}')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must be finite')
    if arr.shape[0] < 3:
        raise ValueError(f'{name} needs at least 3 rows, got {arr.shape[0]}')
    return arr


def _kl_gradient(P, q, yd2, Y, xp):
    n = Y.shape[0]
    diff = Y[:, None, :] - Y[None, :, :]
    w = 1.0 / (1.0 + yd2)
    w = _zero_diag(w, xp)
    z = w.sum()
    sym = (P + P.T) * w
    total = xp.sum(P)
    return (2.0 * xp.sum(sym[:, :, None] * diff, axis=1)
            - (4.0 * total / z) * xp.sum((w ** 2)[:, :, None] * diff, axis=1))


def fit_tsne(X, n_components=2, perplexity=30.0, learning_rate=10.0,
             max_iter=1000, tol=1e-4, seed=0, backend='numpy'):
    """Standard (non-Barnes-Hut) t-SNE on full pairwise distances.

    Args:
        X (N, D) finite real array
        n_components (int): embedding dimension (usually 2 or 3)
        perplexity (float): perplexity target for the Gaussian affinity
        learning_rate (float): base gradient-descent step
        max_iter (int): maximum iterations
        tol (float): stop when the objective changes by less than this
        seed (int): RNG seed (used only for the initial coordinates)
        backend (str): 'numpy' or 'jax'. The initial coordinates come from a host
            NumPy RNG either way, so a fixed seed is identical across backends.
            JAX float64 is required on the JAX path (JAX_ENABLE_X64=1).

    Returns:
        TsneResult with coordinates and convergence diagnostics.
    """
    arr = _validate_array(X)
    n = arr.shape[0]
    _warn_if_large(n, 't-SNE')
    if not isinstance(n_components, int) or n_components < 1:
        raise ValueError('n_components must be a positive integer')
    if not 1.0 < perplexity < n - 1.0:
        raise ValueError(f'perplexity must be in (1, {n - 1}), got {perplexity}')
    if not (learning_rate > 0.0):
        raise ValueError('learning_rate must be positive')
    if not (max_iter >= 1):
        raise ValueError('max_iter must be at least 1')
    if not (tol > 0.0):
        raise ValueError('tol must be positive')
    if not (isinstance(seed, int) and seed >= 0):
        raise ValueError('seed must be a nonnegative integer')
    xp = _namespace(backend)

    d2 = _pairwise_sq_distances(xp.asarray(arr), xp)
    P = _conditional_probabilities(d2, perplexity, xp)

    rng = np.random.default_rng(seed)
    Y = xp.asarray(rng.normal(0.0, 1e-3, (n, n_components)))

    prev_loss = np.inf
    loss = np.inf
    converged = False
    initial_loss = np.nan
    for it in range(max_iter):
        yd2 = _pairwise_sq_distances(Y, xp)
        q, _ = _conditional_q(Y, xp)
        loss = _kl_loss(P, q, xp)
        if it == 0:
            initial_loss = loss
        if not np.isfinite(loss):
            raise FloatingPointError('t-SNE diverged: non-finite objective')

        grad = _kl_gradient(P, q, yd2, Y, xp)
        lr_t = learning_rate * max(1.0 - it / max_iter, 0.1)
        Y = Y - lr_t * grad

        delta = abs(loss - prev_loss)
        prev_loss = loss
        if delta < tol:
            converged = True
            break

    final_loss = loss
    coordinates = np.asarray(Y)
    if not np.all(np.isfinite(coordinates)):
        raise FloatingPointError('t-SNE diverged: non-finite coordinates')
    return TsneResult(coordinates=coordinates, n_iter=it + 1, converged=converged,
                      initial_loss=initial_loss, final_loss=final_loss)


def fit_laplacian(X, n_components=2, bandwidth=None, backend='numpy'):
    """Symmetric-normalized Laplacian Eigenmaps.

    Args:
        X (N, D) finite real array
        n_components (int): number of eigenvectors to keep (default 2)
        bandwidth (float | None): heat-kernel sigma. If None, set to the median
            pairwise distance in X.
        backend (str): 'numpy' or 'jax'. JAX float64 is required on the JAX path
            (JAX_ENABLE_X64=1).

    Returns:
        LaplacianResult with coordinates (N, n_components) and the eigenvalues
        of the kept directions. Coordinate sign/rotation is arbitrary; only
        relative structure is meaningful.
    """
    arr = _validate_array(X)
    n = arr.shape[0]
    _warn_if_large(n, 'Laplacian Eigenmaps')
    if not isinstance(n_components, int) or n_components < 1:
        raise ValueError('n_components must be a positive integer')
    if n_components + 1 >= n:
        raise ValueError(f'n_components ({n_components}) requires at least {n_components + 1} samples, got {n}')
    xp = _namespace(backend)

    d2 = _pairwise_sq_distances(xp.asarray(arr), xp)
    upper_mask = xp.triu(xp.ones((n, n), dtype=bool), k=1)
    upper = xp.sqrt(d2)[upper_mask]
    if float(upper.max()) == 0.0:
        raise ValueError('X is degenerate: no pairwise distances')
    sigma = float(xp.median(upper)) if bandwidth is None else float(bandwidth)
    if not (sigma > 0.0 and np.isfinite(sigma)):
        raise ValueError('bandwidth must be positive and finite')

    W = xp.exp(-d2 / (2.0 * sigma ** 2))
    W = _zero_diag(W, xp)
    degree = W.sum(axis=1)
    degree = xp.maximum(degree, 1e-12)
    d_half = 1.0 / xp.sqrt(degree)
    L = xp.eye(n) - (W * d_half[:, None]) * d_half[None, :]

    eigenvalues, eigenvectors = xp.linalg.eigh(L)
    coords = eigenvectors[:, 1:n_components + 1]
    kept_eigenvalues = eigenvalues[1:n_components + 1]
    coords = np.asarray(coords)
    kept_eigenvalues = np.asarray(kept_eigenvalues)
    if not (np.all(np.isfinite(coords)) and np.all(np.isfinite(kept_eigenvalues))):
        raise FloatingPointError('Laplacian Eigenmaps: non-finite eigendecomposition')
    return LaplacianResult(coordinates=coords, eigenvalues=kept_eigenvalues)
