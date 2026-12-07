"""Dimensionality-reduction embeddings.

Symmetric t-SNE (van der Maaten & Hinton 2008): per-row Gaussian conditionals
symmetrized into a joint P, matched to a Student-t joint Q by a KL loss,
optimized by batch gradient descent. Both methods keep the full N x N global
matrix; neither is batched (see docs/api.md for the blocked-path rationale).
Initial coordinates come from a host NumPy RNG, so a fixed seed is identical
across backends; low-order float bits may differ on GPU.
"""
from dataclasses import dataclass

import numpy as np
import warnings

from ._validation import namespace as _namespace


def _warn_if_large(n, method):
    # Dominant intermediates are three dense N x N float64 matrices (distances,
    # kernel, P/Q copies), not one: ~24 bytes per pair.
    gb = 3.0 * n * n * 8 / 1e9
    if gb > 8.0:
        warnings.warn(
            f'{method} materializes ~{gb:.1f} GB of dense intermediates '
            f'({n} x {n} float64 matrices). Consider a seeded subsample '
            '(~10000-20000 points) for large sets, or a blocked path '
            '(not implemented yet).', RuntimeWarning, stacklevel=3)


@dataclass(frozen=True)
class TsneResult:
    """Result of `fit_tsne`: coordinates (N, d), iteration count and diagnostics."""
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
    """Per-row Gaussian conditionals (paper eq. 1) via adaptive bisection.

    sigma per row is found by halving the log-sigma interval until the row
    entropy matches log(perplexity); the bracket is expanded outward when the
    target is unreachable inside it (distances far above or below the initial
    [1e-5, 1e5] range). The final pass is verified: a row that cannot reach
    the target (e.g. identical points) raises instead of returning a garbage
    distribution.
    """
    d2 = _zero_diag(d2, xp)
    n = d2.shape[0]
    diag_mask = xp.eye(n, dtype=bool)
    target = float(np.log(perplexity))
    lo = xp.full(n, 1e-5, dtype=float)
    hi = xp.full(n, 1e5, dtype=float)
    for _ in range(200):
        mid = xp.sqrt(lo * hi)
        a = -d2 / (2.0 * mid[:, None] ** 2)
        # The diagonal is excluded from the max: it holds a=0 for sure and would
        # always win, which leaves no shift and breaks the bisection for clustered data.
        masked = xp.where(diag_mask, -1e300, a)
        m = masked.max(axis=1)
        # Diagonal is never evaluated: a - m can overflow there when m is very negative.
        raw = xp.where(diag_mask, 0.0, a - m[:, None])
        f = xp.exp(raw)
        f = _zero_diag(f, xp)
        z = f.sum(axis=1)
        p = xp.where(z[:, None] > 0.0, f / xp.maximum(z, 1e-300)[:, None], 0.0)
        entropy = -(p * xp.log(xp.maximum(p, 1e-300))).sum(axis=1)
        too_peaked = entropy < target
        lo = xp.where(too_peaked, mid, lo)
        hi = xp.where(~too_peaked, mid, hi)
        trapped_high = too_peaked & (hi <= mid * 1.001)
        hi = xp.where(trapped_high, hi * 10.0, hi)
        trapped_low = ~too_peaked & (lo >= mid * 0.999)
        lo = xp.where(trapped_low, lo / 10.0, lo)
    sigma = xp.sqrt(lo * hi)
    a = -d2 / (2.0 * sigma[:, None] ** 2)
    masked = xp.where(diag_mask, -1e300, a)
    m = masked.max(axis=1)
    raw = xp.where(diag_mask, 0.0, a - m[:, None])
    f = xp.exp(raw)
    f = _zero_diag(f, xp)
    z = f.sum(axis=1)
    p = xp.where(z[:, None] > 0.0, f / xp.maximum(z, 1e-300)[:, None], 0.0)
    if bool(xp.any(z <= 0.0)):
        raise ValueError('degenerate input: a row has no reachable Gaussian affinity '
                         '(all distances identical or zero); check the input scale or '
                         'the perplexity target')
    entropy = -(p * xp.log(xp.maximum(p, 1e-300))).sum(axis=1)
    err = xp.abs(entropy - target)
    if bool(xp.any(err > 0.2)):
        raise FloatingPointError(
            f'perplexity target {perplexity:.3f} not reached (max row deviation '
            f'{float(xp.max(err)):.2f} nats; reached perplexities '
            f'{np.round(np.exp(entropy), 2).tolist()}); check the input scale')
    return p


def _joint_p(P_per_row, n, xp):
    """Symmetrized joint P = (p + p.T) / (2N), total sum 1 (paper sec. 3.2)."""
    return (P_per_row + P_per_row.T) / (2.0 * n)


def _joint_q(Y, xp):
    """Student-t joint Q = (1 + d2)^{-1} / sum over all off-diagonal pairs."""
    yd2 = _pairwise_sq_distances(Y, xp)
    yd2 = _zero_diag(yd2, xp)
    q = 1.0 / (1.0 + yd2)
    q = _zero_diag(q, xp)
    q = q / q.sum()
    return q, yd2


def _kl_loss(P, q, xp):
    mask = P > 0.0
    p_safe = P[mask]
    q_safe = xp.maximum(q[mask], 1e-300)
    return float(xp.sum(p_safe * (xp.log(p_safe) - xp.log(q_safe))))


def _kl_gradient(P, q, yd2, Y, xp):
    """Gradient of KL(P || Q) w.r.t. Y (paper eq. A.6).

    A @ Y instead of an (N, N, d) broadcast so the memory stays flat.
    """
    kernel = 1.0 / (1.0 + yd2)
    kernel = _zero_diag(kernel, xp)
    A = (P - q) * kernel
    return 4.0 * (Y * A.sum(axis=1)[:, None] - A @ Y)


def _connected_components(W, n):
    """Count connected components of the graph W (host-side walk).

    Every positive off-diagonal weight is an edge; zero weights define the
    absent edges. This is deliberately structural (not an eigenvalue threshold):
    a faint but non-zero weight keeps a graph connected by construction.
    """
    edges = np.asarray(W)
    visited = np.zeros(n, dtype=bool)
    n_components = 0
    for seed in range(n):
        if visited[seed]:
            continue
        n_components += 1
        frontier = [seed]
        visited[seed] = True
        while frontier:
            current = frontier.pop()
            for j in np.nonzero(edges[current])[0]:
                if not visited[j]:
                    visited[j] = True
                    frontier.append(j)
    return n_components


def _validate_array(X, name='X'):
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f'{name} must be a 2D array, got shape {arr.shape}')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must be finite')
    if arr.shape[0] < 3:
        raise ValueError(f'{name} needs at least 3 rows, got {arr.shape[0]}')
    return arr


def fit_tsne(X, n_components=2, perplexity=30.0, learning_rate=50.0,
             max_iter=1000, tol=1e-4, seed=0, backend='numpy'):
    """Symmetric t-SNE on full pairwise distances.

    P is the symmetrized per-row Gaussian joint; Q is the Student-t joint
    (1 + d2)^{-1} normalized over all off-diagonal pairs; the loss is
    KL(P || Q) and the gradient follows the paper.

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
        `initial_loss` is the objective before any optimization step;
        `final_loss` is the objective recomputed on the returned coordinates.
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
    P_per_row = _conditional_probabilities(d2, perplexity, xp)
    P = _joint_p(P_per_row, n, xp)

    rng = np.random.default_rng(seed)
    Y = xp.asarray(rng.normal(0.0, 1e-3, (n, n_components)))

    # Paper optimization (van der Maaten & Hinton 2008, sec. 3.4): early
    # exaggeration (P x 4 for the first 50 iterations) and momentum
    # (0.5 below iteration 250, 0.8 at/above it). The learning rate is a simple
    # linear decay instead of Jacobs' adaptive scheme.
    # During exaggeration the objective is on a different scale, so no early
    # stopping: it is only checked in the normal phase, with the history reset
    # at the phase boundary.
    exaggeration = 50
    momenta = xp.zeros_like(Y)
    prev_loss = np.inf
    loss = np.inf
    converged = False
    initial_loss = np.nan
    it = -1
    for it in range(max_iter):
        q, yd2 = _joint_q(Y, xp)
        P_it = P * 4.0 if it < exaggeration else P
        loss = _kl_loss(P_it, q, xp)
        if it == 0:
            initial_loss = _kl_loss(P, q, xp)
        if not np.isfinite(loss):
            raise FloatingPointError('t-SNE diverged: non-finite objective')

        grad = _kl_gradient(P_it, q, yd2, Y, xp)
        lr_t = learning_rate * max(1.0 - it / max_iter, 0.1)
        mu = 0.5 if it < 250 else 0.8
        momenta = mu * momenta + grad
        Y = Y - lr_t * momenta

        if it == exaggeration:
            # Reset the comparison baseline at the phase boundary — the first
            # normal-phase loss is not on the same scale as the exaggerated ones.
            prev_loss = loss
        elif it > exaggeration:
            delta = abs(loss - prev_loss)
            prev_loss = loss
            if delta < tol:
                converged = True
                break

    # recompute the plain-P loss on the returned coordinates so final_loss matches them
    q, _ = _joint_q(Y, xp)
    final_loss = _kl_loss(P, q, xp)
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
    if float(W.sum()) <= 0.0:
        raise ValueError(f'heat kernel produced no edges (all weights underflowed to '
                         f'zero) with bandwidth {sigma:.3e}; check the bandwidth or the input scale')
    degree = W.sum(axis=1)
    if bool(xp.any(degree <= 0.0)):
        n_isolated = int(xp.sum(degree <= 0.0))
        raise ValueError(f'{n_isolated} isolated node(s) with no edges (all pairwise '
                         f'distances too large for bandwidth {sigma:.3e}); check the bandwidth or the input scale')
    d_half = 1.0 / xp.sqrt(degree)
    L = xp.eye(n) - (W * d_half[:, None]) * d_half[None, :]

    eigenvalues, eigenvectors = xp.linalg.eigh(L)
    # ascending order; the smallest n_trivial correspond to one constant
    # direction per connected component. Component count is structural (not an
    # eigenvalue threshold): a faint but non-zero edge keeps a graph connected.
    n_trivial = _connected_components(W, n)
    if n_components + n_trivial >= n:
        raise ValueError(f'graph has {n_trivial} disconnected component(s) and only '
                         f'{n - n_trivial} non-trivial directions; cannot keep '
                         f'{n_components} ({n_trivial} constant directions excluded)')
    kept = eigenvectors[:, n_trivial:n_trivial + n_components]
    kept_eigenvalues = eigenvalues[n_trivial:n_trivial + n_components]
    coords = np.asarray(kept)
    kept_eigenvalues = np.asarray(kept_eigenvalues)
    if not (np.all(np.isfinite(coords)) and np.all(np.isfinite(kept_eigenvalues))):
        raise FloatingPointError('Laplacian Eigenmaps: non-finite eigendecomposition')
    return LaplacianResult(coordinates=coords, eigenvalues=kept_eigenvalues)
