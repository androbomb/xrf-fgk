"""Regularized Gustafson-Kessel clustering; one algorithm, two array backends."""
from dataclasses import dataclass
import warnings
import numpy as np
from ._validation import integer, matrix, namespace


def _memberships(d2, m, xp):
    zero = d2 == 0
    count = xp.sum(zero, axis=1, keepdims=True)
    logs = xp.log(xp.maximum(d2, xp.finfo(d2.dtype).tiny))
    # Subtract BEFORE division so a fuzzifier close to 1 cannot overflow positively.
    logits = -(logs - xp.min(logs, axis=1, keepdims=True)) / (m - 1)
    weights = xp.exp(logits)
    normal = weights / xp.sum(weights, axis=1, keepdims=True)
    return xp.where(count > 0, zero / xp.maximum(count, 1), normal)


def _gk_loop_batched(X, U, k, m, reg_covar, xp, batch_size, max_iter, tol):
    """Pixel-chunked variant of the GK loop.

    X stays on the host; each chunk is moved to the backend per pass, so device
    peak memory is one chunk plus accumulators instead of the full spectra matrix.
    Arithmetic is the same algorithm as the full-batch loop, but summation order
    differs, so results are not bit-identical. Convergence is identical.
    """
    n, P = X.shape
    splits = [(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]
    history, converged, delta, iteration = [], False, np.inf, 0
    for iteration in range(1, max_iter + 1):
        # pass 1: global mass, centers, covariances, metrics
        mass = np.zeros(k, dtype=np.float64)
        for s, e in splits:
            wb = xp.asarray(U[s:e]) ** m
            mass += np.asarray(wb.sum(axis=0))
        centers = np.zeros((k, P), dtype=np.float64)
        for s, e in splits:
            wb = xp.asarray(U[s:e]) ** m
            centers += np.asarray(wb.T @ xp.asarray(X[s:e]))
        centers /= mass[:, None]
        covariances, metrics = np.zeros((k, P, P)), np.zeros((k, P, P))
        for kk in range(k):
            acc = np.zeros((P, P))
            for s, e in splits:
                wb = (xp.asarray(U[s:e]) ** m)[:, kk]
                Xb = xp.asarray(X[s:e])
                diff = Xb - xp.asarray(centers[kk])
                acc += np.asarray(diff.T @ (wb[:, None] * diff))
            cov = acc / mass[kk]
            cov = (cov + cov.T) / 2 + reg_covar * np.eye(P)
            covariances[kk] = cov
            eig, vec = np.linalg.eigh(cov)
            factors = np.exp(np.mean(np.log(eig)) - np.log(eig))
            metrics[kk] = (vec * factors) @ vec.T
        # pass 2: distances, memberships, cost, delta, mass per chunk
        new_U = np.empty_like(U)
        cost, delta, mass_k = 0.0, 0.0, np.zeros(k, dtype=np.float64)
        for s, e in splits:
            Xb = xp.asarray(X[s:e])
            cols = []
            for kk in range(k):
                diff = Xb - xp.asarray(centers[kk])
                cols.append(xp.maximum(xp.sum((diff @ xp.asarray(metrics[kk])) * diff, axis=1), 0))
            d2 = xp.stack(cols, axis=1)
            new = _memberships(d2, m, xp)
            cost += float(xp.sum(new ** m * d2))
            delta = max(delta, float(xp.max(xp.abs(new - xp.asarray(U[s:e])))))
            mass_k += np.asarray(xp.sum(new ** m, axis=0))
            new_U[s:e] = np.asarray(new)
        mass = float(np.min(mass_k))
        U = new_U
        history.append(cost)
        if delta <= tol:
            converged = True
            break
    return centers, covariances, metrics, U, history, iteration, converged, delta, mass


def memberships_from_squared_distances(distances, m=2.):
    """Normalize inverse squared distances; split exact-zero ties equally."""
    d2 = matrix(distances, 'squared distances')
    if not np.isfinite(m) or m <= 1 or (d2 < 0).any():
        raise ValueError('Require m > 1 and nonnegative squared distances')
    return _memberships(d2, m, np)


def _model(X, U, m, ridge, xp):
    weights = U**m
    mass = xp.sum(weights, axis=0)
    centers = (weights.T @ X) / mass[:, None]
    covariances, metrics = [], []
    # Avoid an N,K,P residual tensor and any N,N allocation.
    for k in range(U.shape[1]):
        diff = X - centers[k]
        cov = (diff.T @ (weights[:, k, None] * diff)) / mass[k]
        cov = (cov + cov.T) / 2 + ridge * xp.eye(X.shape[1], dtype=X.dtype)
        eig, vec = xp.linalg.eigh(cov)
        # A non-positive eigenvalue is a numerical failure, not a silent fallback.
        factors = xp.exp(xp.mean(xp.log(eig)) - xp.log(eig))
        metrics.append((vec * factors) @ vec.T)
        covariances.append(cov)
    return centers, xp.stack(covariances), xp.stack(metrics)


def _distances(X, centers, metrics, xp):
    columns = []
    for k in range(centers.shape[0]):
        diff = X - centers[k]
        columns.append(xp.maximum(xp.sum((diff @ metrics[k]) * diff, axis=1), 0))
    return xp.stack(columns, axis=1)


@dataclass(frozen=True)
class GKResult:
    centers: np.ndarray
    covariances: np.ndarray  # regularized; the actual matrices used by the metric
    metrics: np.ndarray
    memberships: np.ndarray
    objective_history: np.ndarray
    n_iter: int
    converged: bool
    membership_delta: float
    m: float
    reg_covar: float
    backend: str
    seed: int
    tol: float
    max_iter: int
    initialization: str
    batch_size: int | None = None

    def predict_memberships(self, X):
        X = matrix(X)
        if X.shape[1] != self.centers.shape[1]:
            raise ValueError('Feature count differs from the fitted model')
        return memberships_from_squared_distances(_distances(X, self.centers, self.metrics, np), self.m)


def fit_gk(X, n_clusters, *, m=2., max_iter=200, tol=1e-6,
           reg_covar=1e-6, seed=0, backend='numpy', initial_memberships=None,
           batch_size=None):
    """Fit GK in reduced space. Returns host arrays and explicit convergence status.

    ridge is an absolute diagonal covariance addition in input-feature units squared.
    Each iteration fits centers/metrics from U, then updates U. Returned U matches
    predict_memberships(X); centers reflect the immediately preceding U. At a fixed
    point they agree. No claim of monotonic objective under regularization is made.

    batch_size (int | None): chunk the pixel axis in the fit loop; X stays on the
    host and each chunk is moved to the backend per pass, trading time for lower
    device memory. Summation order differs, so results are not bit-identical.
    Use batching only for much larger sets (>~10M selected pixels): below that the
    per-chunk host->device transfer dominates and it is slower (measured: ~107 s
    batched vs ~10 s full-batch jax on a 222k-pixel mosaic).
    The PCA step is not batched (single-shot SVD).
    """
    X = matrix(X, min_rows=2)
    k = integer(n_clusters, 'n_clusters', 2)
    steps = integer(max_iter, 'max_iter')
    seed = integer(seed, 'seed', 0)
    if k > X.shape[0]:
        raise ValueError('n_clusters cannot exceed sample count')
    for name, value in [('m', m), ('tol', tol), ('reg_covar', reg_covar)]:
        if not np.isscalar(value) or not np.isfinite(value) or value <= (1 if name == 'm' else 0):
            raise ValueError(f'{name} is outside its valid range')
    xp = namespace(backend)
    if batch_size is not None:
        batch_size = integer(batch_size, 'batch_size')
    if initial_memberships is None:
        U = np.random.default_rng(seed).uniform(.1, 1., size=(X.shape[0], k))
        U /= U.sum(axis=1, keepdims=True)
    else:
        U = matrix(initial_memberships, 'initial_memberships').copy()
        if U.shape != (X.shape[0], k) or (U < 0).any() or not np.allclose(U.sum(1), 1):
            raise ValueError('Initial memberships must have shape N,K and rows summing to one')
    if np.any(np.sum(U**m, axis=0) <= np.finfo(float).tiny):
        raise ValueError('A cluster has zero or numerically negligible weight')
    if batch_size is not None:
        centers, covs, metrics, U, history, iteration, converged, delta, mass = \
            _gk_loop_batched(X, U, k, m, reg_covar, xp, batch_size, steps, tol)
        cost = history[-1] if history else float('nan')
        if not np.isfinite(cost) or mass <= np.finfo(float).tiny:
            raise FloatingPointError('Degenerate GK iteration; rescale data, lower K or increase reg_covar')
        arrays = [np.asarray(a) for a in (centers, covs, metrics, U)]
        if not all(np.isfinite(a).all() for a in arrays):
            raise FloatingPointError('Non-finite model; no result returned')
        if not converged:
            warnings.warn('GK reached max_iter without convergence', RuntimeWarning, stacklevel=2)
        return GKResult(*arrays, np.asarray(history), iteration, converged, delta,
                        float(m), float(reg_covar), backend, seed, float(tol), steps,
                        "provided" if initial_memberships is not None else "seeded_soft_uniform",
                        batch_size=batch_size)

    X, U = xp.asarray(X), xp.asarray(U)

    def step(data, membership):
        centers, covs, metrics = _model(data, membership, m, reg_covar, xp)
        d2 = _distances(data, centers, metrics, xp)
        new = _memberships(d2, m, xp)
        cost = xp.sum(new**m * d2)
        delta = xp.max(xp.abs(new - membership))
        mass = xp.min(xp.sum(new**m, axis=0))
        return centers, covs, metrics, new, cost, delta, mass

    if backend == 'jax':
        import jax
        step = jax.jit(step)
    history, converged = [], False
    for iteration in range(1, steps + 1):
        centers, covs, metrics, U, cost, delta, mass = step(X, U)
        cost, delta, mass = float(cost), float(delta), float(mass)
        if not np.isfinite([cost, delta, mass]).all() or mass <= np.finfo(float).tiny:
            raise FloatingPointError('Degenerate GK iteration; rescale data, lower K or increase reg_covar')
        history.append(cost)
        if delta <= tol:
            converged = True
            break
    arrays = [np.asarray(a) for a in (centers, covs, metrics, U)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise FloatingPointError('Non-finite model; no result returned')
    if not converged:
        warnings.warn('GK reached max_iter without convergence', RuntimeWarning, stacklevel=2)
    return GKResult(*arrays, np.asarray(history), iteration, converged, delta,
                    float(m), float(reg_covar), backend, seed, float(tol), steps,
                    "provided" if initial_memberships is not None else "seeded_soft_uniform",
                    batch_size=batch_size)
