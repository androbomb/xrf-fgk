"""Feature-centred PCA with explicit scaling and reusable transforms."""
from dataclasses import dataclass
import numpy as np
from ._validation import integer, matrix, namespace


@dataclass(frozen=True)
class PCAResult:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray  # P,D; rows are principal directions
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    scores: np.ndarray
    standardize: bool

    def transform(self, X):
        X = matrix(X)
        if X.shape[1] != self.mean.size:
            raise ValueError('Feature count differs from the fitted PCA')
        return ((X - self.mean) / self.scale) @ self.components.T

    def inverse_transform(self, scores):
        scores = matrix(scores, 'scores')
        if scores.shape[1] != self.components.shape[0]:
            raise ValueError('Component count differs from the fitted PCA')
        return (scores @ self.components) * self.scale + self.mean


def fit_pca(X, n_components=5, *, standardize=True, backend='numpy'):
    """Fit thin-SVD PCA. Standardization is across pixels, separately per channel.

    Constant channels have scale 1. No whitening or rebinning is performed.
    Population std (ddof=0) is used; variance uses N-1. All results are host float64.
    """
    X = matrix(X, min_rows=2)
    p = integer(n_components, 'n_components')
    if p > min(X.shape[0] - 1, X.shape[1]):
        raise ValueError('n_components exceeds min(N-1, D)')
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError('standardize must be a boolean')
    xp = namespace(backend)
    mean = X.mean(axis=0)
    scale = X.std(axis=0) if standardize else np.ones(X.shape[1])
    scale = np.where(scale == 0, 1., scale)
    Z = (X - mean) / scale
    if not np.isfinite(Z).all() or not np.any(Z):
        raise ValueError('PCA needs finite, non-zero variation')
    _, s, vt = xp.linalg.svd(xp.asarray(Z), full_matrices=False)
    s, vt = np.asarray(s), np.asarray(vt)
    if not np.isfinite(s).all() or not np.isfinite(vt).all():
        raise FloatingPointError('PCA produced non-finite values')
    # Fix arbitrary signs for reproducible plots; repeated eigenvalues remain ambiguous.
    signs = np.sign(vt[np.arange(vt.shape[0]), np.abs(vt).argmax(axis=1)])
    components = vt[:p] * signs[:p, None]
    variance = s**2 / (X.shape[0] - 1)
    if not np.isfinite(variance).all() or variance.sum() <= 0:
        raise FloatingPointError('Invalid PCA variance; rescale input')
    return PCAResult(mean, scale, components, variance[:p], variance[:p]/variance.sum(),
                     Z @ components.T, bool(standardize))
