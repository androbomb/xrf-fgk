"""Feature-centred PCA with explicit scaling and reusable transforms."""
from dataclasses import dataclass
import numpy as np
from ._validation import integer, matrix, namespace


@dataclass(frozen=True)
class PCAResult:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray  # P,D; rows are principal directions
    explained_variance: np.ndarray  # energy vs origin: s^2 / (N-1) per component
    explained_variance_ratio: np.ndarray  # fraction of total energy (NOT raw-score variance)
    scores: np.ndarray
    standardize: bool
    normalize_channel: bool = True
    normalize_intensity: bool = False
    # With normalize_channel=True (default), explained_variance is the variance of
    # the centered components (paper). With the legacy per-spectrum branch each row
    # is forced to zero mean, so this is un-centered SVD energy — labeled as energy,
    # not as sample variance of scores.

    def transform(self, X):
        X = matrix(X)
        if X.shape[1] != self.mean.size:
            raise ValueError('Feature count differs from the fitted PCA')
        Z = X.astype(np.float64, copy=False)
        if self.normalize_intensity:
            tot = Z.sum(axis=1)
            if (tot <= 0).any():
                raise ValueError('zero-total spectrum cannot be intensity-normalized')
            Z = Z / tot[:, None]
        if self.normalize_channel:
            Z = (Z - self.mean) / self.scale
        else:
            row_mean = Z.mean(axis=1, keepdims=True)
            if self.standardize:
                scale = np.where((s := Z.std(axis=1, keepdims=True)) == 0, 1., s)
                Z = (Z - row_mean) / scale
            else:
                Z = Z - row_mean
        return Z @ self.components.T

    def inverse_transform(self, scores):
        scores = matrix(scores, 'scores')
        if scores.shape[1] != self.components.shape[0]:
            raise ValueError('Component count differs from the fitted PCA')
        if self.normalize_intensity or not self.normalize_channel:
            raise ValueError(
                'inverse_transform is not defined for per-spectrum or intensity-normalized fits; '
                'the per-spectrum scale/offset is discarded at fit time, so a raw reconstruction is not identifiable')
        return (scores @ self.components) * self.scale + self.mean


def fit_pca(X, n_components=5, *, standardize=True, backend='numpy',
            normalize_channel=True, normalize_intensity=False):
    """Fit thin-SVD PCA.

    Scaling convention (see docs/paper_traceability.md):
      - normalize_channel=True (default, the paper): centre and scale each channel
        across pixels.
      - normalize_channel=False (legacy notebooks): centre and scale each spectrum
        across channels per row — row-wise self-normalization, which removes the
        overall per-spectrum offset/scale (intensity information).
    normalize_intensity=True: divide each raw spectrum by its total counts before
    the scaling above. Intensity-normalized fits are not invertible by design.

    Constant channels/spectra have scale 1. No whitening or rebinning is performed.
    Population std (ddof=0) is used; variance uses N-1. All results are host float64.
    """
    X = matrix(X, min_rows=2)
    p = integer(n_components, 'n_components')
    if p > min(X.shape[0] - 1, X.shape[1]):
        raise ValueError('n_components exceeds min(N-1, D)')
    for name, flag in (('standardize', standardize),
                       ('normalize_channel', normalize_channel),
                       ('normalize_intensity', normalize_intensity)):
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError(f'{name} must be a boolean')
    xp = namespace(backend)
    Xw = X.astype(np.float64, copy=False)
    if normalize_intensity:
        tot = Xw.sum(axis=1)
        if (tot <= 0).any():
            raise ValueError('zero-total spectrum cannot be intensity-normalized')
        Xw = Xw / tot[:, None]
    if normalize_channel:
        mean = Xw.mean(axis=0)
        if standardize:
            scale = np.where((s := Xw.std(axis=0)) == 0, 1., s)
            Z = (Xw - mean) / scale
        else:
            scale = np.ones(Xw.shape[1])
            Z = Xw - mean
    else:
        # Per-spectrum scaling. mean/scale stored are channel-wise descriptors only;
        # transform() re-applies the per-spectrum self-scaling to the new input.
        mean = Xw.mean(axis=0)
        scale = np.ones(Xw.shape[1])
        row_mean = Xw.mean(axis=1, keepdims=True)
        if standardize:
            scale_row = np.where((s := Xw.std(axis=1, keepdims=True)) == 0, 1., s)
            Z = (Xw - row_mean) / scale_row
        else:
            Z = Xw - row_mean
    if not np.isfinite(Z).all() or not np.any(Z):
        raise ValueError('PCA needs finite, non-zero variation')
    _, s, vt = xp.linalg.svd(xp.asarray(Z), full_matrices=False)
    s, vt = np.asarray(s), np.asarray(vt)
    if not np.isfinite(s).all() or not np.isfinite(vt).all():
        raise FloatingPointError('PCA produced non-finite values')
    # Fix arbitrary signs for reproducible plots; repeated eigenvalues remain ambiguous.
    signs = np.sign(vt[np.arange(vt.shape[0]), np.abs(vt).argmax(axis=1)])
    components = vt[:p] * signs[:p, None]
    variance = s**2 / (Xw.shape[0] - 1)
    if not np.isfinite(variance).all() or variance.sum() <= 0:
        raise FloatingPointError('Invalid PCA variance; rescale input')
    return PCAResult(mean, scale, components, variance[:p], variance[:p]/variance.sum(),
                     Z @ components.T, bool(standardize),
                     bool(normalize_channel), bool(normalize_intensity))
