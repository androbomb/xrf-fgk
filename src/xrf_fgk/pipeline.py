"""Small cube adapter for notebooks and UI workers; raw counts are never changed."""
from dataclasses import dataclass
import numpy as np
from .pca import fit_pca, PCAResult
from .clustering import fit_gk, GKResult


@dataclass(frozen=True)
class AnalysisResult:
    pca: PCAResult
    clustering: GKResult
    mask: np.ndarray
    spatial_shape: tuple
    energy: np.ndarray | None

    @property
    def membership_maps(self):
        out = np.full((*self.spatial_shape, self.clustering.memberships.shape[1]), np.nan)
        out[self.mask] = self.clustering.memberships
        return out

    @property
    def labels(self):
        out = np.full(self.spatial_shape, -1, dtype=np.int64)
        out[self.mask] = self.clustering.memberships.argmax(axis=1)
        return out


def analyze_cube(cube, *, n_components=5, n_clusters=4, mask=None, energy=None,
                 standardize=True, backend='numpy', m=2., max_iter=200,
                 tol=1e-6, reg_covar=1e-6, seed=0, batch_size=None,
                 normalize_channel=True, normalize_intensity=False):
    """Analyze H,W,D counts in C order. True mask values select pixels.

    Nonfinite/negative selected counts are rejected. Excluded pixels may contain NaN.
    All-zero selected spectra are rejected: exclude them with a mask deliberately.
    Optional energy must be finite and strictly increasing; its unit is caller-defined.

    batch_size (int | None): chunk the GK fit loop (X stays on the host); trades time
    for lower device memory. PCA is not batched. Not bit-identical to the full-batch fit.
    Use batching only for much larger sets (>~10M selected pixels): at this size the
    per-chunk host->device transfer dominates and batching is slower (measured on a
    222k-pixel mosaic: 106.8 s vs 10.2 s full-batch GPU).
    normalize_channel (bool): PCA scaling convention — True (default, the paper):
    per-channel centres/scales; False (legacy notebooks): per-spectrum centres/scales.
    normalize_intensity (bool): divide each raw spectrum by its total counts before
    PCA (discarded scale — inverse_transform is then undefined).
    """
    cube = np.asarray(cube)
    if cube.ndim != 3 or min(cube.shape) < 1 or cube.dtype.kind not in 'iuf':
        raise ValueError('cube must be a non-empty real H,W,D array')
    if mask is None:
        mask = np.ones(cube.shape[:2], dtype=bool)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != cube.shape[:2] or mask.sum() < 2:
        raise ValueError('mask must be boolean H,W and select at least two pixels')
    X = cube[mask]
    if not np.isfinite(X).all() or (X < 0).any() or np.any(np.all(X == 0, axis=1)):
        raise ValueError('Selected counts must be finite, nonnegative and not all-zero per pixel')
    if energy is not None:
        energy = np.asarray(energy)
        if energy.dtype.kind not in 'iuf' or energy.shape != (cube.shape[2],):
            raise ValueError('energy must be a real vector of length D')
        energy = energy.astype(float, copy=True)
        if not np.isfinite(energy).all() or np.any(np.diff(energy) <= 0):
            raise ValueError('energy must be finite and strictly increasing')
    pca = fit_pca(X, n_components, standardize=standardize, backend=backend,
                  normalize_channel=normalize_channel, normalize_intensity=normalize_intensity)
    clustering = fit_gk(pca.scores, n_clusters, m=m, max_iter=max_iter, tol=tol,
                        reg_covar=reg_covar, seed=seed, backend=backend,
                        batch_size=batch_size)
    return AnalysisResult(pca, clustering, mask.copy(), cube.shape[:2], energy)
