"""Small, read-only checks against xrf-fgk-main(1).zip; NumPy backend only.
Run from the audited repository: PYTHONPATH=src python /path/to/this_script.py
"""
import numpy as np
from xrf_fgk import fit_tsne, fit_laplacian
from xrf_fgk.embeddings import _pairwise_sq_distances

print('1. Premature t-SNE convergence')
rng = np.random.default_rng(11)
X = np.vstack([rng.normal([0, 0], .05, (100, 2)),
               rng.normal([10, 0], .05, (100, 2))])
a = fit_tsne(X, perplexity=20, max_iter=1000)
b = fit_tsne(X, perplexity=20, max_iter=1000, tol=1e-15)
print('default:', a.n_iter, a.converged, a.initial_loss, a.final_loss)
print('tight tolerance diagnostic:', b.n_iter, b.converged, b.final_loss)
print('Tight tolerance is evidence of premature stopping, not the proposed production fix.')

print('\n2. Connected graph loses its first nontrivial direction')
rng = np.random.default_rng(42)
X = np.r_[rng.normal(0, .01, (10, 1)), rng.normal(3.5, .01, (10, 1))]
r = fit_laplacian(X, 1, bandwidth=.5)
d2 = _pairwise_sq_distances(X, np)
W = np.exp(-d2 / (2 * .5**2))
np.fill_diagonal(W, 0)
d = W.sum(axis=1)
L = np.eye(20) - W / np.sqrt(d[:, None] * d[None, :])
eig, vec = np.linalg.eigh(L)
print('All off-diagonal weights positive:', np.all(W[~np.eye(20, dtype=bool)] > 0))
print('First eigenvalues:', eig[:4], 'Returned:', r.eigenvalues)
print('Correct first direction group gap:', abs(vec[:10, 1].mean() - vec[10:, 1].mean()))
print('Returned direction group gap:', abs(r.coordinates[:10, 0].mean() - r.coordinates[10:, 0].mean()))

print('\n3. Original Gaussian-affinity regression remains scale dependent')
for scale in (1., 1e-9, 1e9):
    X = np.arange(6.)[:, None] * scale
    try:
        r = fit_tsne(X, perplexity=2., max_iter=10)
        print('scale:', scale, 'accepted, finite:', np.isfinite(r.coordinates).all())
    except (ValueError, FloatingPointError) as exc:
        print('scale:', scale, type(exc).__name__, str(exc))
