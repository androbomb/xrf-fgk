# API and data contract

The public API is exported by `xrf_fgk`. Pre-1.0 APIs may change between minor versions.
All numerical results are host NumPy float64 arrays. Dataclasses are frozen containers,
but their arrays remain mutable: callers must not edit fitted arrays in place.

| Entry point | Input | Output |
| --- | --- | --- |
| `fit_pca(X, n_components=5, standardize=True, backend='numpy', normalize_channel=True, normalize_intensity=False)` | finite real N,D, N>=2 | `PCAResult` |
| `fit_gk(X, n_clusters, ...)` | finite real N,P; 2<=K<=N | `GKResult` |
| `memberships_from_squared_distances(d2, m=2)` | finite nonnegative N,K | normalized N,K memberships |
| `analyze_cube(cube, ...)` | nonnegative H,W,D; optional boolean mask and energy | `AnalysisResult` |
| `gpu_memory_report()` | no args; reads process environment | dict (read-only) |
| `fit_tsne(X, ...)` | finite real N,D; 4<=N, 2<=d<=... | `TsneResult` |
| `fit_laplacian(X, ...)` | finite real N,D; N>=3 | `LaplacianResult` |
| `save_analysis(result, path, metadata=None)` | result; fresh .npz/.h5/.hdf5 path | written `Path` |

GK keywords: `m=2`, `max_iter=200`, `tol=1e-6`, `reg_covar=1e-6`, `seed=0`,
`backend='numpy'`, `initial_memberships=None`, `batch_size=None`. The cube adapter
exposes all except custom memberships, plus the PCA scaling flags `normalize_channel`
(paper default True) and `normalize_intensity` (False). No mutable global state or
fitting on import.

`batch_size` (int | None): chunk the pixel axis of the fit loop; X stays on the host,
each chunk is moved to the backend per pass. Trades time for lower device memory;
not bit-identical to the full-batch fit. Use batching only for much larger sets
(>~10M selected pixels) — below that, per-chunk host->device transfer dominates and it
is slower (measured: ~107 s batched vs ~10 s full-batch jax on a 222k-pixel mosaic).
PCA is not batched. `gpu_memory_report()`
returns a read-only dict: effective `XLA_PYTHON_CLIENT_MEM_FRACTION` (package default
0.3, upstream default 0.75; `fraction_env_set` flag), GPU devices,
memory-limit/reserved/used/peak bytes from the device stats and an optional note. It
never changes configuration; the package sets the default (0.3) at import time if the
variable is unset and never overrides an exported value.

Embeddings (O(N^2) in memory; both warn with RuntimeWarning when the three dense
N x N float64 matrices exceed ~8 GB, N > ~18k; neither is batched — the N x N
distance matrix is intrinsic):

- `fit_tsne(X, n_components=2, perplexity=30.0, learning_rate=50.0, max_iter=1000,
  tol=1e-4, seed=0, backend='numpy')` — `n_components`: embedding dimension (1+);
  `perplexity`: in (1, N-1); `learning_rate`: positive; `max_iter`: positive integer;
  `tol`: positive objective-change threshold; `seed`: nonnegative integer RNG seed
  used only for the initial coordinates (host NumPy RNG, identical on any backend);
  `backend`: 'numpy' or 'jax' (float64; needs `JAX_ENABLE_X64=1`).
  Per paper (van der Maaten & Hinton 2008): per-row Gaussian conditionals with adaptive
  sigma, symmetrized into a joint P (sums to 1), matched to a Student-t joint Q by KL
  loss; early exaggeration (P x 4 for the first 50 iterations) and momentum
  (0.5 below iteration 250, 0.8 at/above). Returns
  `TsneResult(coordinates, n_iter, converged, initial_loss, final_loss)`;
  `initial_loss` is the plain KL objective at the start, `final_loss` is the plain KL
  recomputed on the returned coordinates, `converged=True` means the objective change
  fell below `tol` in the normal phase (convergence is only checked once the exaggeration
  phase ends). Not batched. JAX dynamics are chaotic: same seed/coordinates at start,
  low-order float differences amplify through iterations, so coordinates are not
  bit-identical across backends.
- `fit_laplacian(X, n_components=2, bandwidth=None, backend='numpy')` — `bandwidth`:
  heat-kernel sigma; when absent, the median pairwise distance is used; `backend`:
  'numpy' or 'jax' (float64; needs `JAX_ENABLE_X64=1`). No seed (deterministic
  eigh). Returns `LaplacianResult(coordinates, eigenvalues)`; the constant directions
  per connected component (one per component, counted structurally from the graph — a
  faint but non-zero edge keeps a graph connected) are dropped. Coordinate sign/rotation
  is arbitrary and not comparable across runs or backends.

Determinism policy: `fit_pca` (thin SVD) and `fit_laplacian` (eigh) are deterministic
for a fixed input — no seed parameter is needed and none is accepted. `fit_gk` and
`fit_tsne` take a `seed` (initial weights / initial coordinates). A non-finite objective or coordinates
raise `FloatingPointError`; graph/degenerate inputs raise `ValueError`; both embeddings
warn with RuntimeWarning when the dense N x N float64 matrices exceed ~8 GB. PCA is the
exception: a JAX backend can change floats by ulps.

Constraints: `m>1`, positive finite tolerance and ridge, positive integer iterations,
nonnegative integer seed. Initial U must be nonnegative N,K with row sum one and no
zero-weight cluster. The seeded default is soft uniform weights in [.1,1), normalized
by row; the seed is used only when custom U is absent. Extreme fuzzifiers can underflow
cluster mass and produce an explicit failure instead of silently reinitializing.

PCA components are P,D; score transform is `((X-mean)/scale) @ components.T` (channel
mode). The minimum sample requirement makes `P <= min(N-1,D)`. Constant channels get
scale 1; a wholly constant selected matrix is rejected. Zero-variance retained directions
can still occur when rank is smaller than P; use explained variance to select P.

Scaling conventions (`normalize_channel`, `normalize_intensity`):
- `normalize_channel=True` (default): per-channel centre + per-channel/per-row std across
  pixels (paper method; `transform` re-applies the fitted mean/scale; `inverse_transform`
  is defined).
- `normalize_channel=False` (legacy notebooks): per-spectrum centre + per-row std
  across channels — removes each spectrum's overall offset/scale; `transform` re-applies
  the per-row self-scaling to the new input; `inverse_transform` is undefined.
- `normalize_intensity=True`: each raw spectrum is divided by its total counts before the
  scaling above; the scale is discarded, so `inverse_transform` is undefined.
Note: neither convention nor intensity normalization reproduces the legacy notebook's
raw-data projection; the notebook's raw-projection inconsistency is documented in
docs/paper_traceability.md and is not implemented.

`GKResult.covariances` stores F plus ridge I, and `metrics` stores determinant-normalized
inverse covariance. Covariance is weighted with U**m. Ridge units are squared units of
PCA scores; this is a numerical extension of unregularized GK, not a physical prior.
`objective_history[t]` is sum(U_new**m * d2) for the centers/metric of iteration t.
It is not the Euclidean score or an across-K model selection criterion.

Convergence is maximum absolute change in U <= tol. The returned centers are computed
from the preceding U, and returned U is the exact membership update for those centers.
`predict_memberships(training_X)` therefore agrees with returned U. For an unconverged
fit, do not claim centers are stationary weighted means of returned U. A converged
fit has only membership-change evidence; stronger fixed-point and objective diagnostics
are in the release plan.

## Export schema 1

NPZ keys and HDF5 dataset names are identical for arrays:

| Key | Shape / meaning |
| --- | --- |
| `membership_maps`, `labels`, `mask` | H,W,K float; H,W int; H,W bool |
| `centers`, `covariances`, `metrics` | K,P; K,P,P; K,P,P |
| `objective_history` | number of completed iterations |
| `pca_mean`, `pca_scale`, `pca_components` | D; D; P,D |
| `pca_scores` | selected pixels,P in boolean-index C order |
| `explained_variance`, `explained_variance_ratio` | P |
| `energy` | optional D; no implicit units |

`metadata_json`: NPZ scalar Unicode string; HDF5 root attribute. Fields:
`schema_version`, `package_version`, `backend`, `dtype`, `seed`, `m`, `reg_covar`,
`standardize`, `normalize_channel`, `normalize_intensity`, `batch_size`,
`tol`, `max_iter`, `initialization`, `n_iter`, `converged`,
`membership_delta`, and nested `user` object. Caller metadata cannot overwrite fields.

PCA arrays in the export: `pca_mean`/`pca_scale` are channel-wise descriptors of the
scaling. With `normalize_channel=True` (default, paper) they reconstruct the transform
(via `PCAResult`); with the legacy `normalize_channel=False` per-spectrum branch they
describe the storage only — the per-spectrum offset/scale is applied per row at fit
time and is not recoverable from the export, so the scores are not re-fittable.
`explained_variance` is the energy of each component vs the origin (s^2/(N-1)); with
the legacy per-spectrum branch it is un-centered SVD energy, NOT the sample variance
of the scores (each row is forced to zero mean). Label it as energy, not as variance.
NaN JSON values and non-JSON objects are rejected before creating a file.

This is an analysis export, not arbitrary estimator deserialization. No pickle or
object arrays. No load-model API is promised. Future readers must check schema version,
array shapes and finite values on selected pixels before accepting external files.

## Errors

Invalid input: `ValueError`. Missing optional library: `ImportError`.
Non-finite or degenerate GK computations: `FloatingPointError`.
Iteration exhaustion: `RuntimeWarning` with `converged=False` in a usable diagnostic result.
Existing output: `FileExistsError` (or HDF5 `OSError`). Parent directories must exist.
JAX disabled x64: `ValueError`; the library never changes application-global precision.
