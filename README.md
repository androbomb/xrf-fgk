# xrf-fgk

PCA and regularized fuzzy Gustafson–Kessel clustering for MA-XRF datacubes.
A pixel is a spectrum. PCA reduces its spectral coordinates; GK assigns a degree of
membership to each cluster. The result is a set of spatial membership maps.

**License: MIT** (Copyright 2026 Alessandro Bombini). **Status: stable release, version `0.1.0`.**
NumPy, JAX-CPU/GPU (float64) and HDF5 paths pass local verification, including a real
CUDA 13 GPU run; publication gates passed (TestPyPI/PyPI 0.1.0, release v0.1.0).
Version `0.1.0` is published on TestPyPI and PyPI (2026-12-07) with GitHub release `v0.1.0`.
This package is not yet a validated reproduction of the accompanying paper.

## Start here

- Agent: read `AGENTS.md`, `operational_plan.md`, `scientific_notes.md`.
- External audits and replies (in-repo): `audit/audit_20261206/` and `audit/audit_20261207/`.
- API and exports: `docs/api.md`.
- App integration: `docs/viewer_integration.md`.
- Release gates: `docs/releasing.md`; local evidence: `docs/validation.md`.
- Paper/code differences: `docs/paper_traceability.md`.

## Install for development

Python 3.10+ is the declared target, not a fully tested compatibility matrix yet.
From the repository root, on Linux or WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

With uv, use `uv venv`, then `uv pip install -e .` and run commands with the activated
virtual environment. Windows PowerShell activation is `.venv\Scripts\Activate.ps1`.
NumPy is the only mandatory runtime dependency. There is no Dash dependency.

Optional features:

```bash
python -m pip install -e '.[notebook]'
python -m pip install -e '.[hdf5]'
python -m pip install -e '.[jax]'
python -m pip install -e '.[dev]'
```

The JAX extra does not promise a working GPU installation. Select the appropriate
JAX accelerator installation from https://docs.jax.dev/en/latest/installation.html
for your OS, GPU and driver. Configure `JAX_ENABLE_X64=1` **before** starting Python.
This draft requires float64 for the JAX path. At import time the package exports
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` if that variable is unset — it never overwrites a
value you exported yourself; if you exported it before import, your value wins (see the
GPU memory section below).
The selected backend never silently falls back to another one. CPU JAX is also valid.

GPU: install with `python -m pip install -e '.[gpu]'` (JAX on CUDA 13). This requires
an NVIDIA driver and CUDA-capable jaxlib; do not assume GPU availability. The package
never changes application-global precision and does not fall back silently. Test the GPU
backend on a small ROI before trusting larger maps.

A container is optional; the package does not require Docker or a web server.
A CPU development image can be built with `docker build -t xrf-fgk-dev .` and tested
with `docker run --rm xrf-fgk-dev`. This image is untested in the handoff environment.

## Python: analyze a datacube

```python
import numpy as np
from xrf_fgk import analyze_cube, save_analysis

# A simple synthetic example; replace with your validated H,W,D raw counts.
rng = np.random.default_rng(42)
cube = rng.poisson(20, size=(16, 20, 32))
energy = np.linspace(1, 20, 32)  # illustrative keV, not instrument calibration
result = analyze_cube(
    cube, n_components=3, n_clusters=4, m=2.3,
    energy=energy, seed=42, backend='numpy',
)
print(result.clustering.converged, result.clustering.n_iter)
maps = result.membership_maps  # H,W,K
labels = result.labels         # H,W; argmax display only
save_analysis(result, 'analysis.npz', metadata={'energy_unit': 'keV', 'source': 'synthetic'})
```

A warning is emitted if `max_iter` is reached. Inspect `converged` and
`membership_delta` before using results. A numerical failure raises an exception;
no partial model is returned. Duplicate spectra and singular covariance matrices
are handled using an explicit diagonal ridge, `reg_covar`.

PCA standardizes **each energy channel across pixels** by default (`normalize_channel=True`).
This follows the paper's stated preprocessing. Pass `normalize_channel=False` for the
legacy notebook convention — per-spectrum centre/scale across channels, which removes the
overall per-spectrum offset/scale (intensity information). For the raw-intensity-only
convention (each spectrum divided by its total counts before scaling) pass
`normalize_intensity=True` — intensity-normalized fits are not invertible, so
`inverse_transform` is undefined. Use `standardize=False` for feature-centred covariance
PCA (centering only, no scale). None of these conventions silently substitutes one for
the other; see docs/paper_traceability.md for details.

The package accepts numeric arrays, not instrument TXT/XML files. File parsing,
calibration, channel selection and upload validation stay in the viewer or upstream
reader. Counts and channel binning are never modified. The supplied energy vector
is copied as metadata, not used to shift or interpolate spectra.

## Embeddings: t-SNE and Laplacian Eigenmaps

```python
from xrf_fgk import fit_tsne, fit_laplacian

scores = ...  # (N, D) PCA scores or features
emb = fit_tsne(scores, n_components=2, perplexity=30.0, max_iter=1000, seed=42)
coords2d = emb.coordinates  # N, 2 float64; converged flag in emb.converged

lam = fit_laplacian(scores, n_components=2)
# lam.coordinates (N, 2); deterministic given input (eigh); sign/rotation arbitrary
```

Both take `backend='numpy'` (default) or `backend='jax'` (float64; requires
`JAX_ENABLE_X64=1`) — the initial coordinates come from a host NumPy RNG, so a fixed
seed gives the same start on any backend; t-SNE dynamics are chaotic, so low-order
float differences amplify and coordinates are not bit-identical across backends.
Both are fresh implementations from textbook definitions — not ported from
the legacy (audit-flagged) references. t-SNE is full-batch and O(N^2) in memory
(not batched); neither method is batched — the N x N distance matrix is intrinsic. Both emit a
RuntimeWarning when the three dense N x N float64 matrices would exceed ~8 GB (N > ~18k); a
seeded subsample (~10k-20k points) is the recommended pattern for large sets. t-SNE follows
the paper (van der Maaten & Hinton 2008): per-row Gaussian conditionals symmetrized into
a joint P, KL against the Student-t joint Q, early exaggeration and momentum;
`TsneResult.final_loss` is the plain KL recomputed on the returned coordinates.
PCA, GK, t-SNE and Laplacian are deterministic for a fixed seed except where noted:
`fit_pca` and `fit_laplacian` are fully deterministic (no stochastic init); `fit_gk`
and `fit_tsne` take a `seed`. `fit_laplacian` does not take a seed because it is
deterministic.

## GPU memory: preallocation and batching

JAX preallocates a configurable fraction of GPU memory for XLA (upstream default
0.75, ~75% of VRAM, held for the process lifetime). **This package sets
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` at import time if it is unset** — a chosen 0.3 so
the viewer and other processes can share the card. If you export the variable yourself
before importing the package, your value wins. Note the variable only takes effect
before jax's first device access; the package's import-time default is inert if jax was
already initialized. Call `gpu_memory_report()` (read-only) to see the effective
fraction and current reservation.

For much larger selected-pixel sets, pass `batch_size=<rows>` to `fit_gk`/`analyze_cube`
to chunk the GK fit loop — X stays on the host and each chunk is moved to the backend
per pass, trading time for lower device memory. PCA is not batched (single-shot SVD).
Results are not bit-identical to the full-batch fit (summation order differs).
**Batching pays off only beyond ~10M selected pixels**: on a 222k-pixel mosaic the
per-chunk host->device transfer dominates and the batched jax loop is ~10x slower than
full-batch (106.8 s vs 10.2 s). Measure before defaulting to batched.

## Loading real data

The package does not parse raw or HDF5 files. For real datacubes use the upstream
reader — by default the sibling `chnet-xrf-raw-data-converter` (import `xrfraw`,
supports OME-TIFF/HDF5/NPZ/FITS/raw counts) — and pass its `img` (H,W,D), `mask`
and optional `energy` to `analyze_cube`. See `examples/load_sample_data.py` for the
loading pattern (deliberate exclusion of all-zero spectra, non-synthetic data,
provenance recording). The converter stays the owner of parsing, calibration and
orientation; the library receives a validated H,W,D cube and nothing else.

## Matrix API and applying fitted models

Public API: `fit_pca`, `fit_gk`, `memberships_from_squared_distances`, `analyze_cube`,
`save_analysis`, `fit_tsne`, `fit_laplacian` (see docs/api.md).

```python
from xrf_fgk import fit_pca, fit_gk

X = cube.reshape(-1, cube.shape[-1])
pca = fit_pca(X, n_components=3)
model = fit_gk(pca.scores, n_clusters=4, m=2.3, seed=42)
new_scores = pca.transform(X[:10])
new_memberships = model.predict_memberships(new_scores)
reconstruction = pca.inverse_transform(pca.scores)
```

Reconstruction is approximate when components are discarded. It is an analysis
product, never replacement raw data. New spectra must have the same energy/channel
ordering and compatible acquisition/preprocessing as the fitted spectra.

## Masks, missing pixels and orientation

Pass a boolean `(H,W)` `mask`, where `True` includes a pixel. At least two pixels must
remain, with enough samples/features for the requested PCA and clusters.
Selected spectra must be finite, nonnegative and not all-zero. Excluded spectra may
contain missing values. The package does not silently mask invalid data.

Output membership maps use `NaN` for excluded pixels; labels use `-1`.
Pixel order is NumPy C order, with **no flip or transpose**. Apply any viewer display
orientation to the display layer only, consistently for raw and analysis maps.

## Exports and provenance

`save_analysis(result, 'analysis.npz')` works with NumPy alone.
`save_analysis(result, 'analysis.h5')` or `.hdf5` requires the HDF5 extra.
Exports include memberships, mask, labels, PCA transform and scores, fitted GK
matrices, objective history, optional energy, parameters and JSON metadata.
Existing destinations are refused. Use a new filename for each experiment.

Read NPZ safely with `np.load(path, allow_pickle=False)`. HDF5 arrays are datasets;
its JSON metadata is the root `metadata_json` attribute. See `docs/api.md` for the
schema. Neither format includes raw counts or a complete original input-file hash
automatically: supply source identity, calibration, energy unit, ROI and channel
selection in `metadata`. Custom initial memberships also need their own provenance.
Interrupted exports can leave an incomplete new file; successful return is the
completion signal. Atomic export is a follow-up if the viewer needs durable writes.

## Notebook and examples

```bash
python examples/synthetic_cube.py
jupyter lab examples/quickstart.ipynb
```

The script creates `synthetic_analysis.npz`; move it before rerunning.
The notebook creates synthetic spectra, runs PCA+GK, plots maps and demonstrates a
temporary NPZ export. It has no embedded private data or historical execution output.
A viewer worker example is in `examples/viewer_worker.py`.

## Limits and scientific interpretation

- Membership degrees are not calibrated probabilities, pigment fractions, or depth.
- `K`, PCA dimension, scaling and ridge affect the answer; no automatic best-K claim.
- GK is nonconvex. Compare seeds, align cluster labels, and inspect stability.
- FastICA, CLAHE and the old validity scores are not public APIs in this version
  (concrete bugs; see the audit). t-SNE and Laplacian Eigenmaps are public — they are
  fresh implementations with tests, not ports of the legacy code (see docs/api.md).
- Dense thin-SVD PCA still copies and holds the selected spectra in memory. Start with
  a small ROI. There is no streaming or chunked full-cube fitting, cancellation or
  progress callback yet. Large-map costs are measured on a 222k-pixel mosaic
  (docs/validation.md): CPU ~52 s vs GPU ~22 s total (PCA+GK); ~1M-pixel sets are
  expected to be ~1–2 min GPU-full-batch — measure, do not infer.
- The JAX step is JIT-compiled, but the iteration loop synchronizes with the host for
  convergence checks. Results are NumPy arrays. GPU acceleration must be benchmarked,
  not inferred from the backend name.

## Repository and contribution scope

`src/xrf_fgk` contains the installable library. `tests` holds numerical regression
checks; `examples` has runnable usage; `docs` holds contracts and release evidence.
The handoff ZIP also has a gitignored `reference` folder with the supplied materials
and their checksums. It is excluded from built distributions. No raw research datasets
were supplied. Keep manuscript and legacy notebooks private until rights are cleared.

The license is MIT (`LICENSE`, copyright the author) and the package metadata is
`author = Alessandro Bombini`, repository `https://github.com/androbomb/xrf-fgk`.
Owner decisions (package name and metadata) are confirmed; remaining publication gate:
coauthor/reused-code attribution confirmation and the external audit (see to_do.md).
The name `xrf-fgk` is published on both PyPI and TestPyPI (verified live 2026-12-07,
release `v0.1.0`); it is registered.
