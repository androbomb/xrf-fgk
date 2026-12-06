# Validation record — 2026-12-05

## Environment

Python 3.12.16; NumPy 2.3.5; scikit-learn 1.8.0 available for an independent spot check.
CPU affinity exposed 9 CPUs; small checks used OPENBLAS_NUM_THREADS=1 and
OMP_NUM_THREADS=1. No substantial real-data or GPU job was run. Standard cgroup limit
files were unavailable; no claim about full-map RAM capacity follows from these checks.

JAX, h5py, pytest, build and hatchling were unavailable. One dependency installation
attempt failed with “Could not find a version that satisfies the requirement pytest
(from versions: none)”. Do not interpret that environment/index failure as package
incompatibility. No repeated installation workaround was attempted.

## Executed

From the parent workspace, equivalent to setting PYTHONPATH=src inside the repository:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

**17 tests discovered: 15 passed, 2 skipped.** Skips: HDF5 roundtrip (h5py absent),
NumPy/JAX parity (JAX absent). Last execution completed in 0.046 seconds in this
small synthetic environment; this is test-run timing, not a package performance claim.
Tests were rerun once after adding export provenance fields; no package test failed.

Validated contracts:
- Feature-centred/scaled PCA, constant channels, transform/inverse, covariance eigenvalues.
- Invalid parameters/data, component constraints, empty initial cluster.
- Independent one-step GK update, exact-zero membership ties and m close to one.
- Squared objective consistency, fit/predict agreement and unit metric determinant.
- Duplicate/collinear spectra, deterministic seeds, cluster-label permutations.
- Convergence flag, warning on max_iter exhaustion, unchanged input arrays.
- Non-square spatial mask mapping, invalid selected spectra and energy validation.
- NPZ roundtrip without pickle, metadata, refusal to overwrite and pre-write JSON validation.

Additional checks executed:

1. `examples/synthetic_cube.py` in a temporary working directory with source-path import:
   exit 0, output NPZ created, convergence true in 25 iterations (default m=2).
2. All 5 code cells in `examples/quickstart.ipynb` executed sequentially in one fresh
   Python process with MPLBACKEND=Agg. Plots constructed, counts preserved, export
   roundtrip passed; convergence true in 37 iterations (m=2.3), final membership delta
   7.21947201853812e-07. This was not a Jupyter-kernel/nbclient execution. No historical
   notebook or private data was executed.
3. Independent PCA spot check: seed-4 Gaussian 30x6 matrix, column multipliers 1..6,
   standardized columns, four components. Explained variances matched sklearn's
   full-SVD PCA at rtol=1e-12; retained subspace projectors matched at atol=1e-12.
   The one-off check initially used a misspelled sklearn attribute (missing trailing
   underscore); correcting the harness made it pass, with no package change.
4. Python source/test/example syntax compiled in memory. pyproject parsed with tomllib.

Independent comparison reproduction (scikit-learn is a validation tool, not a runtime dependency):

```python
import numpy as np
from sklearn.decomposition import PCA
from xrf_fgk import fit_pca
X = np.random.default_rng(4).normal(size=(30, 6)) * np.arange(1, 7)
a = fit_pca(X, 4)
b = PCA(n_components=4, svd_solver='full').fit((X-X.mean(0))/X.std(0))
np.testing.assert_allclose(a.explained_variance, b.explained_variance_, rtol=1e-12)
np.testing.assert_allclose(a.components.T @ a.components,
                           b.components_.T @ b.components_, atol=1e-12)
```

## Not executed / not established

- JAX CPU or GPU, JIT compilation, backend numerical parity, accelerator performance.
  (Updated 2026-12-06: JAX CPU float64 parity executed and passed; GPU still not executed.
  See the M1 section below.)
- HDF5 code path (was not passed). Updated 2026-12-06: executed and passed.
- Wheel/sdist build, twine check, clean installed-package tests. Updated 2026-12-06:
  executed and passed; TestPyPI/PyPI installation still not executed.
- GitHub Actions, Docker build/run, WSL/Windows tests, Python versions other than 3.12.
- Notebook execution through a real Jupyter kernel. Updated 2026-12-06: executed via
  nbconvert; nbformat schema validator still not run.
- Large-map memory/time benchmarks, multi-session viewer integration, cancellation.
- Legacy notebooks end-to-end, real artwork datasets or paper-figure reproduction.

Do not convert this record into green release badges without executing the relevant gates.
The included implementation and CI are a continuation-ready draft, not a published stable package.

## M1 continuation verification — 2026-12-06 (local environment)

Environment: Python 3.12.16 (uv venv); numpy 2.5.5; jax 0.12.1 + jaxlib 0.12.1 (CPU;
no CUDA jaxlib installed — an NVIDIA GPU is present on this host but could not be
validated); h5py 3.16.0; scikit-learn 1.9.1 (validation-only, not a runtime dep);
build 1.6.1; twine 7.0.0; nbclient/ipykernel for the clean-kernel notebook check.
No full-map or GPU run was performed.

Commands and results:

- `uv venv .venv && uv pip install -e .` — installed (numpy 2.5.5).
- `.venv/bin/python -m unittest discover -s tests -v` — 17 tests, 15 pass, 2 skipped
  (JAX/HDF5 extras absent).
- `uv pip install jax h5py scikit-learn build` then
  `JAX_ENABLE_X64=1 .venv/bin/python -m unittest discover -s tests` — 21 tests, all pass
  (incl. HDF5 roundtrip and CPU JAX float64 parity; GPU parity NOT run).
- Independent PCA cross-check (sklearn 1.9.1 full-SVD PCA on identical scaling):
  explained variances match at rtol < 1e-15, projectors at atol < 1e-15, subspace
  alignment 1.0 (30x6 Gaussian data, column multipliers 1..6, 4 components).
- Independent multi-iteration GK reference (5 iterations, anisotropic fixture,
  m=2.0 and m=1.5): memberships/centers/history match the package at ~1e-15.
  Rank-deficient and m near 1 (1.00001) fixtures also match. New tests added to
  tests/test_core.py (IndependentReferenceTests).
- Deterministic anisotropic mixture (seeds 0,1,2): all converge with finite
  objectives. Seeds 1 and 2 reach the same optimum (matched memberships ~1e-4,
  objective diff 2.4e-10). Seed 0 lands in a different local optimum (objective
  189.474 vs 174.553; matched correlation ~0.63). Convergence does not imply a
  shared optimum; objectives must be compared.
- `python -m build` — wheel + sdist built; `twine check dist/*` PASSED.
- sdist rebuilt into a fresh directory; wheel installed into a clean venv outside
  the source tree; copied tests run with PYTHONPATH unset — 21 tests pass, 2
  skipped (JAX/HDF5 extras deliberately absent from the clean venv).
- `jupyter nbconvert --to notebook --execute` (real kernel, MPLBACKEND=Agg,
  PYTHONPATH unset, installed wheel) — quickstart.ipynb executed; converged in 37
  iterations, delta 7.22e-07, export roundtrip passed.
- `examples/synthetic_cube.py` run in a temp dir — exit 0, NPZ created, converged in 25 iterations.
- HDF5 export executed (dataset list and schema_version 1 verified).

Not established: real-data reproduction, multi-session viewer integration,
large-map memory/time benchmarks.

## M2b — batching and JAX embeddings — 2026-12-06 (local environment)
- `batch_size` on the GK fit loop: 50k-row synthetic fixture, numpy-full vs batched-numpy
  vs batched-jax all agree to ~3e-14 (U) and 0.0 (final objective); small fixture
  (120 rows) matches to 2e-15. `analyze_cube(..., batch_size=...)` passes it through.
- Embeddings now take `backend='jax'`: t-SNE initial loss identical (327.8299219626 both
  backends over 3 iterations, trajectories match to 1e-12 for the first ~5 iterations);
  the dynamics are chaotic, so coordinates are not bit-identical across backends after
  ~15 iterations (loss trajectory diverges by ~5 absolute between 18-23 iters).
  Laplacian: identical eigenvalues; eigenbasis sign differs → max diff 2.3e-12 after
  sign canonicalization.
- `gpu_memory_report()` verified on this host: reports effective fraction (env UNSET
  → upstream 0.75 / 0.3 with the package default set at import), device `NVIDIA GeForce
  RTX 5070 Ti` (cuda:0), and reservation stats (limit 5114632192 bytes with the package
  default set; 0 bytes after import).
- Measured pre-allocation effect (16 GiB card): upstream default 0.75 → ~11.9 GiB
  reserved at first allocation; `XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` → ~4.9 GiB limit
  reported by XLA. The package now sets 0.3 at import time if the variable is unset —
  an exported value always wins. Note the package's import-time default is inert if jax
  was already initialized before the package was imported.

## M2 — embeddings and GPU verification — 2026-12-06 (local environment)
- GPU verification: `jax[cuda13]` installed (jax/jaxlib 0.12.1). `jax.devices()` →
  `CudaDevice(id=0)`; JAX backend ops (matmul) execute on cuda:0 in float32; with
  `JAX_ENABLE_X64=1`, `analyze_cube(..., backend='jax')` converges on GPU (74 iter,
  converged=True) with membership maps shape (H,W,K) float64.
- CPU/GPU parity on synthetic data (6x8x16 cube, 2 components, 3 clusters, m=2.0, seed=42):
  NumPy vs JAX-GPU max |U| diff = 5.55e-15; both runs converged in 74 iterations.
- New fresh t-SNE and Laplacian Eigenmaps (NumPy float64):
  - gradient of t-SNE's KL objective derived explicitly (not the textbook formula, which
    does not match the asymmetric-P, row-normalized loss); verified against central finite
    differences to ~1e-10.
  - 28 tests pass (21 prior + 7 new): cluster separation (t-SNE and Laplacian),
    determinism given seed, seeds differ, finite-difference gradient check, invalid-input
    rejection, convergence accounting.
  - t-SNE on 100 well-separated 2D points (2 components, perplexity 25, 500 iters): loss
    decreased 598→490; honest unconverged flag at 500 iter (not forced).
  - GPU remains unbenchmarked for t-SNE/Laplacian (NumPy-only methods, backend='numpy').


## Real data (area8, Ragazzo-triste 38-80 512) — 2026-12-06 (this host, CUDA 13)
- Input: `sample_data/ragazzo_triste_512/Ragazzo-triste_area8_bassodx_38-80_512.h5`
  (gitignored local sample data) — 138x248x512, 34,223 acquired pixels, 11 all-zero
  spectra excluded (raw data unchanged). Masked X: 34,212 pixels.
- numpy full-batch + backend='jax' batch_size=8000: same PCA variance ratios
  ([0.19364, 0.01912, 0.01814]), identical final objective (130663.616489), membership
  max |diff| 6.9e-14, both unconverged at max_iter=200 (identical honest outcome).
  Wall-clock: numpy full-batch 5.9s vs jax batched 51.8s (batching buys bounded device
  memory at higher wall-clock; on this hardware numpy full-batch is faster).
- Effective JAX preallocation with the package default (0.3): XLA reports a
  5,129,633,792-byte (~4.8 GiB) limit.
- Embeddings: full 34,212-pixel set is NOT embeddable (N x N memory); an 800-pixel
  seeded sub-sample of the PCA scores was run for both backends: t-SNE max_iter=300,
  conv=False, loss 7973->6020 (numpy) / 7974->6024 (jax), Laplacian eigenvalues
  identical across backends ([0.0019, 0.0776]). Honest: no convergence claims.
- `gpu_memory_report()` reports `limit_bytes` correctly; `bytes_reserved`/`peak`
  came back None here (XLA does not expose them reliably in this build) — only
  `limit_bytes` is meaningful on this host.

## Cost/time estimate — mosaic 524x442x512 (ome.tiff) — 2026-12-06
- Input: `sample_data/mosaic_ragazzo_triste_512.ome.tif` (gitignored) — 524x442x512,
  222,919 acquired pixels, 66 all-zero excluded (222,853 analyzed), uint32.
- Measured (this host, CUDA 13, float64):
  - PCA numpy host: 19.5 s | PCA jax (GPU SVD): 11.4 s
  - GK full-batch numpy: 32.6 s | GK full-batch jax: 10.2 s
  - GK jax batched (batch_size=20000): 106.8 s — **batching is SLOWER on this size**
    (per-chunk host->device transfer dominates; it is a memory lever for much larger
    sets, not a speed lever)
  - membership parity (numpy vs jax full-batch): max |diff| 4.36e-14, mean 6.0e-15;
    objective |diff| 1.16e-10; both paths not converged at 200 iter (honest)
  - jax on CPU vs jax on GPU (this pass, 2026-12-06): PCA jax-CPU 22.2 s vs jax-CUDA
    4.1 s; GK jax-CPU 27.5 s vs jax-CUDA 8.8 s; final objective identical (994097.30,
    both paths not converged at 200 iter). jax-CPU ≈ numpy host (~52 s vs ~52 s total);
    jax-CUDA ~13 s total.
  - embeddings on 1000-pixel seeded subsample: t-SNE numpy 20.6 s vs jax 15.1 s
    (loss 10413.3->7841.2 / 10413.3->7850.3); Laplacian eigenvalues identical across
    backends. Full set not embeddable by design (N x N).
  - Effective GPU preallocation (0.3 default): limit 5,129,633,792 B (~4.8 GiB);
    bytes_reserved/peak unavailable (XLA does not expose them in this build).
- Estimate at mosaic scale: CPU ~52 s, GPU full-batch ~22 s total (PCA+GK). Batching:
  skip below ~10M pixels; use full-batch jax. Host memory is the real blocker past that
  (Z = N x D x 8 B on the PCA side; SVD dominates) — a full 1M-pixel set = ~4 GB for
  Z, fits host RAM; PCA+GK at that scale ~1-2 min GPU full-batch.

## Real data — full sample set (areas 1-8) — 2026-12-06 (this host)
- Input: `sample_data/ragazzo_triste_512/*.h5` (gitignored local sample data) — all
  eight areas run with the same settings (3 PCs, 4 clusters, m=2.3, seed=0, max_iter=200,
  numpy full-batch):
  - area1 (140x280): 39,199 acquired, 10 all-zero excluded, var [0.218,0.022,0.015], converged @95
  - area2 (142x178): 25,275, 5 excluded, [0.197,0.029,0.014], converged @62
  - area3 (147x288): 42,335, 15 excluded, [0.184,0.021,0.010], converged @106
  - area4 (145x215): 31,174, 17 excluded, [0.162,0.026,0.013], converged @82
  - area5 (149x285): 42,464, 21 excluded, [0.177,0.026,0.012], converged @82
  - area6 (149x195): 29,054, 6 excluded, [0.164,0.024,0.014], NOT converged @200
  - area7 (138x195): 26,909, 14 excluded, [0.198,0.023,0.020], converged @100
  - area8 (138x248): 34,223, 11 excluded, [0.194,0.019,0.018], NOT converged @200
- PCA runs in 1-2.5s per area on the CPU path; GK converges in 60-106 iterations on six
  of eight areas; area6/area8 honestly do not converge at 200 iterations (same as the
  earlier single-area check). Raw counts and masks preserved; all-zero spectra excluded
  deliberately and reported.
