# Changelog

## 0.1.0.dev0 — unreleased

- Independent src-layout package and explicit PCA/GK numerical contracts.
- Correct squared objective, regularized covariance and stable zero-distance memberships.
- Feature-consistent PCA fit/transform; documented changes from historical notebook behavior.
- NumPy reference/default and optional JAX path, cube masks and NPZ/HDF5 export schema.
- Synthetic examples, notebook, focused tests and agent/release handoff.
- M1 verified in a local environment: JAX-CPU float64 and HDF5 tests, independent
  cross-checks (PCA sklearn full-SVD, GK multi-iteration reference), clean wheel/sdist
  build, clean-install test run, and an executed quickstart notebook. See docs/validation.md.
- New public embeddings: `fit_tsne` (full-batch, seeded init, finite-difference-verified
  gradient) and `fit_laplacian` (symmetric-normalized, deterministic) — fresh
  implementations, not ports of the buggy legacy code; both take
  `backend='numpy'|'jax'` (JAX float64, needs JAX_ENABLE_X64=1); 7 new tests, 34 pass.
- New `batch_size` on `fit_gk`/`analyze_cube`: pixel-chunked fit loop, X stays on the
  host, device memory traded against time; results not bit-identical to full-batch.
- New read-only `gpu_memory_report()` helper (effective `XLA_PYTHON_CLIENT_MEM_FRACTION`,
  devices, reservation stats) — read-only; the only global effect is the package-set
  default below.
- The package now sets `XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` at import time if unset
  (upstream default is 0.75) — an exported value always wins.
- GPU path verified on local CUDA 13: `jax[cuda13]` extra, float64 JAX ops on
  `CudaDevice(id=0)`, `analyze_cube` convergence on GPU, CPU↔GPU parity ~5.6e-15.
- New PCA scaling flags: `normalize_channel` (True, default = paper: per-channel
  standardize; False = legacy notebook convention: per-spectrum) and `normalize_intensity`
  (divide each raw spectrum by its total counts before scaling; discarded — inverse
  undefined). No other behavior changed; 40 tests pass.
- Real-data pass on all 8 areas + full mosaic (524x442x512, 222k masked pixels):
  CPU ~52 s vs GPU ~22 s total (PCA+GK); batching slower below ~10M pixels.
- Publication gates remain open; see docs/validation.md.

## Planned 0.1.0

First stable supported release after documented gates pass. This section is a target,
not a claim that the release exists.
