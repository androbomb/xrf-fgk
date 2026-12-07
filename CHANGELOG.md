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

### Audit remediation — release audit (2026-12-07)

- `fit_tsne` no longer reports premature convergence during the exaggeration phase: no
  early stopping while the P x 4 scale is active, baseline reset at the phase boundary,
  convergence checked in the normal phase only (n_iter 440 vs 2 on the audit fixture).
- `fit_tsne` affinity stabilization excludes the diagonal from the max BEFORE the shift
  (the six-point fixture now converges at all scales); the diagonal never enters the
  exponential.
- `fit_laplacian` counts connected components structurally (every positive edge counts)
  instead of dropping eigenvalues below an absolute threshold — a faint but non-zero
  informative direction is now kept (audit fixture: returned gap 0.4472 vs 6.6e-6).
- 3 new regression tests (52 total).

### Audit remediation (external audit, 2026-12-06)

- `fit_tsne` rewritten to the paper's symmetric convention: per-row Gaussian conditionals
  symmetrized into a joint P (sums to 1) matched to a Student-t joint Q by KL loss,
  gradient verified by finite differences; early exaggeration (P x 4 for the first 50
  iterations) and momentum (0.5 below iter 250, 0.8 at/above); per-row sigma search
  expanded outward with a final reachability check; final loss recomputed on the
  returned coordinates; default `learning_rate=50.0`.
- `fit_laplacian`: rejects empty graphs (all-zero heat-kernel weights), isolated nodes
  and degenerate inputs instead of clamping/continuing; the constant directions are
  dropped per connected component (not just the first), so disconnected graphs keep
  genuinely non-trivial directions.
- Embeddings warning budget now accounts for the three dense N x N float64 matrices
  (~24 bytes per pair, warn above ~8 GB); the t-SNE gradient uses an `A @ Y` matrix
  product instead of an (N, N, d) broadcast and reuses the pairwise-distance matrix.
- PCA `explained_variance`/`explained_variance_ratio` are explicitly documented as energy
  vs origin (`s^2/(N-1)`; fraction of total energy), NOT the sample variance of scores —
  with the legacy per-spectrum branch it is un-centered SVD energy.
- `save_analysis` metadata now records `normalize_channel`, `normalize_intensity` and
  `batch_size` (from `GKResult.batch_size`; `None` when full-batch).
- 49 tests pass (+8 new regression tests).

## Planned 0.1.0

First stable supported release after documented gates pass. This section is a target,
not a claim that the release exists.
