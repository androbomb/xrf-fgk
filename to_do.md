# Open work

- [x] M1 (local): JAX CPU float64 and HDF5 tests executed; independent PCA/GK checks
  extended; clean wheel/sdist build, clean-install tests and executed notebook.
- [x] Embeddings + GPU (this round, local): public `fit_tsne`/`fit_laplacian`
  (fresh implementations, gradient finite-difference verified, 34 tests pass);
  CUDA 13 GPU verification via `jax[cuda13]` (float64 ops on CudaDevice, analyze_cube
  converges, CPU↔GPU parity ~5.6e-15); JAX backend on embeddings (chaotic dynamics,
  documented); `batch_size` on the GK fit loop (X on host, device memory traded for
  time); read-only `gpu_memory_report()` helper.
- [x] M2 (local, area8 sample data, this host): real-data pipeline runs — numpy vs
  jax-batched membership parity 7e-14, identical objective/variance, both honestly
  unconverged at 200 iter; embeddings verified on an 800-pixel seeded PCA-score
  subsample (full 34k set not embeddable). Still needed: resolve the paper/notebook
  preprocessing discrepancy (t-SNE/Laplacian on the FULL masked real data not
  possible by design; GPU bench on large maps not done — only this host, only one ROI).
- [x] M3 (local, mosaic 524x442x512, 222,853 masked pixels): cost/time estimate measured —
  CPU full-batch ~52 s (PCA 19.5 + GK 32.6), GPU full-batch ~22 s (PCA 11.4 + GK 10.2);
  batching SLOWER here (106.8 s); not converged at 200 iter; host memory is the real
  blocker for >10M pixels. No GPU-specific validation beyond this host.
- [x] M4 (local, 2026-12-06): build/twine pass; metadata verified (license/authors/
  URLs); clean wheel installed in a fresh 3.12 venv; 40 tests pass there
  (skipped=3 — JAX absent); ad-hoc ipykernel kernelspec created in the fresh venv;
  quickstart notebook executed end-to-end with that kernel (converged True, 37 iter).
  CI green. Still needed: 3.10/3.11 matrix leg (local 3.12 only).
- [x] External audit remediation (local, 2026-12-07): 7 findings closed — t-SNE
  numerics/objective (paper-faithful symmetrized joint, FD-verified gradient, early
  exaggeration + momentum, final_loss recomputed), Laplacian empty-graph/isolated-node
  rejection + per-component constant-direction drop, PCA energy/fraction labeling,
  export metadata (normalize_channel/normalize_intensity/batch_size), warning budget for
  the 3 dense matrices, A @ Y matrix-product gradient + reused distances. 49 tests
  pass (+8 regression tests). Commit 6cdc8ff pushed. Audit re-verification pending
  (external auditor); publish NOT authorized.
- [x] Owner (confirmed 2026-12-06): package name `xrf-fgk` — free on PyPI AND
  testPyPI (both verified 404) — package metadata OK (MIT, Alessandro Bombini,
  repository URLs), no co-author. License/authorship metadata: MIT LICENSE,
  CITATION.cff (0.1.0.dev0), pyproject metadata updated. Remaining publication
  gate: coauthor/reused-code attribution confirmation + external code audit
  before any publish. Git: initialized and pushed (remote via SSH, synced).
- [ ] M5 when viewer source is available: worker/accordion integration and session tests.
- [ ] M6: prepare rc artifacts and evidence, request explicit upload approval, test index install,
      then prepare the first stable 0.1.0 release for review.
