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
- [ ] M3: agree map-size/resource budget and measure dense PCA/GK; validate GPU separately.
- [ ] M4: build/inspect wheel and sdist, clean-wheel test, compatibility matrix, clean-kernel notebook.
- [x] Owner/license (this round): MIT LICENSE added (copied from the author's other
  public repos); CITATION.cff added (Alessandro Bombini; version 0.1.0.dev0);
  pyproject metadata (license/authors/repository URLs) updated. Remaining: confirm
  coauthor permissions / reused-code attribution before publishing; author metadata
  not verified against official channels. PENDING git repo: xrf-fgk is NOT version-controlled.
- [ ] Git: repository is NOT initialized (no commits, no remote — see below); needs
  `git init` + a remote if/when public-facing work starts.
- [ ] M5 when viewer source is available: worker/accordion integration and session tests.
- [ ] M6: prepare rc artifacts and evidence, request explicit upload approval, test index install,
      then prepare the first stable 0.1.0 release for review.
