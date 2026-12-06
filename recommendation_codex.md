# Fix disposition and next implementation steps

## Implemented in this draft

- Findings 1–2: one feature-centred PCA fit/transform/inverse API, tested on known matrices.
  This is a deliberate scientific behavior change, not a proof of paper reproduction.
- Findings 3–5: regularized GK, stable membership updates, correct squared objective,
  explicit parameter checks, deterministic soft initialization and convergence state.
- Findings 10 and 13, primary path: no N,N pairwise allocations; one backend-neutral
  GK implementation, optional JAX JIT, NumPy-only default installation, package layout.
- Mask/order preservation, NPZ result schema and HDF5 draft, synthetic script/notebook,
  viewer worker boundary, release gates and continuous-integration configuration.

## Excluded rather than silently “fixed”

Findings 6–9, 11–12 and 14 concern exploratory algorithms/scores/plots. Originals are
preserved in reference, with no public imports from them. Exclusion protects the new
supported API but does not repair historical results. Do not copy these modules into src.

There is no need to reimplement t-SNE, spectral embedding, ICA or CLAHE just to complete
0.1.0. If later requested, reuse a validated installed dependency, record the mathematical
contract and add a concrete regression test for the legacy failure.

## Work order

1. Reproduce the local tests; inspect the provided audit against source.
2. Install and execute optional JAX CPU float64 and HDF5 tests; validate GPU separately.
3. Cross-check PCA and GK against independent formulations, then obtain one small real
   ROI for paper/code comparison. Keep legacy-vs-corrected preprocessing separate.
4. Measure RAM/VRAM and cold/warm timing on an agreed map size. Current dense PCA and
   retained N,K memberships are not streaming. Add chunking only where measurements
   justify it; never preserve a misleading “batched” name for an in-memory fit.
5. Validate package build, wheel-only clean install and source-distribution rebuild.
6. Confirm name, license, author attribution and public source URLs. Build a reviewable
   release candidate; obtain explicit authorization before uploads or repository pushes.

## Small extensions justified by the next real user

- Atomic export if interrupted writes must be recoverable: test failures without overwriting
  prior results. Current writer refuses existing files but may leave a partial new file.
- Callback/cancellation only when required by the viewer's worker mechanism.
- Weighted mean spectra if the UI needs them: use declared U or U**m weights consistently,
  normalize by weight sum, and distinguish them from inverse-projected PCA centers.
- A fitted-model reload API only with a real need and schema validation; no pickle.

Do not create a plugin registry, abstract estimator hierarchy, remote service, GUI package,
or separate distribution per algorithm. One small package is enough for the current goal.
