# Scientific contracts and unresolved questions

## Scope and evidence

The supplied code and manuscript study unsupervised soft segmentation of MA-XRF
spectral cubes. The algorithm can reveal spatial patterns that merit investigation.
It does not identify pigments or recover depth without independent physical evidence.
No raw Sad Child or Kyriale datacubes were supplied for validation.

The current implementation is a corrected research-package draft. Local synthetic tests
establish some numerical contracts; they do not establish the manuscript's case-study
conclusions, accuracy, GPU speed, or agreement with its images.

## Defined method

1. Select finite nonnegative spectra with a spatial mask; preserve C-order pixel indexing.
2. Centre each channel across selected pixels. Optionally divide by its population std.
3. Thin SVD of this standardized matrix. Keep P right singular directions, without whitening.
4. Soft seeded U initialization, rows sum to one.
5. Compute weighted centers and covariance with U**m.
6. Use F_reg = F + reg_covar I and A = exp(mean(log eigenvalues)) F_reg^-1.
7. Evaluate d2 = (x-c)^T A (x-c). Normalize d2^(-1/(m-1)); exact-zero ties split equally.
8. Stop on membership change or report iteration exhaustion; reconstruct H,W,K maps.

The ridge is explicit and changes the optimization problem. Monotonic decrease of the
unregularized objective is not an acceptance criterion for this variant. The displayed
cost is still the squared adaptive-distance objective for the actual returned metrics.

## Paper reconciliation required before release

The paper describes channel-wise scaling; notebooks implement spectrum-wise scaling.
These are scientifically different: row scaling removes each spectrum's overall offset
and scale, potentially suppressing intensity information. The draft follows the stated
paper method and records this choice. The notebooks also learn directions from normalized data but project raw spectra.
Do not overwrite the old results or call this a bitwise reproduction. Compare both pipelines on supplied real data when available and
ask the author which method the final publication should describe.

The paper's PCA projection notation mixes U and U^T and omits the transformed data's
centering/scaling. The package convention is explicit in docs/api.md. Its variance is
normalized by N-1; the manuscript's sum correlation eigenvalues are unnormalized.

m must be strictly greater than 1 for the update formula. The hard-assignment limit of
an adaptive GK metric is not generally ordinary Euclidean K-means. Membership degrees
sum to one but are not calibrated probabilities. PCA sign is arbitrary; repeated
singular values permit rotations. Cluster labels are arbitrary permutations.

## Finite experiment plan

- Algebra: independently computed one-step GK update, squared objective, unit metric
  determinant, zero ties, constant/collinear data and clear failure for dead clusters.
- PCA: feature-axis contract, orthonormal directions, reconstruction, variance ratios,
  comparison to a trusted implementation with the same scaling and sign alignment.
- Nonconvexity: several declared seeds on one synthetic anisotropic mixture and one
  author-provided ROI. Compare objectives and membership maps after label alignment.
- Backend: same X, initial U, float64 and parameters, NumPy vs JAX CPU, then GPU.
  Start tolerance 1e-7 relative / 1e-9 absolute for small well-conditioned fixtures;
  investigate drift rather than merely widening tolerances.
- Real-case reproduction: document crop, channel selection, preprocessing, calibration,
  orientation, dataset fingerprint and parameter choices. Compare legacy row-normalized
  and corrected feature-normalized runs; do not select a method only for prettier maps.
- Scaling: agree a target N,D,P,K and RAM/VRAM before a full-map run. No automatic sweep.

Kyriale text reports P=5, K=7, m=2.3; Sad Child text reports K=4, m=2.3. These are
case-study settings, not universal defaults. Legacy indices are not trusted as an
automatic best-K selector. Small new tests must support each score before exposing it.

## Embeddings after the core

Keep PCA+GK as the primary route. A future exploratory API may use an existing,
validated t-SNE or sparse spectral-embedding implementation with sample limits.
Clustering an embedding changes the metric and may change conclusions. Label that
route experimental, record all preprocessing, and keep it separate in comparisons.
No new custom optimizer, registry of algorithms, or general backend framework is needed.
