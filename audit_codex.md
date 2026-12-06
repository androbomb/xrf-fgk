What this repo does: The supplied research code reduces MA-XRF spectra and clusters pixels into soft spatial maps, with exploratory embedding and display utilities. I assumed one researcher analyzing a local ROI or a large map, and later a viewer with several independent sessions. Full-map memory use matters; production GPU performance is not established by this review.

This audit concerns the supplied legacy code, with disposition in the new draft.
Paths below are relative to `reference/legacy/`, except notebook extracts under
`reference/`. These are static findings unless explicitly identified as tested.
The original files remain unchanged. No finding marked “excluded” has been repaired
in the legacy implementation or validated as a public feature.

## Must fix

1. **PCA preprocessing disagrees with the paper** (`JaxTSNE.py:L25–27`; `jaxfuzzygk_xrf_Kyriale.py:L157–158`).
   - **What this is:** PCA selects spectral directions before clustering.
   - **Problem:** `mean(-1)` and `std(-1)` normalize each spectrum; the paper specifies each channel across pixels. Proportional spectra such as [1,2,3] and [2,4,6] become identical under row normalization, unlike the described channel normalization.
   - **Fix:** The new `fit_pca` explicitly centres/scales columns and stores the transform. Author comparison of both scientific pipelines remains required before claiming reproduction.
   - **If we skip it:** The package and paper describe different analyses; cluster maps may change without an understood reason.

2. **Notebook scores use a different input than the PCA fit** (`jaxfuzzygk_xrf_Kyriale.py:L157–182`; corresponding Sad Child cells 13–16).
   - **What this is:** The notebook learns eigenvectors from normalized spectra, then forms scores.
   - **Problem:** It projects raw `xrf_dataset`, not `centered_xrf_dataset`. Adding an offset to a spectrum leaves the fitted row-normalized matrix unchanged but changes its projected scores.
   - **Fix:** The new fit and transform use the same stored mean/scale, with reconstruction tests. Historical maps need re-evaluation; the draft does not promise to reproduce them.
   - **If we skip it:** PCA variance plots do not describe the actual score distribution used for clustering.

3. **Singular clusters and zero distances cause invalid memberships** (`JaxFuzzyGustafsonKessel.py:L157–190`, initialization L204–219).
   - **What this is:** GK inverts one covariance per cluster and updates inverse-distance weights.
   - **Problem:** Identical/collinear spectra yield singular covariance, and a point exactly at a center divides by zero. Default hard random initialization can also leave a cluster empty, dividing its center by zero.
   - **Fix:** The new core uses soft seeded initialization, explicit ridge, log-eigenvalue scaling, equal membership for zero-distance ties and dead-cluster validation. NumPy tests cover duplicate/collinear inputs and exact zeros.
   - **If we skip it:** Common low-rank spectral regions yield NaNs or an incomplete fit.

4. **Failure and nonconvergence look like successful fits** (`JaxFuzzyGustafsonKessel.py:L44–73`; batched file L45–72).
   - **What this is:** The fitting loop controls the result returned to notebooks or a UI.
   - **Problem:** `m=1` divides by zero, `max_iter=0` leaves centers unset, and NaN checks merely print and break. A 100-iteration fit has no stopping criterion or convergence flag.
   - **Fix:** The draft validates parameters, raises on numerical failure, stops on membership change and returns explicit convergence diagnostics; tests cover invalid input and exhaustion.
   - **If we skip it:** An application can show stale or unfinished maps as valid results.

5. **The reported GK objective is the wrong quantity** (`JaxFuzzyGustafsonKessel.py:L194–201`; batched L176–180).
   - **What this is:** The progress cost reports clustering quality.
   - **Problem:** It sums U**m times distance rather than squared distance. With distance 2 and membership 1, the code contributes 2 while the paper's objective contributes 4; this affects reporting, not the existing membership formula directly.
   - **Fix:** The draft computes the squared adaptive-distance objective and checks it against independently computed distances.
   - **If we skip it:** Convergence comparisons and scientific diagnostics use the wrong objective.

6. **t-SNE loses all pairwise-distance information** (`JaxTSNE.py:L100–133,L152–154`).
   - **What this is:** The affinity builder should assign larger similarity to nearby spectra.
   - **Problem:** Subtracting the global maximum makes every distance nonpositive; the next function clips every entry to 1e-12. For distances 0,1,4, all become equal, so input geometry disappears; the entropy expression also mixes log2 with exp.
   - **Fix:** Excluded from the public package. If needed, use a validated implementation, or repair affinities, diagonal exclusion and entropy units with reference tests first.
   - **If we skip it:** An attractive-looking embedding can be unrelated to the spectral neighborhood structure.

7. **Laplacian solver applies a symmetric solver to a nonsymmetric matrix** (`JaxLaplacianEigenmaps.py:L81–114`).
   - **What this is:** Graph eigenvectors define the embedding.
   - **Problem:** D^-1 L is generally nonsymmetric when degrees differ; summing M-M.T cancels by construction and cannot detect that. For a three-node weighted chain with unequal degrees, `eigh` is not solving the stated generalized eigenproblem; the SVD branch also unpacks singular vectors as eigenvalues.
   - **Fix:** Excluded. A future implementation should use a correct symmetric normalized formulation or a generalized symmetric eigensolver and test eigenpair residuals and disconnected graphs.
   - **If we skip it:** The coordinates do not satisfy the intended graph problem.

8. **FastICA can perform zero learning iterations** (`JaxFastICA.py:L126–149`).
   - **What this is:** ICA updates a separation matrix until convergence.
   - **Problem:** The loop starts with W_old=W_new, so its initial convergence delta is approximately zero and it normally never enters. Even if entered, the body retains W_old instead of advancing it, and returns initial W.
   - **Fix:** Excluded. Reuse a tested ICA implementation if this feature is needed; verify actual updates and source recovery before exposing it.
   - **If we skip it:** Random initial projections can be presented as fitted independent components.

9. **Partition scores are normalized by clusters instead of samples** (`JaxScores.py:L6–17`).
   - **What this is:** Partition coefficient and entropy summarize fuzziness.
   - **Problem:** Four hard assignments to two clusters give PC=2 rather than 1; duplicating a dataset changes the score. Entropy also evaluates 0*log(0), producing NaN for hard assignments.
   - **Fix:** Excluded. If reintroduced, divide by N, implement the zero-log limit and test uniform/hard/duplicated partitions.
   - **If we skip it:** Comparisons across images or K are numerically misleading.

10. **Score evaluation allocates quadratic memory** (`JaxScores.py:L178,L250`; dense distances in both t-SNE modules).
    - **What this is:** Validation scores and embeddings allocate one entry per pixel pair.
    - **Problem:** At 100,000 pixels, one N,N float32 matrix needs 40 GB before intermediates; even covariance construction builds an N,N diagonal matrix unnecessarily.
    - **Fix:** The new GK core weights residual rows directly and does not compute these scores. Any future silhouette/embedding needs an explicit sample limit or sparse method; full-map PCA still needs a separate memory benchmark.
    - **If we skip it:** Pressing an analysis button can exhaust host or GPU memory.

## Should fix

11. **Kwon's center penalty includes cross terms** (`JaxScores.py:L96–99`).
    - **What this is:** The score penalizes the distance of centers from the data mean.
    - **Problem:** Summing every entry of `dists @ dists.T` differs from summing squared norms. Symmetric centers -1,+1 around zero give a penalty of zero instead of one after division by K.
    - **Fix:** Excluded; if needed, use `sum(dists**2)/K` and verify the full formula against its chosen reference before making it a selection criterion.
    - **If we skip it:** A symmetry artifact changes which cluster count the score favors.

12. **CLAHE silently paints image borders black** (`JaxCLAHE.py:L75–79,L156–157`).
    - **What this is:** Display enhancement operates on complete tiles.
    - **Problem:** A 10x10 image with tile_size=8 fills only its first 8x8 pixels and leaves the rest zero. Images smaller than a tile have no valid tile grid.
    - **Fix:** Leave enhancement in the viewer and use its tested implementation; the new package does not expose this code.
    - **If we skip it:** Artificial edges can be mistaken for spatial evidence.

13. **Duplicated algorithms drift and no installable package or tests constrain them** (`JaxFuzzyGustafsonKessel*.py`, `JaxTSNE*.py`, notebook copies; original archive inventory).
    - **What this is:** Several copies implement the same fit/transform operations.
    - **Problem:** The batched GK adds ridge and forces float32 while the unbatched implementation does neither; changing the imported class changes behavior on rank-deficient spectra. A clean environment also cannot install this archive as a standard Python project.
    - **Fix:** One shared numerical implementation with NumPy/JAX dispatch, one PCA, a src layout and focused tests now exist. Packaging build and JAX parity remain release gates.
    - **If we skip it:** Fixes reach only some entry points, and notebook users depend on local import paths.

14. **“Mean spectra” are unnormalized weighted sums** (`jaxfuzzygk_xrf_Kyriale.py:L444`; Sad Child corresponding cell 27).
    - **What this is:** Notebook plots compare a cluster's characteristic spectrum.
    - **Problem:** `X.T @ U` scales with cluster population. Two equally composed clusters with different total membership get different amplitudes even when their mean spectra are identical.
    - **Fix:** If the intended output is a mean, divide each column by its membership sum and handle empty clusters; label weighted sums as sums otherwise. This visualization is deferred and not copied into the package.
    - **If we skip it:** Cluster size is confused with spectral intensity or composition.

Verdict: The corrected PCA+GK core is a useful starting point; resolve paper/preprocessing parity and validate the optional backend before release. Do not publish the legacy exploratory algorithms as validated features.

Lean: -200 duplicate lines, -2 core dependencies possible by retiring the separate batched GK class and keeping optax/tqdm out of the primary library; this is a scoped simplification opportunity, not the net size change including new tests/docs. No claim is made that the exploratory research code is unused.

Not checked: Full execution of the original notebooks, raw case-study data, published figure reproduction, GPU behavior, numerical correctness of every exploratory score, author licensing rights, and the actual viewer source. All legacy Python modules were inspected, with depth concentrated on PCA/GK and the concrete paths above; notebook numerical and loading paths were inspected but historical outputs and all plotting cells were not individually validated. JAX/HDF5/build tools could not be installed in this environment. See docs/validation.md for checks actually run.
