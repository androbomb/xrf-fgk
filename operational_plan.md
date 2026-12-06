# Operational plan — xrf-fgk

Date: 2026-12-05. Status: implemented development draft plus authorized continuation plan.
Working name: xrf-fgk; import: xrf_fgk. Initial version: 0.1.0.dev0; stable target: 0.1.0.

## Goal and scope

Turn the supplied research code into a small reusable library, usable from notebooks and
an XRF viewer worker, with optional JAX acceleration. Establish numerical credibility
before exposing analysis controls or publishing. The repository is not the viewer and
will not implement instrument readers, calibration or pigment identification.

Inputs: source ZIP, agent-template ZIP, manuscript TeX/PDF. No instrument data, existing
viewer checkout, licensing grant or PyPI owner account was supplied. Provenance is recorded
in reference/manifest.json. Original materials are private reference, not distribution content.

## Requirements and evidence

| ID | Requirement | Acceptance | Current status |
| --- | --- | --- | --- |
| R1 | Importable independent package | clean wheel import outside source tree | layout written; build pending |
| R2 | Correct explicit PCA/GK | algebra tests, independent comparison, documented preprocessing | NumPy algebra checks pass |
| R3 | Optional JAX | CPU float64 parity and separately measured GPU run | implementation/tests drafted; unrun |
| R4 | Spatial/raw-data integrity | mask/non-square ordering and unchanged counts/energy | local synthetic checks pass |
| R5 | Useful notebook | clean-kernel synthetic walkthrough, no private paths | notebook created; numerical cells verified separately |
| R6 | Reproducible exports | schema and roundtrip for NPZ/HDF5 | NPZ checked; HDF5 unrun |
| R7 | Viewer integration | worker parity and stale/session job tests | contract/example only; viewer absent |
| R8 | Release 0.1.0 | licensing, package matrix, docs and external approval | not ready; no upload |

## M0 — completed draft

New src package, audited source, lean correction of primary numerical problems, examples,
unit tests, export schema and handoff docs. Original code is preserved; exploratory
algorithms are excluded rather than advertised as repaired. See validation for real evidence.

## M1 — numerical and backend validation (next)

1. Run existing tests on a clean environment and check what is skipped.
2. Install JAX CPU and HDF5 extras. Run with JAX_ENABLE_X64=1; record versions and devices.
3. Cross-check PCA against a trusted SVD/PCA implementation under identical scaling.
4. Extend independent GK reference checks to a few iterations, zero ties, rank deficiency,
   high anisotropy and m near 1. Check both models' actual objective and membership updates.
5. Run deterministic synthetic mixtures with seeds 0,1,2. Check label-aligned behavior;
   a clustering optimum or pigment recovery is not inferred just from convergence.

Done: required CPU and optional-path tests pass with no unexplained NaNs or skipped
promised features; numeric tolerances and failures are documented. Do not add legacy
embeddings or all historical scores to finish this milestone.

## M2 — paper reconciliation and bounded real data

Request one small authorized ROI plus dimensions, source identity, calibration, energy
selection and orientation. Preserve a checksum. Compare legacy row-normalized fit/raw
projection to a consistently normalized legacy variant and the paper-described feature
normalization. Do not “fix” the old results in place.

Report explained variance, aligned membership maps, objectives, seed sensitivity and
any interpretation changes. The author decides what the manuscript and final default
must describe after reviewing this evidence. Keep current behavior explicit meanwhile.

Done: input/provenance and discrepancies are reproducible, and author scientific decision
is recorded. Without real data, mark M2 blocked; continue M3/M4 synthetic/package work.

## M3 — measured scale and optional GPU

Agree a representative map and a finite time/RAM/VRAM budget first. Record CPU affinity,
RAM, backend/device, dtype, N,D,P,K and concurrency. Measure cold compilation separately
from warmed execution, synchronizing JAX before timing completes. Compare CPU NumPy,
CPU JAX and GPU JAX only on available hardware; no invented speedups.

Estimate at least 8*N*D bytes per dense float64 spectral copy, plus PCA workspaces and
8*N*K per membership matrix. Boolean indexing, standardization and SVD create extra
arrays. Avoid N,N objects; full-cube processing is not yet a supported memory promise.

If measured memory fails, add one justified route (e.g. chunked sufficient statistics
for covariance PCA, or a separately documented sampled-fit/full-map-transform mode).
Both require tests and may change precision/statistics. Do not hide a different method
behind the old API. An unvalidated large-map promise blocks release marketing, not small
ROI use. Keep GPU optional if hardware validation remains unavailable.

## M4 — packaging and user documentation

Build wheel and sdist; inspect contents; rebuild a wheel from sdist in a fresh directory.
Install the wheel into a clean environment outside this source tree. Run copied tests
there with PYTHONPATH unset. Test Python 3.10/3.11/3.12 initially and adjust the declared
support range based on evidence; pin only when a demonstrated compatibility issue requires it.
Execute the notebook in a clean kernel. Run the synthetic script and HDF5 export example.
CI is a verification draft, not proof it has run. Fill license/author/repository metadata
only from the owner. Review README as the TestPyPI-rendered long description.

Done: artifacts install and run independently; distribution content and all promised
features are verified; known limits are visible. No upload is needed to prepare this result.

## M5 — viewer integration, separate consuming repository

When the viewer is supplied, use its existing worker mechanism and component style.
Implement the accordion and acceptance checks in docs/viewer_integration.md. Do not put
Dash into this package or return huge serialized cubes to the browser. App completion
is not necessary to validate the core package; it is a separate integration milestone.

## M6 — release candidate and stable release

Follow docs/releasing.md. Suggested progression: 0.1.0.dev0 -> further dev builds ->
0.1.0rc1 -> 0.1.0. Update one version source, changelog and actual feature status.
Confirm the name and licensing, prepare exact artifacts and evidence, then obtain approval
for a specific TestPyPI upload. Validate a clean install from that index without mixing
untrusted dependency resolution. Prepare the final reviewed artifacts and obtain approval
for PyPI. Never silently reuse a previously uploaded version.

## Stop conditions

No numerical-parity evidence: no validated JAX claim. No real data: no reproduced-paper
claim. No build evidence: no install-ready claim. No license/owner decision: no public
release. No GPU hardware: retain an explicit unverified GPU gate rather than simulate
benchmark results. Finish independent authorized work before asking for missing inputs.
