# Agent rules — xrf-fgk

Adapted from the supplied agents-project-template. This is a hybrid research-code
migration, not an empty project. Use English for code, documentation and reports.

## Project snapshot

- Purpose: independently usable PCA + regularized fuzzy Gustafson–Kessel for MA-XRF.
- Current state: 0.1.0 pre-release (prepared, not published); audit findings closed; NumPy core tested locally.
- Next milestone: wheel build + clean-install checks, then explicit publish authorization.
- Stable target: 0.1.0. No release has been uploaded.
- Primary success criterion: trustworthy, reproducible memberships with explicit
  preprocessing, failure/convergence behavior and preserved spatial/data provenance.
- Source of plan: operational_plan.md; numerical definitions: scientific_notes.md.

## Start from evidence

Read README, operational_plan, scientific_notes, audit/audit_20261206/reply_to_audit_20261206.md, docs/validation, to_do
and timeline. Inspect relevant code and git status if this is a checkout. Do not
repeat a whole-repository audit by default. Reference materials are gitignored and
excluded from distributions; reference/manifest.json records supplied-file identities.

The user's kickstart authorizes implementation within the milestones. Briefly state the
first concrete step, then proceed; do not impose a new read-only approval gate. Ask only
for a missing scientific choice, inaccessible input, costly experiment budget or an
external action not already authorized. Missing real data does not block independent
synthetic, packaging and documentation work.

## Lean implementation

Before adding code ask: necessary now? already present? stdlib? native platform?
installed dependency? a simple expression? Prefer the smallest clear fix. Keep a single
PCA and GK algorithm; no second drifting backend implementation, speculative wrappers,
algorithm plugin registry or forced sklearn-style inheritance.

Use exceptions for actionable failures. No print-and-return partial fits, global mutable
models, import-time GPU configuration, hardcoded user paths, hidden data normalization
or silently ignored parameters. Dataclasses hold real fitted state; don't add generic
service/factory/config layers. Reuse NumPy/JAX rather than custom linear algebra.

Install declared development/optional dependencies in an isolated environment as needed
for authorized verification. Do not upgrade unrelated system packages or invent a new
framework. A new runtime dependency needs a concrete requirement and a smaller
alternative assessment. No external agent/plugin installation is required.

Do one focused cleanup and review after a meaningful change. Check concrete cases,
search all references before deleting something, and avoid style-only churn. Test the
scientific contract, not just the current implementation's output. No endless audit loops.

## Scientific invariants

- Never alter raw counts, channel binning or source calibration. Inputs are read-only.
- Shapes: cube H,W,D; selected spectra N,D; scores N,P; memberships N,K; maps H,W,K.
  Preserve C-order and explicit mask/energy provenance. Do not copy notebook flips.
- PCA uses feature-wise centering/scaling. The old notebooks differ and also project raw
  data; preserve that discrepancy in comparison reports. Do not claim figure reproduction.
- m>1, deterministic explicit seed, finite checks, exact-zero handling, positive covariance
  regularization, squared adaptive-distance objective and explicit convergence status.
- Regularization is part of the method; no guarantee of monotonic unregularized cost.
- Membership is not a calibrated probability, material abundance or evidence of depth.
- Compare label-aligned clusters; PCA signs/subspaces can differ without an error.
- No fabricated timings, citations, measured accuracy, successful tests or paper claims.

t-SNE, spectral embedding, ICA, NMF, CLAHE and unvalidated legacy scores are outside the
initial supported API. Reintroduce only for a demonstrated need, with reference tests.
Keep NumPy as a small reference/default path and JAX optional. Configure x64 externally;
report CPU/GPU, dtype, device and library versions in validation records.

## Bounded verification and resources

Run focused small tests before broad checks. For repeated identical failures, allow two
fix/retest cycles, then explain the remaining blocker and continue independent work.
Do not treat skipped tests as passed. A built wheel is not validated by source-tree imports.

Before a substantial dataset or GPU run, inspect shape, dtype, CPU affinity, available
RAM/VRAM, device access and concurrency. Estimate major arrays and set a finite resource
budget with the user when it is costly. No automatic full-map sweeps or downloads.
Current PCA is dense; current JAX loop synchronizes with the host. Benchmark before
promising interactive latency or adding chunking. Separate compilation and warm timings.

## Document ownership

- README: actual user guide and honest feature status.
- operational_plan: requirements, milestones, acceptance and stop criteria.
- scientific_notes: numerical/scientific contracts and unresolved interpretations.
- to_do: only current open work, not a second diary.
- timeline and docs/validation: dated evidence, exact commands and limitations.
- audit/audit_20261206/: initial source audit; append dispositions if necessary, don't rewrite history.
- docs/releasing: release checklist and external-action boundary.

Update only affected documents. Preserve original sources and private data. Do not add
paper PDFs, legacy notebooks with outputs, credentials or datasets to public Git/PyPI.
No author names, license grant, DOI or repository URL should be guessed.

## Completion and publication

Complete all locally authorized implementation, tests, build and reviewable release
artifacts before asking for upload approval. Publication requires confirmed licensing,
identity/name and explicit authorization for the concrete TestPyPI/PyPI upload or Git push.
Never push, tag a remote, publish or send messages to others merely because a plan mentions it.

Finish with changed behavior, evidence, remaining limitations and the next required input.
Do not announce 0.1.0 stable or GPU support as validated until all relevant gates pass.
