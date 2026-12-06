# Copy-paste kickstart

Your working path is 
```
/workspace/exchange/xrf-fgk
```
Do not work outside of here. 

You are continuing the attached `xrf-fgk` repository in the main path `/workspace/exchange/xrf-fgk`: an independent Python package for
MA-XRF PCA followed by regularized fuzzy Gustafson–Kessel clustering, with optional JAX.
Communicate with the user in Italian, including plans, progress updates and final reports. 
Write publication-facing content—README, public documentation, PyPI metadata, code identifiers, comments and docstrings—in English. 
Internal agent instructions and working notes may be in Italian (if you prefer english, use it).
The first stable version will be 0.1.0; the current version
is 0.1.0.dev0. `xrf-fgk` / `xrf_fgk` is a provisional distribution/import name.

Read AGENTS.md, README.md, operational_plan.md, scientific_notes.md, audit_codex.md,
recommendation_codex.md and docs/validation.md. Inspect the existing implementation and
reference sources before editing. This is an implementation handoff, not a blank template:
continue from the actual evidence and do not redo a full audit unnecessarily.

I authorize the local fixes, focused tests, documentation and package builds required to
complete the plan. Start with M1: run the existing tests, validate JAX CPU float64 and
HDF5, add independent numerical checks, and resolve failures with the smallest fix.
Then prepare clean wheel/sdist installs and the notebook workflow. Use Ponytail principles:
necessary code only, reuse first, no speculative layers or extra frameworks.

Preserve raw counts, energy calibration, masks and spatial order. The original notebooks
normalize per spectrum but the manuscript says per channel, and the notebooks project
raw data after fitting normalized data. Keep these discrepancies explicit; do not claim
paper reproduction or change the scientific interpretation silently. The draft's stated
method is feature-centred/scaled PCA. Do not copy unvalidated t-SNE, Laplacian Eigenmaps,
ICA or scores into the supported package.

Record actual commands, results, skips and device/precision details. If real data or GPU
hardware is missing, complete independent synthetic and packaging work, then state the
specific missing input. Do not invent benchmark numbers or claim skips as passes. Obtain
a bounded resource budget before expensive runs. Keep the viewer integration as a clean
consumer of this package, using docs/viewer_integration.md when its source is provided.

Prepare reviewable TestPyPI/PyPI release candidates and the remaining checklist. Do not
upload, publish, push, create a remote release, assign a license, or invent author metadata
without my explicit authorization/confirmation. End with what changed, verified evidence,
remaining gates, and the next concrete action. Proceed with implementation after a brief
initial status; no extra plan-only approval gate is needed for the work authorized here.
