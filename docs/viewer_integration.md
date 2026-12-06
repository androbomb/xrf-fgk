# Integration with the XRF viewer

The viewer is a separate package; it is an external consumer of this API and this
repository ships API + example notebooks only. This is an integration contract and
worker example, not an implemented Dash accordion. Keep the numerical package usable
without the UI.

## First UI milestone

Add a collapsed “Spectral analysis” accordion beneath the existing viewer. Use the
already validated datacube and calibration. Start with PCA + fuzzy GK only.

Controls: selected ROI/mask and energy interval, number of PCs, channel standardization,
K, m, seed, max_iter, tolerance; ridge and backend under advanced settings, plus
`batch_size` (chunk the GK fit loop; X stays on the host) under advanced settings. For the
embeddings section, also perplexity, learning rate, max_iter, seed (t-SNE) and bandwidth
(Laplacian). An explicit Run button starts analysis. Opening the accordion or editing a
parameter must not run it.
Show invalid-data counts and estimated memory before execution. Offer a small ROI first.

JAX memory: the package sets the default pre-allocation (0.3) at import time if the
variable is unset, and never overrides an exported value. Do not fight that globally;
read `gpu_memory_report()` for the effective fraction and the current reservation, and
let the user choose `batch_size` (larger ROI without memory blow-up) or raise the
fraction themselves (before importing the package).

Results: explained variance, component maps, one membership map per cluster, optional
argmax labels and a color mixture; convergence warning and provenance; NPZ/HDF5 download.
Use “membership” labels, not “probability” or “pigment abundance”. No automatic “optimal K”.
Do not assign semantic materials to clusters from their color alone.

## Worker boundary and sessions

`examples/viewer_worker.py` demonstrates a plain worker function receiving validated
arrays and an output path. Adapt it to the viewer's existing background task facility.
Keep large arrays on the server; do not serialize cubes into browser stores. Snapshot
parameters and data revision when Run is clicked. Associate each result with that revision;
if the cube/ROI changes while work runs, do not display the old result as current.

One user's job must not overwrite another's file or share mutable model state. The app
chooses a private per-job output directory; do not use user filenames as arbitrary paths.
Limit concurrent analysis jobs according to RAM/VRAM. Do not introduce Redis/Celery solely
for this draft; reuse an existing facility or start with one worker per deployment.

Current fitting is synchronous and has no progress/cancellation API. A worker process
can report coarse stages and can be terminated; UI must not imply fine-grained cancellation
inside the current library. Add an iteration callback only if integration requires it,
with a clear JAX synchronization cost and tests.

## Data compatibility

The app owns TXT/XML parsing, calibrated energy selection, source IDs, units, and its own
orientation. Recommended loader: the sibling chnet-xrf-raw-data-converter
(import `xrfraw`; read_infer_type dispatch for .h5/.npz/.ome.tif/.fits). The library receives the
selected H,W,D cube and corresponding energy vector. The library receives the selected H,W,D cube and corresponding energy vector.
It never shifts/rebins counts or recalibrates. When channels are cropped, record original
channel indices and the energy/calibration metadata in the export `user` object.

Keep raw and analysis displays spatially aligned. C-order mapping is invariant; any
historical horizontal flip belongs to the viewer's explicit display transform.
Invalid excluded pixels remain transparent (NaN maps), rather than becoming cluster zero.

## Acceptance checks in the actual viewer

1. Run one tiny known cube through notebook and UI with identical parameters and compare arrays.
2. Verify a non-square cube, masked edge pixels and energy crop retain correct spatial order.
3. Change data while a job runs; ensure stale results are not attached to new data.
4. Two sessions produce separate files; raw counts/calibration remain unchanged.
5. Missing JAX/HDF5 and nonconvergence are actionable messages, not a spinner that never stops.
6. Download NPZ/HDF5 and compare contents to the worker result; retain source/parameter provenance.

Embeddings: `fit_tsne` and `fit_laplacian` are public and validated. If the viewer adds
an embeddings view, make it a separate section with its own toggles (perplexity,
learning rate, max_iter, seed for t-SNE; bandwidth for Laplacian), a clear O(N^2) memory
warning, and a requirement that the selected matrix is N x D with N in the low thousands
or smaller for interactive use. Do not advertise them for large full-cube fits. Run one
tiny known cube through the notebook and UI with identical parameters and compare arrays.
