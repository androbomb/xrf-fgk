"""Load the local sample crops through chnet-xrf-raw-data-converter and analyze one.

Sample files are real (non-synthetic) data, gitignored and not committed. This
example is a template for the viewer/notebook workflow, not a benchmark. Raw counts
are never modified; all-zero spectra are removed deliberately and reported.
"""
import numpy as np
import xrfraw
from xrf_fgk import analyze_cube, save_analysis

PATH = 'sample_data/ragazzo_triste_512/Ragazzo-triste_area8_bassodx_38-80_512.h5'

ds = xrfraw.read_infer_type(PATH)
print(f'{ds.img.shape[0]}x{ds.img.shape[1]}x{ds.img.shape[2]} uint32; acquired {ds.mask.sum()} pixels')
print('metadata:', ds.metadata.get('source_file'), '; anomalies:', len(ds.metadata.get('anomalies', [])))

X = ds.img[ds.mask]
zero = np.all(X == 0, axis=1)
print(f'{zero.sum()} all-zero spectra excluded deliberately (raw data unchanged)')
mask = np.zeros(ds.img.shape[:2], dtype=bool)
mask[ds.mask] = ~zero

result = analyze_cube(ds.img, mask=mask, n_components=3, n_clusters=4, m=2.3, seed=0, max_iter=200)
print(f'converged={result.clustering.converged} iter={result.clustering.n_iter}')
print('variance ratios:', result.pca.explained_variance_ratio)

path = save_analysis(result, 'sample_analysis.npz', metadata={
    'source': 'ragazzo-triste-area8', 'energy_unit': 'none (uncalibrated)',
    'note': 'sample crop, 512-channel rebinned; no energy calibration'})
print('export:', path)
