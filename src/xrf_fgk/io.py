"""Versioned analysis exports. No pickle, raw-count rewrite, or silent overwrite."""
import json
from pathlib import Path
import numpy as np
from ._version import __version__


def save_analysis(result, path, *, metadata=None):
    """Write NPZ or HDF5 based on suffix; target must not exist.

    metadata is a JSON object for source identity, energy unit, ROI and user notes.
    This schema stores results, not a reloadable fitted estimator or the raw cube.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in ('.npz', '.h5', '.hdf5'):
        raise ValueError('Use .npz, .h5 or .hdf5')
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError('metadata must be a JSON object')
    p, g = result.pca, result.clustering
    info = dict(schema_version=1, package_version=__version__, backend=g.backend,
                dtype=str(g.memberships.dtype), seed=g.seed, m=g.m,
                reg_covar=g.reg_covar, standardize=p.standardize,
                normalize_channel=p.normalize_channel,
                normalize_intensity=p.normalize_intensity,
                batch_size=g.batch_size,
                tol=g.tol, max_iter=g.max_iter, initialization=g.initialization,
                n_iter=g.n_iter, converged=g.converged, membership_delta=g.membership_delta,
                user=metadata or {})
    encoded = json.dumps(info, allow_nan=False, sort_keys=True)
    arrays = dict(membership_maps=result.membership_maps, labels=result.labels,
                  mask=result.mask, centers=g.centers, covariances=g.covariances,
                  metrics=g.metrics, objective_history=g.objective_history,
                  pca_mean=p.mean, pca_scale=p.scale, pca_components=p.components,
                  pca_scores=p.scores, explained_variance=p.explained_variance,
                  explained_variance_ratio=p.explained_variance_ratio)
    if result.energy is not None:
        arrays['energy'] = result.energy
    if suffix == '.npz':
        with path.open('xb') as stream:
            np.savez_compressed(stream, metadata_json=np.array(encoded), **arrays)
    else:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError('Install xrf-fgk[hdf5] to export HDF5') from exc
        with h5py.File(path, 'x') as out:
            out.attrs['metadata_json'] = encoded
            for key, value in arrays.items():
                out.create_dataset(key, data=value, compression='gzip')
    return path
