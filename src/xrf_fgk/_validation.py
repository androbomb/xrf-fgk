"""Small shared input checks; no device configuration at import time."""
import numpy as np


def matrix(value, name='X', min_rows=1):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or a.ndim != 2 or a.shape[0] < min_rows or a.shape[1] < 1:
        raise ValueError(f'{name} must be a non-empty real numeric matrix')
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must contain only finite values')
    return a


def integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def namespace(backend):
    if backend == 'numpy':
        return np
    if backend != 'jax':
        raise ValueError("backend must be 'numpy' or 'jax'")
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError('Install xrf-fgk[jax] to use the JAX backend') from exc
    if not jax.config.x64_enabled:
        raise ValueError('This draft requires JAX_ENABLE_X64=1 for numerical parity')
    return jnp
