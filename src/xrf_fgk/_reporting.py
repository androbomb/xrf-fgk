"""Read-only GPU memory diagnostics; never changes global XLA configuration."""
import os

from ._gpu_config import JAX_PRELOADED_AT_IMPORT

_UPSTREAM_DEFAULT_FRACTION = 0.75


def gpu_memory_report():
    """Report JAX's GPU memory configuration and current reservation.

    No global state is modified. The package itself sets
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 at import time if it is unset; here the
    effective fraction is read at call time from the environment. Note that the
    variable only takes effect before jax's first device access: if jax was
    imported (and devices accessed) before this package was imported, the env var
    is inert and the effective fraction is whatever XLA was configured with.

    Returns:
        dict with keys: backend_available, devices (list of {platform, kind, id}),
        fraction (effective, float), fraction_env_set (bool), limit_bytes,
        bytes_reserved, bytes_in_use, peak_bytes_reserved, note.
    """
    out = {
        'backend_available': False,
        'devices': [],
        'fraction': None,
        'fraction_env_set': False,
        'limit_bytes': None,
        'bytes_reserved': None,
        'bytes_in_use': None,
        'peak_bytes_reserved': None,
        'note': None,
    }
    notes = []
    if env_raw := os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'):
        try:
            out['fraction'] = float(env_raw)
            out['fraction_env_set'] = True
        except ValueError:
            notes.append('XLA_PYTHON_CLIENT_MEM_FRACTION is set but is not a number')
    else:
        out['fraction'] = _UPSTREAM_DEFAULT_FRACTION

    if JAX_PRELOADED_AT_IMPORT:
        notes.append(
            'jax was already imported before this package; the env var may be inert '
            '(XLA initialized with the value present at first device access)'
        )

    try:
        import jax
    except ImportError:
        notes.append('jax is not installed')
        out['note'] = '; '.join(notes)
        return out

    out['backend_available'] = True
    try:
        devices = [d for d in jax.devices() if d.platform != 'cpu']
    except Exception as exc:
        notes.append('no GPU device: ' + str(exc))
        out['note'] = '; '.join(notes)
        return out
    if not devices:
        notes.append('no GPU device available')
        out['note'] = '; '.join(notes)
        return out

    dev = devices[0]
    out['devices'] = [{'platform': d.platform, 'kind': d.device_kind, 'id': d.id} for d in devices]
    try:
        stats = dev.memory_stats()
        out['limit_bytes'] = stats.get('bytes_limit')
        out['bytes_reserved'] = stats.get('bytes_reserved')
        out['bytes_in_use'] = stats.get('bytes_in_use')
        out['peak_bytes_reserved'] = stats.get('peak_bytes_reserved')
    except Exception as exc:
        notes.append('memory stats unavailable: ' + str(exc))
    out['note'] = '; '.join(notes) if notes else None
    return out
