"""Package default for the XLA GPU pre-allocation fraction.

The package sets a default, never an override: if XLA_PYTHON_CLIENT_MEM_FRACTION
is already exported it is left untouched. This must run before jax's first device
access, so it is applied at package import time. Because XLA reads the variable only
at client initialization, the default is inert when jax was already initialized before
this package was imported; the fact is recorded and reported by gpu_memory_report().
"""
import os
import sys

PACKAGE_FRACTION = 0.3
JAX_PRELOADED_AT_IMPORT = None


def apply_package_default():
    """Set the default fraction if the user has not chosen one. Idempotent."""
    global JAX_PRELOADED_AT_IMPORT
    JAX_PRELOADED_AT_IMPORT = 'jax' in sys.modules
    if 'XLA_PYTHON_CLIENT_MEM_FRACTION' not in os.environ:
        os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(PACKAGE_FRACTION)
