"""Top-level compatibility import for the packaged TensorRT plugin module."""

import sys

from tnd import _tnd_trt_plugins as _implementation

# Preserve the documented ``import _tnd_trt_plugins`` boundary while keeping
# the ABI-tagged extension inside the ``tnd`` package's multi-ABI directory.
sys.modules[__name__] = _implementation
