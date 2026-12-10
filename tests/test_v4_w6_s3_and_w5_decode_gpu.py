"""The CUDA case of `test_state_and_select_fault_host_buffers_allocated_inside_inference_mode`
(`test_v4_w6_s3_and_w5_decode.py`, a core-set file that must run whole on CPU). Skips with no GPU."""
from __future__ import annotations

import os
import sys

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_v4_w6_s3_and_w5_decode import check_fault_host_buffers_allocated_inside_inference_mode  # noqa: E402


def test_state_and_select_fault_host_buffers_allocated_inside_inference_mode_cuda():
    check_fault_host_buffers_allocated_inside_inference_mode(True)
