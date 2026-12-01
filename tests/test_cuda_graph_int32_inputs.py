"""A1: decode-graph inputs are int32 for the Llama family; every other model keeps int64 mirrors.

CPU only: the two helpers in `tnd.cuda_graph` decide which inputs need an int64 copy before a
replay. `positions` always does (RoPE indexes its cos/sin tables with it).
"""
from __future__ import annotations

import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd import cuda_graph  # noqa: E402


def _i32_buffers(rows=4, cols=3):
    return {
        "token_ids": torch.arange(rows, dtype=torch.int32),
        "positions": torch.arange(rows, dtype=torch.int32),
        "slot_mapping": torch.arange(rows, dtype=torch.int32),
        "block_table": torch.zeros(rows, cols, dtype=torch.int32),
        "seq_lens": torch.ones(rows, dtype=torch.int32),
        "query_start_loc": torch.arange(rows + 1, dtype=torch.int32),
    }


def test_llama_family_reads_the_int32_buffers_and_mirrors_only_positions():
    i32 = _i32_buffers()
    inputs, mirrors = cuda_graph.graph_input_buffers(i32, int32_inputs=True)
    assert mirrors == ("positions",)
    for name in cuda_graph.GRAPH_INPUT_NAMES:
        if name == "positions":
            assert inputs[name].dtype == torch.long and inputs[name] is not i32[name]
            assert inputs[name].shape == i32[name].shape
        else:
            assert inputs[name] is i32[name], name

    inputs, mirrors = cuda_graph.graph_input_buffers(i32, int32_inputs=False)
    assert mirrors == cuda_graph.GRAPH_INPUT_NAMES
    for name in cuda_graph.GRAPH_INPUT_NAMES:
        assert inputs[name].dtype == torch.long and inputs[name].shape == i32[name].shape


def test_only_llama_family_models_take_int32_inputs():
    from tnd.models.llama import TndLlamaForCausalLM

    assert cuda_graph.graph_inputs_int32(TndLlamaForCausalLM.__new__(TndLlamaForCausalLM))
    assert not cuda_graph.graph_inputs_int32(torch.nn.Module())


def test_the_bitmask_copy_is_skipped_only_while_the_device_buffer_is_all_ones():
    """A2: with no grammar, a step skips the bitmask copy once the device buffer holds all ones.
    A grammar step, or a copy the caller did not describe, makes the next no-grammar step copy
    again (the assembler's all-ones rows reset the buffer)."""
    runner = cuda_graph.CUDAGraphRunner.__new__(cuda_graph.CUDAGraphRunner)
    runner._bitmask_clean = True
    masks = object()
    assert runner._bitmask_to_copy(masks, False) is None            # clean: skip
    assert runner._bitmask_to_copy(masks, True) is masks            # grammar: copy, now dirty
    assert runner._bitmask_to_copy(masks, False) is masks           # dirty: copy all-ones back
    assert runner._bitmask_to_copy(masks, False) is None            # clean again: skip
    assert runner._bitmask_to_copy(masks, None) is masks            # undescribed copy: dirty
    assert runner._bitmask_to_copy(masks, False) is masks
    assert runner._bitmask_to_copy(None, True) is None


def test_every_grammar_field_makes_the_graph_copy_its_bitmask():
    """The skip above trusts `grammar_requested`. A `json_object` or `grammar` request has a
    non-all-ones mask too, so it must read as a grammar step, or the graph decodes it unmasked."""
    from tnd.model_runner import grammar_requested
    from tnd.sampler import SamplingParams

    assert not grammar_requested(SamplingParams())
    assert grammar_requested(SamplingParams(json_schema='{"type": "object"}'))
    assert grammar_requested(SamplingParams(regex="[0-9]+"))
    assert grammar_requested(SamplingParams(json_object=True))
    assert grammar_requested(SamplingParams(grammar='root ::= "a"'))


def test_a_skipped_bitmask_reaches_populate_as_an_empty_int32_tensor():
    """The torch binding of `populate` takes a Tensor and checks it is int32, contiguous and on
    the CPU, so a skipped copy must pass an empty int32 tensor (null data pointer), never None."""
    t = cuda_graph._NO_BITMASK
    assert t.dtype == torch.int32 and t.is_contiguous() and t.device.type == "cpu"
    assert t.numel() == 0 and t.data_ptr() == 0


def test_the_grammar_test_reads_the_engines_row_count_before_the_params():
    """The C++ assembler counts the rows a grammar wrote. That count decides, so a
    json_object or EBNF grammar (not in json_schema/regex) still copies the mask; without the
    key, the step's sampling params decide as before."""
    from types import SimpleNamespace

    from tnd.model_runner import _grammar_active

    plain = SimpleNamespace(json_schema=None, regex=None)
    schema = SimpleNamespace(json_schema="{}", regex=None)
    assert _grammar_active({"grammar_rows": 1}, plain) is True   # json_object / EBNF row
    assert _grammar_active({"grammar_rows": 0}, schema) is False  # the engine saw none
    assert _grammar_active({}, schema) is True                    # no key: params decide
    assert _grammar_active({}, plain) is False
