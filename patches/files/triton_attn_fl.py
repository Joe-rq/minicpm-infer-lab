# FL attention backend shim (#189 prefill BLOCK_Q fork).
# SPDX-License-Identifier: Apache-2.0
"""TritonAttentionBackend routed through the FL-forked unified_attention.

The native ``TritonAttentionBackend.forward`` resolves ``unified_attention``
from its own module globals. Installing the FL fork into that namespace
routes every call through the tuned prefill tiling. The redirect happens
only when this module is imported — i.e. when dispatch selects this backend
via ``VLLM_FL_TRITON_ATTN_BLOCK_Q`` — so stock runs are untouched.
"""
import vllm.v1.attention.backends.triton_attn as _triton_attn_mod
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

from vllm_fl.attention.triton_unified_attention_fl import (
    unified_attention as _fl_unified_attention,
)

_triton_attn_mod.unified_attention = _fl_unified_attention


class TritonAttnFLBackend(TritonAttentionBackend):
    """Identical to native; registered under the CUSTOM enum slot.

    vLLM's backend registry validates get_name() against a fixed enum
    (ValueError otherwise). CUSTOM is the slot plugin backends use
    (FlagGems AttentionFLBackend precedent). Serve-log identity of this
    fork comes from the dispatch printout
    "Using FL TritonAttentionBackend fork (BLOCK_Q=..)", not get_name.
    """

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"
