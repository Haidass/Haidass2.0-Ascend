import importlib.util
import os
from pathlib import Path
import sys

import torch
import torch_npu
from torch.library import Library
from vllm.utils.torch_utils import direct_register_custom_op

_extension_path = Path(os.environ["PHASE5_EXTENSION_PATH"])
_spec = importlib.util.spec_from_file_location("swiglu_dynamic_quant_ext", _extension_path)
_extension = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_extension)
call_count = 0
custom_op_called = False
_haidass_teacher_lib = Library("haidass_teacher", "FRAGMENT")


def swiglu_dynamic_quant(x: torch.Tensor, bf16_intermediate: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    global call_count, custom_op_called
    call_count += 1
    custom_op_called = True
    if call_count == 1:
        print(
            f"PHASE5_SWIGLU_DIRECT_CALL_ACTIVE count={call_count} shape={tuple(x.shape)}",
            file=sys.stderr,
            flush=True,
        )
        print(
            f"PHASE5_SWIGLU_OP_CALLED shape={tuple(x.shape)} bf16_intermediate={bf16_intermediate}",
            file=sys.stderr,
            flush=True,
        )
    if (x.ndim == 2 and x.shape[0] <= 96 and x.shape[1] == 34816
            and x.dtype == torch.bfloat16):
        return _extension.swiglu_dynamic_quant(x, bf16_intermediate=True)
    activated = torch_npu.npu_swiglu(x)
    return torch_npu.npu_dynamic_quant(activated, dst_type=torch.int8)


def swiglu_dynamic_quant_fake(x: torch.Tensor, bf16_intermediate: bool = True):
    if x.ndim != 2 or x.shape[1] != 34816:
        raise RuntimeError(f"phase5 swiglu_dynamic_quant requires [B,34816], got {tuple(x.shape)}")
    quantized = x.new_empty((x.shape[0], 17408), dtype=torch.int8)
    scale = x.new_empty((x.shape[0],), dtype=torch.float32)
    return quantized, scale


direct_register_custom_op(
    op_name="swiglu_dynamic_quant",
    op_func=swiglu_dynamic_quant,
    fake_impl=swiglu_dynamic_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
    target_lib=_haidass_teacher_lib,
)
direct_register_custom_op(
    op_name="phase5_swiglu_dynamic_quant",
    op_func=swiglu_dynamic_quant,
    fake_impl=swiglu_dynamic_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
print(f"PHASE5_SWIGLU_CUSTOM_OP_REGISTERED={_extension_path}", file=sys.stderr, flush=True)
