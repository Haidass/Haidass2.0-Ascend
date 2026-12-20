import importlib.util
import os
from pathlib import Path
import sys

import torch
from vllm.config import VllmConfig

from vllm_ascend.compilation.passes.base_pattern import BasePattern
from vllm_ascend.utils import enable_custom_op

_ORIGINAL_PATH = Path(os.environ.get(
    "VLLM_ASCEND_SOURCE_ROOT", "/vllm-workspace/vllm-ascend"
)) / "vllm_ascend/compilation/passes/norm_quant_fusion_pass.py"
_SPEC = importlib.util.spec_from_file_location("_phase4b_original_norm_quant_fusion_pass", _ORIGINAL_PATH)
_original = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _original
_SPEC.loader.exec_module(_original)

for _name in dir(_original):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_original, _name)


class AddRMSNormDynamicQuantCustomOpNoBiasPattern(BasePattern):
    def get_inputs(self):
        return [
            torch.randn(2, 4, device="npu", dtype=self.dtype),
            torch.randn(2, 4, device="npu", dtype=self.dtype),
            torch.randn(4, device="npu", dtype=self.dtype),
        ]

    def get_pattern(self):
        def pattern(rms_norm_input: torch.Tensor, residual: torch.Tensor, rms_norm_weight: torch.Tensor):
            output = torch.ops._C_ascend.npu_add_rms_norm_bias(
                rms_norm_input, residual, rms_norm_weight, None, self.eps
            )
            quantized_output = torch.ops.npu.npu_dynamic_quant(output[0])
            return quantized_output[0], quantized_output[1], output[2]

        return pattern

    def get_replacement(self):
        def replacement(rms_norm_input: torch.Tensor, residual: torch.Tensor, rms_norm_weight: torch.Tensor):
            output = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
                rms_norm_input,
                residual,
                rms_norm_weight,
                beta=None,
                epsilon=self.eps,
                output_mask=[True, False],
                y_dtype=torch.int8,
            )
            return output[0], output[3], output[2]

        return replacement


class SwiGluDynamicQuantPattern(BasePattern):
    def get_inputs(self):
        return [torch.randn(2, 8, device="npu", dtype=self.dtype)]

    def get_pattern(self):
        def pattern(x: torch.Tensor):
            activated = torch.ops.npu.npu_swiglu(x)
            quantized_output = torch.ops.npu.npu_dynamic_quant(activated)
            return quantized_output[0], quantized_output[1]

        return pattern

    def get_replacement(self):
        def replacement(x: torch.Tensor):
            return torch.ops.npu.npu_swiglu_quant(
                x,
                activate_left=False,
                quant_mode=1,
                dst_type=torch.int8,
            )

        return replacement


class AddRMSNormQuantFusionPass(_original.AddRMSNormQuantFusionPass):
    def __init__(self, vllm_config: VllmConfig):
        super().__init__(vllm_config)
        if vllm_config.model_config.dtype not in (torch.bfloat16, torch.float16):
            return
        if enable_custom_op() and os.environ.get("PHASE4B_ENABLE_NORM", "1") == "1":
            for eps in (1e-5, 1e-6):
                AddRMSNormDynamicQuantCustomOpNoBiasPattern(vllm_config, eps=eps).register(
                    self.pattern_match_passes
                )
        if os.environ.get("PHASE4B_ENABLE_SWIGLU") == "1":
            SwiGluDynamicQuantPattern(vllm_config).register(self.pattern_match_passes)

    def __call__(self, graph: torch.fx.Graph):
        self.begin()
        self.matched_count = self.pattern_match_passes.apply(graph)
        _original.logger.debug("Replaced %s patterns", self.matched_count)
        self.end_and_log()
        if os.environ.get("PHASE4B_FUSION_MARKERS") == "1":
            print(
                f"PHASE4B_FUSION_MATCHES={self.matched_count} "
                f"SWIGLU_ENABLED={os.environ.get('PHASE4B_ENABLE_SWIGLU', '0')}",
                file=sys.stderr,
                flush=True,
            )
