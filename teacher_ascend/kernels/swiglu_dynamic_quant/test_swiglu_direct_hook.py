import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import types
import unittest


OVERLAY = Path(__file__).resolve().parent


class FakeTensor:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return self.ndim

    def new_empty(self, shape, dtype):
        return FakeTensor(shape, dtype)

    def squeeze(self, dim):
        shape = list(self.shape)
        if shape[dim] == 1:
            shape.pop(dim)
        return FakeTensor(shape, self.dtype)

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(dim, 1)
        return FakeTensor(shape, self.dtype)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return FakeTensor((len(range(*item.indices(self.shape[0]))),), self.dtype)
        raise TypeError(item)


def _package(name):
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module
    return module


def _module(name):
    module = types.ModuleType(name)
    sys.modules[name] = module
    return module


torch = _module("torch")
torch.Tensor = FakeTensor
torch.bfloat16 = object()
torch.int8 = object()
torch.float32 = object()
torch.ops = types.SimpleNamespace(
    haidass_teacher=types.SimpleNamespace(),
    npu=types.SimpleNamespace(),
    vllm=types.SimpleNamespace(),
)


def _cat(tensors, dim):
    shape = list(tensors[0].shape)
    shape[dim] = sum(tensor.shape[dim] for tensor in tensors)
    return FakeTensor(shape, tensors[0].dtype)


torch.cat = _cat
torch_library = _module("torch.library")


class Library:
    def __init__(self, namespace, kind):
        self.ns = namespace
        self.kind = kind


torch_library.Library = Library
torch.library = torch_library

torch_npu = _module("torch_npu")
matmul_calls = []
all_reduce_calls = []
extension_calls = []
registrations = []


def _forbidden_npu_call(*args, **kwargs):
    raise AssertionError("stock NPU quantization or SwiGLU called on the direct path")


torch.ops.npu.npu_swiglu = _forbidden_npu_call
torch.ops.npu.npu_dynamic_quant = _forbidden_npu_call
cann_swiglu_calls = []
cann_quant_calls = []


def _npu_swiglu(x):
    cann_swiglu_calls.append(x)
    return FakeTensor((x.shape[0], x.shape[1] // 2), x.dtype)


def _npu_dynamic_quant(x, *, dst_type):
    cann_quant_calls.append((x, dst_type))
    return (
        FakeTensor(x.shape, torch.int8),
        FakeTensor((x.shape[0],), torch.float32),
    )


torch_npu.npu_swiglu = _npu_swiglu
torch_npu.npu_dynamic_quant = _npu_dynamic_quant


def _quant_matmul(quantized_x, weight, weight_scale, *, pertoken_scale, bias, output_dtype):
    matmul_calls.append(
        types.SimpleNamespace(
            quantized_x=quantized_x,
            weight=weight,
            weight_scale=weight_scale,
            pertoken_scale=pertoken_scale,
            bias=bias,
            output_dtype=output_dtype,
        )
    )
    return FakeTensor((quantized_x.shape[0], weight_scale.shape[0]), output_dtype)


torch_npu.npu_quant_matmul = _quant_matmul

_package("vllm")
vllm_distributed = _module("vllm.distributed")


def _all_reduce(output):
    all_reduce_calls.append(output)
    return output


vllm_distributed.tensor_model_parallel_all_reduce = _all_reduce
_package("vllm.model_executor")
_package("vllm.model_executor.layers")
activation = _module("vllm.model_executor.layers.activation")


class SiluAndMul:
    pass


activation.SiluAndMul = SiluAndMul
_package("vllm.utils")
vllm_torch_utils = _module("vllm.utils.torch_utils")


def _direct_register_custom_op(
    op_name,
    op_func,
    mutates_args,
    fake_impl,
    dispatch_key,
    target_lib=None,
):
    namespace = target_lib.ns if target_lib is not None else "vllm"
    setattr(getattr(torch.ops, namespace), op_name, op_func)
    registrations.append((namespace, op_name, fake_impl, dispatch_key))


vllm_torch_utils.direct_register_custom_op = _direct_register_custom_op
_package("vllm_ascend")
_package("vllm_ascend.quantization")
_package("vllm_ascend.quantization.methods")
w8a8_dynamic = _module("vllm_ascend.quantization.methods.w8a8_dynamic")


class AscendW8A8DynamicLinearMethod:
    act_quant_type = torch.int8


w8a8_dynamic.AscendW8A8DynamicLinearMethod = AscendW8A8DynamicLinearMethod


def _load_overlay_module(name):
    spec = importlib.util.spec_from_file_location(name, OVERLAY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


direct_hook = _load_overlay_module("swiglu_direct_hook")


def _extension_swiglu(x, bf16_intermediate):
    extension_calls.append((x, bf16_intermediate))
    return (
        FakeTensor((x.shape[0], 17408), torch.int8),
        FakeTensor((x.shape[0],), torch.float32),
    )


class _ExtensionLoader:
    def exec_module(self, module):
        module.swiglu_dynamic_quant = _extension_swiglu


os.environ["PHASE5_EXTENSION_PATH"] = "/cpu-only/mock_swiglu_extension.so"
_real_spec_from_file_location = importlib.util.spec_from_file_location
_real_module_from_spec = importlib.util.module_from_spec
_custom_op_spec = _real_spec_from_file_location("swiglu_custom_op", OVERLAY / "swiglu_custom_op.py")
custom_op = _real_module_from_spec(_custom_op_spec)
sys.modules["swiglu_custom_op"] = custom_op
try:
    importlib.util.spec_from_file_location = lambda *args, **kwargs: types.SimpleNamespace(
        loader=_ExtensionLoader()
    )
    importlib.util.module_from_spec = lambda spec: types.ModuleType("swiglu_dynamic_quant_ext")
    with contextlib.redirect_stderr(io.StringIO()):
        _custom_op_spec.loader.exec_module(custom_op)
finally:
    importlib.util.spec_from_file_location = _real_spec_from_file_location
    importlib.util.module_from_spec = _real_module_from_spec


class FakeAscendSiluAndMul(SiluAndMul):
    def __init__(self):
        self.calls = 0

    def __call__(self, gate_up):
        self.calls += 1
        return FakeTensor((gate_up.shape[0], gate_up.shape[1] // 2), gate_up.dtype)


class FakeGateUpProj:
    def __call__(self, x):
        return FakeTensor((x.shape[0], 34816), torch.bfloat16), None


class FakeDownProj:
    def __init__(self):
        self.quant_method = types.SimpleNamespace(
            quant_method=AscendW8A8DynamicLinearMethod()
        )
        self.weight = FakeTensor((17408, 4096), torch.int8)
        self.weight_scale = FakeTensor((4096,), torch.bfloat16)
        self.bias = None
        self.tp_rank = 0
        self.tp_size = 1
        self.reduce_results = True
        self.skip_bias_add = False
        self.input_is_parallel = True
        self.custom_op = None
        self.fallback_calls = 0

    def __call__(self, x):
        self.fallback_calls += 1
        self.fallback_input = x
        return FakeTensor((x.shape[0], 4096), x.dtype), None


class FakeQwen2MoeMLP:
    def __init__(self):
        self.gate_up_proj = FakeGateUpProj()
        self.act_fn = FakeAscendSiluAndMul()
        self.down_proj = FakeDownProj()
        self.expert_gate = None

    def forward(self, x):
        raise AssertionError("stock forward must only run for an expert gate")

    def __call__(self, x):
        return self.forward(x)


direct_hook.install(FakeQwen2MoeMLP)


class SwigluDirectHookCpuTest(unittest.TestCase):
    def setUp(self):
        custom_op.call_count = 0
        custom_op.custom_op_called = False
        matmul_calls.clear()
        all_reduce_calls.clear()
        extension_calls.clear()
        cann_swiglu_calls.clear()
        cann_quant_calls.clear()
        direct_hook._guard_diagnostic_emitted = False
        self.mlp = FakeQwen2MoeMLP()

    def test_decode_uses_extension_and_prefill_uses_cann_inside_custom_op(self):
        self.assertFalse(custom_op.custom_op_called)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            for batch in (1, 8, 96):
                output = self.mlp(FakeTensor((batch, 4096), torch.bfloat16))
                self.assertEqual(output.shape, (batch, 4096))
                self.assertTrue(custom_op.custom_op_called)

        self.assertEqual(custom_op.call_count, 3)
        self.assertEqual(len(extension_calls), 3)
        self.assertTrue(all(flag is True for _, flag in extension_calls))
        self.assertEqual(len(matmul_calls), 3)
        self.assertEqual(self.mlp.act_fn.calls, 0)
        self.assertEqual(self.mlp.down_proj.fallback_calls, 0)
        self.assertEqual(stderr.getvalue().count("PHASE5_SWIGLU_DIRECT_CALL_ACTIVE"), 1)
        self.assertEqual(stderr.getvalue().count("PHASE5_SWIGLU_OP_CALLED"), 1)
        for batch, call in zip((1, 8, 96), matmul_calls):
            self.assertEqual(call.quantized_x.shape, (batch, 17408))
            self.assertEqual(call.quantized_x.dtype, torch.int8)
            self.assertEqual(call.pertoken_scale.shape, (batch,))
            self.assertEqual(call.pertoken_scale.dtype, torch.float32)
            self.assertIs(call.weight, self.mlp.down_proj.weight)
            self.assertIs(call.weight_scale, self.mlp.down_proj.weight_scale)
            self.assertIsNone(call.bias)
            self.assertEqual(call.output_dtype, torch.bfloat16)

        for batch in (509, 4096):
            output = self.mlp(FakeTensor((batch, 4096), torch.bfloat16))
            self.assertEqual(output.shape, (batch, 4096))
        self.assertEqual(self.mlp.act_fn.calls, 0)
        self.assertEqual(self.mlp.down_proj.fallback_calls, 0)
        self.assertEqual(custom_op.call_count, 5)
        self.assertEqual(len(extension_calls), 3)
        self.assertEqual(len(matmul_calls), 5)
        self.assertEqual([x.shape[0] for x in cann_swiglu_calls], [509, 4096])
        self.assertEqual([x.shape for x, _ in cann_quant_calls], [(509, 17408), (4096, 17408)])
        self.assertTrue(all(dst_type is torch.int8 for _, dst_type in cann_quant_calls))
        self.assertTrue(custom_op.custom_op_called)

    def test_bias_and_tensor_parallel_all_reduce_match_stock(self):
        bias = FakeTensor((4096,), torch.bfloat16)
        self.mlp.down_proj.bias = bias
        self.mlp.down_proj.tp_size = 2
        self.mlp.down_proj.tp_rank = 0
        self.mlp(FakeTensor((1, 4096), torch.bfloat16))
        self.assertIs(matmul_calls[-1].bias, bias)
        self.assertEqual(len(all_reduce_calls), 1)

        rank_one = FakeQwen2MoeMLP()
        rank_one.down_proj.bias = bias
        rank_one.down_proj.tp_size = 2
        rank_one.down_proj.tp_rank = 1
        rank_one(FakeTensor((1, 4096), torch.bfloat16))
        self.assertIsNone(matmul_calls[-1].bias)
        self.assertEqual(len(all_reduce_calls), 2)

    def test_smooth_scale_falls_back(self):
        self.mlp.down_proj.smooth_scale = FakeTensor((17408,), torch.bfloat16)
        self.mlp(FakeTensor((8, 4096), torch.bfloat16))
        self.assertFalse(custom_op.custom_op_called)
        self.assertEqual(self.mlp.act_fn.calls, 1)
        self.assertEqual(self.mlp.down_proj.fallback_calls, 1)
        self.assertEqual(len(matmul_calls), 0)

    def test_fake_registration_does_not_count_as_execution(self):
        self.assertEqual(
            {namespace for namespace, _, _, _ in registrations},
            {"haidass_teacher", "vllm"},
        )
        quantized, scale = custom_op.swiglu_dynamic_quant_fake(
            FakeTensor((96, 34816), torch.bfloat16)
        )
        self.assertEqual(quantized.shape, (96, 17408))
        self.assertEqual(scale.shape, (96,))
        self.assertFalse(custom_op.custom_op_called)
        self.assertEqual(custom_op.call_count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
