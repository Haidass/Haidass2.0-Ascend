#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "swiglu_launch.h"

namespace {
constexpr int64_t INPUT_WIDTH = 34816;
constexpr int64_t HALF_WIDTH = INPUT_WIDTH / 2;
constexpr int64_t MAX_ROWS = 4096;

std::vector<at::Tensor> SwigluDynamicQuant(at::Tensor x, bool bf16Intermediate)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1,
                "x must be an NPU tensor");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be BF16");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous rank-2 tensor");
    TORCH_CHECK(x.size(1) == INPUT_WIDTH, "x must have shape [B, 34816]");
    const int64_t rows = x.size(0);
    TORCH_CHECK(rows >= 1 && rows <= MAX_ROWS, "B must be in [1, 4096]");

    auto y = at::empty({rows, HALF_WIDTH}, x.options().dtype(at::kChar));
    auto scale = at::empty({rows}, x.options().dtype(at::kFloat));
    LaunchSwigluDynamicQuant(
        x.data_ptr(), y.data_ptr(), scale.data_ptr(), static_cast<uint32_t>(rows),
        bf16Intermediate, c10_npu::getCurrentNPUStream(x.device().index()).stream());
    return {y, scale};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("swiglu_dynamic_quant", &SwigluDynamicQuant,
               pybind11::arg("x"), pybind11::arg("bf16_intermediate") = true);
}
