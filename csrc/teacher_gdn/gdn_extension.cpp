#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "gdn_launch.h"

namespace {

void CheckDevice(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
}

void CheckDtype(const at::Tensor& tensor, at::ScalarType dtype, const char* name)
{
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype");
}

std::vector<at::Tensor> GdnDecodePrepare(
    at::Tensor mixedQkv, at::Tensor a, at::Tensor b,
    at::Tensor aLog, at::Tensor dtBias)
{
    for (const auto* item : {&mixedQkv, &a, &b, &aLog, &dtBias}) {
        CheckDevice(*item, "input");
    }
    CheckDtype(mixedQkv, at::kBFloat16, "mixed_qkv");
    CheckDtype(a, at::kBFloat16, "a");
    CheckDtype(b, at::kBFloat16, "b");
    CheckDtype(aLog, at::kFloat, "A_log");
    CheckDtype(dtBias, at::kBFloat16, "dt_bias");
    const int64_t numVHeads = aLog.numel();
    TORCH_CHECK(numVHeads > 0 && numVHeads <= 48, "V head count must be in [1, 48]");
    TORCH_CHECK(mixedQkv.dim() == 2 && mixedQkv.size(1) % 128 == 0 && mixedQkv.is_contiguous(),
                "mixed_qkv must be contiguous with a multiple-of-128 row size");
    const int64_t numKHeads = (mixedQkv.size(1) / 128 - numVHeads) / 2;
    TORCH_CHECK(numKHeads > 0 && numKHeads <= 16 &&
                (2 * numKHeads + numVHeads) * 128 == mixedQkv.size(1),
                "mixed_qkv has an invalid packed K/V head layout");
    TORCH_CHECK(a.dim() >= 2 && b.sizes() == a.sizes(), "a and b must have matching shapes");
    TORCH_CHECK(a.size(-1) == numVHeads && a.stride(-1) == 1 && b.stride(-1) == 1,
                "a and b must have contiguous values per token");
    const int64_t tokens = mixedQkv.size(0);
    TORCH_CHECK(tokens > 0 && tokens <= 96, "token count must be in [1, 96]");
    TORCH_CHECK(a.size(-2) == tokens && a.numel() == tokens * numVHeads,
                "a and b must contain one row per mixed_qkv token");
    TORCH_CHECK(a.stride(-2) == b.stride(-2) && a.stride(-2) > 0 &&
                a.stride(-2) <= UINT32_MAX, "a and b must have one shared positive row stride");
    TORCH_CHECK(aLog.is_contiguous(), "A_log must be contiguous");
    TORCH_CHECK(dtBias.is_contiguous() && dtBias.numel() == numVHeads,
                "dt_bias must contain one contiguous BF16 value per V head");

    auto query = at::empty({tokens, numKHeads, 128}, mixedQkv.options());
    auto key = at::empty({tokens, numKHeads, 128}, mixedQkv.options());
    auto value = at::empty({tokens, numVHeads, 128}, mixedQkv.options());
    auto g = at::empty({tokens, numVHeads}, aLog.options());
    auto beta = at::empty({tokens, numVHeads}, b.options());
    auto actualSeqLengths = at::empty({128}, aLog.options().dtype(at::kInt));
    LaunchGdnDecodePrepare(
        mixedQkv.data_ptr(), a.data_ptr(), b.data_ptr(), aLog.data_ptr(), dtBias.data_ptr(),
        query.data_ptr(), key.data_ptr(), value.data_ptr(), g.data_ptr(), beta.data_ptr(),
        actualSeqLengths.data_ptr(), static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(a.stride(-2)), static_cast<uint32_t>(numKHeads),
        static_cast<uint32_t>(numVHeads),
        c10_npu::getCurrentNPUStream(mixedQkv.device().index()).stream());
    return {query, key, value, g, beta, actualSeqLengths.narrow(0, 0, tokens + 1)};
}

std::vector<at::Tensor> GdnDecodePrepareFloat(
    at::Tensor mixedQkv, at::Tensor a, at::Tensor b,
    at::Tensor aLog, at::Tensor dtBias)
{
    for (const auto* item : {&mixedQkv, &a, &b, &aLog, &dtBias}) {
        CheckDevice(*item, "input");
        CheckDtype(*item, at::kFloat, "FP32 input");
    }
    const int64_t numVHeads = aLog.numel();
    TORCH_CHECK(numVHeads > 0 && numVHeads <= 48, "V head count must be in [1, 48]");
    TORCH_CHECK(mixedQkv.dim() == 2 && mixedQkv.size(1) % 128 == 0 && mixedQkv.is_contiguous(),
                "mixed_qkv must be contiguous with a multiple-of-128 row size");
    const int64_t numKHeads = (mixedQkv.size(1) / 128 - numVHeads) / 2;
    TORCH_CHECK(numKHeads > 0 && numKHeads <= 16 &&
                (2 * numKHeads + numVHeads) * 128 == mixedQkv.size(1),
                "mixed_qkv has an invalid packed K/V head layout");
    TORCH_CHECK(a.dim() >= 2 && b.sizes() == a.sizes(), "a and b must have matching shapes");
    TORCH_CHECK(a.size(-1) == numVHeads && a.stride(-1) == 1 && b.stride(-1) == 1,
                "a and b must have contiguous values per token");
    const int64_t tokens = mixedQkv.size(0);
    TORCH_CHECK(tokens > 0 && tokens <= 96, "token count must be in [1, 96]");
    TORCH_CHECK(a.size(-2) == tokens && a.numel() == tokens * numVHeads,
                "a and b must contain one row per mixed_qkv token");
    TORCH_CHECK(a.stride(-2) == b.stride(-2) && a.stride(-2) > 0 &&
                a.stride(-2) <= UINT32_MAX, "a and b must have one shared positive row stride");
    TORCH_CHECK(aLog.is_contiguous(), "A_log must be contiguous");
    TORCH_CHECK(dtBias.is_contiguous() && dtBias.numel() == numVHeads,
                "dt_bias must contain one contiguous FP32 value per V head");

    auto query = at::empty({tokens, numKHeads, 128}, mixedQkv.options());
    auto key = at::empty({tokens, numKHeads, 128}, mixedQkv.options());
    auto value = at::empty({tokens, numVHeads, 128}, mixedQkv.options());
    auto g = at::empty({tokens, numVHeads}, aLog.options());
    auto beta = at::empty({tokens, numVHeads}, b.options());
    auto actualSeqLengths = at::empty({128}, aLog.options().dtype(at::kInt));
    LaunchGdnDecodePrepareFloat(
        mixedQkv.data_ptr(), a.data_ptr(), b.data_ptr(), aLog.data_ptr(), dtBias.data_ptr(),
        query.data_ptr(), key.data_ptr(), value.data_ptr(), g.data_ptr(), beta.data_ptr(),
        actualSeqLengths.data_ptr(), static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(a.stride(-2)), static_cast<uint32_t>(numKHeads),
        static_cast<uint32_t>(numVHeads),
        c10_npu::getCurrentNPUStream(mixedQkv.device().index()).stream());
    return {query, key, value, g, beta, actualSeqLengths.narrow(0, 0, tokens + 1)};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("gdn_decode_prepare", &GdnDecodePrepare);
    module.def("gdn_decode_prepare_fp32", &GdnDecodePrepareFloat);
}
