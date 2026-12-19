#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "haidass_launch.h"

namespace {

void CheckFloat(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat, name, " must be float32");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckBfloat16(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, name, " must be bfloat16");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckFloatOrBfloat16(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat || tensor.scalar_type() == at::kBFloat16,
                name, " must be float32 or bfloat16");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckInt64(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kLong, name, " must be int64");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckBool(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kBool, name, " must be bool");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckQkvArguments(
    const at::Tensor& raw, const at::Tensor& canon, const at::Tensor& qNorm,
    const at::Tensor& kNorm, const at::Tensor& cos, const at::Tensor& sin,
    const at::Tensor& v0, const at::Tensor& valueMix, const at::Tensor& m1,
    const at::Tensor& m2)
{
    CheckFloat(raw, "raw");
    CheckFloat(canon, "canon");
    CheckFloat(qNorm, "q_norm");
    CheckFloat(kNorm, "k_norm");
    CheckFloat(cos, "cos");
    CheckFloat(sin, "sin");
    CheckFloat(v0, "v0");
    CheckFloat(valueMix, "value_mix");
    CheckFloat(m1, "m1");
    CheckFloat(m2, "m2");
    TORCH_CHECK(raw.size(-1) == 1536, "raw last dimension must be 1536");
    TORCH_CHECK(canon.numel() == 1536 * 3, "canon must contain [1536, 3]");
    TORCH_CHECK(qNorm.numel() == 512 && kNorm.numel() == 512,
                "Q/K norm weights must contain 512 values");
    TORCH_CHECK(valueMix.numel() == 2, "value_mix must contain two values");
    TORCH_CHECK(cos.numel() == raw.numel() / 1536 * 16 &&
                sin.numel() == raw.numel() / 1536 * 16,
                "cos/sin must contain 16 values per token row");
    TORCH_CHECK(v0.numel() == raw.numel() / 3, "v0 must contain 512 values per token row");
    TORCH_CHECK(m1.numel() == raw.numel() / 1536 && m2.numel() == raw.numel() / 1536,
                "masks must contain one value per token row");
}

void CheckPackedQkvArgumentsBf16(
    const at::Tensor& raw, const at::Tensor& canon, const at::Tensor& qNorm,
    const at::Tensor& kNorm, const at::Tensor& cos, const at::Tensor& sin,
    const at::Tensor& v0, const at::Tensor& valueMix, const at::Tensor& m1,
    const at::Tensor& m2)
{
    CheckBfloat16(raw, "raw");
    CheckBfloat16(v0, "v0");
    CheckFloat(canon, "canon");
    CheckFloat(qNorm, "q_norm");
    CheckFloat(kNorm, "k_norm");
    CheckFloat(cos, "cos");
    CheckFloat(sin, "sin");
    CheckFloat(valueMix, "value_mix");
    CheckFloat(m1, "m1");
    CheckFloat(m2, "m2");
    TORCH_CHECK(raw.size(-1) == 1536, "raw last dimension must be 1536");
    TORCH_CHECK(canon.numel() == 1536 * 3, "canon must contain [1536, 3]");
    TORCH_CHECK(qNorm.numel() == 512 && kNorm.numel() == 512,
                "Q/K norm weights must contain 512 values");
    TORCH_CHECK(valueMix.numel() == 2, "value_mix must contain two values");
    TORCH_CHECK(cos.numel() == raw.numel() / 1536 * 16 &&
                sin.numel() == raw.numel() / 1536 * 16,
                "cos/sin must contain 16 values per token row");
    TORCH_CHECK(v0.numel() == raw.numel() / 3, "v0 must contain 512 values per token row");
    TORCH_CHECK(m1.numel() == raw.numel() / 1536 && m2.numel() == raw.numel() / 1536,
                "masks must contain one value per token row");
}

at::Tensor DecodeQkvPost(
    at::Tensor raw, at::Tensor history, at::Tensor canon, at::Tensor qNorm,
    at::Tensor kNorm, at::Tensor cos, at::Tensor sin, at::Tensor v0,
    at::Tensor valueMix, at::Tensor m1, at::Tensor m2, double eps,
    bool firstLayer)
{
    CheckQkvArguments(raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2);
    CheckFloat(history, "history");
    TORCH_CHECK(raw.dim() == 2 || (raw.dim() == 3 && raw.size(1) == 1),
                "decode raw must be [B, 1536] or [B, 1, 1536]");
    const uint32_t rows = raw.size(0);
    TORCH_CHECK(history.numel() == rows * 2 * 1536,
                "history must contain [B, 2, 1536]");
    at::Tensor output = at::empty_like(raw);
    LaunchDecodeQkvPost(
        raw.data_ptr(), history.data_ptr(), canon.data_ptr(), qNorm.data_ptr(),
        kNorm.data_ptr(), cos.data_ptr(), sin.data_ptr(), v0.data_ptr(),
        valueMix.data_ptr(), m1.data_ptr(), m2.data_ptr(), output.data_ptr(),
        rows, static_cast<float>(eps), firstLayer,
        c10_npu::getCurrentNPUStream(raw.device().index()).stream());
    return output;
}

at::Tensor DecodeQkvPostBf16(
    at::Tensor raw, at::Tensor history, at::Tensor canon, at::Tensor qNorm,
    at::Tensor kNorm, at::Tensor cos, at::Tensor sin, at::Tensor v0,
    at::Tensor valueMix, at::Tensor m1, at::Tensor m2, double eps,
    bool firstLayer)
{
    CheckBfloat16(raw, "raw");
    CheckBfloat16(history, "history");
    CheckBfloat16(canon, "canon");
    CheckBfloat16(qNorm, "q_norm");
    CheckBfloat16(kNorm, "k_norm");
    CheckFloat(cos, "cos");
    CheckFloat(sin, "sin");
    CheckBfloat16(v0, "v0");
    CheckBfloat16(valueMix, "value_mix");
    CheckFloat(m1, "m1");
    CheckFloat(m2, "m2");
    TORCH_CHECK(raw.dim() == 2 || (raw.dim() == 3 && raw.size(1) == 1),
                "decode raw must be [B, 1536] or [B, 1, 1536]");
    const uint32_t rows = raw.size(0);
    TORCH_CHECK(raw.size(-1) == 1536 && history.numel() == rows * 2 * 1536,
                "history must contain [B, 2, 1536]");
    TORCH_CHECK(canon.numel() == 1536 * 3, "canon must contain [3, 1536]");
    TORCH_CHECK(qNorm.numel() == 512 && kNorm.numel() == 512,
                "Q/K norm weights must contain 512 values");
    TORCH_CHECK(cos.numel() == rows * 16 && sin.numel() == rows * 16,
                "cos/sin must contain 16 values per token row");
    TORCH_CHECK(v0.numel() == rows * 512, "v0 must contain 512 values per row");
    TORCH_CHECK(valueMix.numel() == 2, "value_mix must contain two values");
    TORCH_CHECK(m1.numel() == rows && m2.numel() == rows,
                "masks must contain one value per token row");
    at::Tensor output = at::empty_like(raw);
    LaunchDecodeQkvPostBf16(
        raw.data_ptr(), history.data_ptr(), canon.data_ptr(), qNorm.data_ptr(),
        kNorm.data_ptr(), cos.data_ptr(), sin.data_ptr(), v0.data_ptr(),
        valueMix.data_ptr(), m1.data_ptr(), m2.data_ptr(), output.data_ptr(),
        rows, static_cast<float>(eps), firstLayer,
        c10_npu::getCurrentNPUStream(raw.device().index()).stream());
    return output;
}

at::Tensor DecodeQkvPostKvCacheBf16(
    at::Tensor raw, at::Tensor history, at::Tensor canon, at::Tensor qNorm,
    at::Tensor kNorm, at::Tensor cos, at::Tensor sin, at::Tensor v0,
    at::Tensor valueMix, at::Tensor m1, at::Tensor m2, at::Tensor ropePos,
    at::Tensor kCache, at::Tensor vCache, at::Tensor stepPos, double eps, bool firstLayer)
{
    CheckBfloat16(raw, "raw");
    CheckBfloat16(history, "history");
    CheckBfloat16(canon, "canon");
    CheckBfloat16(qNorm, "q_norm");
    CheckBfloat16(kNorm, "k_norm");
    CheckFloat(cos, "cos");
    CheckFloat(sin, "sin");
    CheckBfloat16(v0, "v0");
    CheckBfloat16(valueMix, "value_mix");
    CheckFloat(m1, "m1");
    CheckFloat(m2, "m2");
    CheckBfloat16(kCache, "k_cache");
    CheckBfloat16(vCache, "v_cache");
    CheckInt64(ropePos, "rope_pos");
    CheckInt64(stepPos, "step_pos");
    TORCH_CHECK(raw.dim() == 2 || (raw.dim() == 3 && raw.size(1) == 1),
                "decode raw must be [B, 1536] or [B, 1, 1536]");
    const uint32_t rows = raw.size(0);
    TORCH_CHECK(raw.size(-1) == 1536 && history.numel() == rows * 2 * 1536,
                "history must contain [B, 2, 1536]");
    TORCH_CHECK(canon.numel() == 1536 * 3, "canon must contain [3, 1536]");
    TORCH_CHECK(qNorm.numel() == 512 && kNorm.numel() == 512,
                "Q/K norm weights must contain 512 values");
    TORCH_CHECK(cos.dim() == 2 && sin.sizes() == cos.sizes() && cos.size(1) == 16,
                "cos/sin tables must both be [positions, 16]");
    TORCH_CHECK(ropePos.numel() == rows, "rope_pos must contain one position per row");
    TORCH_CHECK(v0.numel() == rows * 512, "v0 must contain 512 values per row");
    TORCH_CHECK(valueMix.numel() == 2, "value_mix must contain two values");
    TORCH_CHECK(m1.numel() == rows && m2.numel() == rows,
                "masks must contain one value per token row");
    TORCH_CHECK(stepPos.numel() == 1, "step_pos must be a one-element NPU tensor");
    TORCH_CHECK(kCache.dim() == 4 && kCache.sizes() == vCache.sizes() &&
                kCache.size(0) == rows && kCache.size(1) == 8 &&
                kCache.size(2) > 0 && kCache.size(3) == 64,
                "K/V caches must both be [B, 8, max_len, 64]");
    const uint32_t maxLen = kCache.size(2);
    at::Tensor output = at::empty({rows, 8, 1, 64}, raw.options());
    LaunchDecodeQkvPostKvCacheBf16(
        raw.data_ptr(), history.data_ptr(), canon.data_ptr(), qNorm.data_ptr(),
        kNorm.data_ptr(), cos.data_ptr(), sin.data_ptr(), v0.data_ptr(),
        valueMix.data_ptr(), m1.data_ptr(), m2.data_ptr(), output.data_ptr(),
        kCache.data_ptr(), vCache.data_ptr(), ropePos.data_ptr(), stepPos.data_ptr(),
        rows, maxLen, static_cast<float>(eps), firstLayer,
        c10_npu::getCurrentNPUStream(raw.device().index()).stream());
    return output;
}

at::Tensor HeadGateBf16(at::Tensor attention, at::Tensor gate)
{
    CheckBfloat16(attention, "attention");
    CheckBfloat16(gate, "gate");
    TORCH_CHECK(attention.numel() % 512 == 0, "attention must contain rows of 512 values");
    const uint32_t rows = attention.numel() / 512;
    TORCH_CHECK(gate.numel() == rows * 8, "gate must contain eight logits per row");
    at::Tensor output = at::empty_like(attention);
    LaunchHeadGateBf16(
        attention.data_ptr(), gate.data_ptr(), output.data_ptr(), rows,
        c10_npu::getCurrentNPUStream(attention.device().index()).stream());
    return output;
}

std::vector<at::Tensor> HeadGateBackwardBf16(
    at::Tensor attention, at::Tensor gate, at::Tensor gradOutput)
{
    CheckBfloat16(attention, "attention");
    CheckBfloat16(gate, "gate");
    CheckBfloat16(gradOutput, "grad_output");
    TORCH_CHECK(attention.numel() % 512 == 0, "attention must contain rows of 512 values");
    const uint32_t rows = attention.numel() / 512;
    TORCH_CHECK(gate.numel() == rows * 8, "gate must contain eight logits per row");
    TORCH_CHECK(gradOutput.sizes() == attention.sizes(), "grad_output must match attention");
    at::Tensor dAttention = at::empty_like(attention);
    at::Tensor dGateStorage = at::empty({rows * 8 + 16}, gate.options());
    at::Tensor dGate = dGateStorage.slice(0, 0, rows * 8).view_as(gate);
    LaunchHeadGateBackwardBf16(
        attention.data_ptr(), gate.data_ptr(), gradOutput.data_ptr(),
        dAttention.data_ptr(), dGate.data_ptr(), rows,
        c10_npu::getCurrentNPUStream(attention.device().index()).stream());
    return {dAttention, dGate};
}

std::vector<at::Tensor> ResidualRmsNormBf16(
    at::Tensor residual, at::Tensor update, at::Tensor weight, double eps)
{
    CheckBfloat16(residual, "residual");
    CheckBfloat16(update, "update");
    CheckBfloat16(weight, "weight");
    TORCH_CHECK(residual.sizes() == update.sizes() && residual.numel() % 512 == 0,
                "residual/update must have matching shapes with rows of 512 values");
    const uint32_t rows = residual.numel() / 512;
    TORCH_CHECK(weight.numel() == 512, "weight must contain 512 values");
    at::Tensor sum = at::empty_like(residual);
    at::Tensor norm = at::empty_like(residual);
    LaunchResidualRmsNormBf16(
        residual.data_ptr(), update.data_ptr(), weight.data_ptr(),
        sum.data_ptr(), norm.data_ptr(), rows, static_cast<float>(eps),
        c10_npu::getCurrentNPUStream(residual.device().index()).stream());
    return {sum, norm};
}

std::vector<at::Tensor> ResidualRmsNormTrainFwd(
    at::Tensor residual, at::Tensor update, at::Tensor weight, double eps)
{
    CheckFloat(residual, "residual");
    CheckFloatOrBfloat16(update, "update");
    CheckFloat(weight, "weight");
    TORCH_CHECK(residual.dim() >= 1 && residual.size(-1) == 512 &&
                residual.sizes() == update.sizes() && residual.numel() > 0,
                "residual/update must have matching nonempty shapes with width 512");
    TORCH_CHECK(weight.numel() == 512, "weight must contain 512 values");
    const uint32_t rows = residual.numel() / 512;
    at::Tensor sum = at::empty_like(residual);
    at::Tensor norm = at::empty(residual.sizes(), residual.options().dtype(at::kBFloat16));
    at::Tensor invRms = at::empty({rows}, residual.options());
    const bool floatVerification = update.scalar_type() == at::kFloat;
    at::Tensor normFloat = floatVerification ?
        at::empty_like(residual) : at::empty({0}, residual.options());
    LaunchResidualRmsNormTrainFwd(
        residual.data_ptr(), update.data_ptr(), weight.data_ptr(),
        sum.data_ptr(), norm.data_ptr(), invRms.data_ptr(), normFloat.data_ptr(), rows,
        static_cast<float>(eps), update.scalar_type() == at::kBFloat16,
        c10_npu::getCurrentNPUStream(residual.device().index()).stream());
    if (floatVerification) {
        return {sum, norm, invRms, normFloat};
    }
    return {sum, norm, invRms};
}

std::vector<at::Tensor> ResidualRmsNormTrainBwd(
    at::Tensor dNormOutput, at::Tensor dSumUpstream, at::Tensor sumOutput,
    at::Tensor invRms, at::Tensor weight)
{
    CheckFloatOrBfloat16(dNormOutput, "d_norm_out");
    CheckFloat(dSumUpstream, "d_sum_upstream");
    CheckFloat(sumOutput, "sum_out");
    CheckFloat(invRms, "inv_rms");
    CheckFloat(weight, "weight");
    TORCH_CHECK(sumOutput.dim() >= 1 && sumOutput.size(-1) == 512 &&
                sumOutput.numel() > 0 && dNormOutput.sizes() == sumOutput.sizes() &&
                dSumUpstream.sizes() == sumOutput.sizes(),
                "backward matrices must have matching nonempty shapes with width 512");
    const uint32_t rows = sumOutput.numel() / 512;
    TORCH_CHECK(invRms.numel() == rows, "inv_rms must contain one value per row");
    TORCH_CHECK(weight.numel() == 512, "weight must contain 512 values");
    const uint32_t blocks = HaidassBlockCount((rows + 7) / 8);
    at::Tensor dSumTotal = at::empty_like(sumOutput);
    at::Tensor dWeightPartials = at::empty({blocks, 512}, sumOutput.options());
    at::Tensor dWeight = at::empty_like(weight);
    LaunchResidualRmsNormTrainBwd(
        dNormOutput.data_ptr(), dSumUpstream.data_ptr(), sumOutput.data_ptr(),
        invRms.data_ptr(), weight.data_ptr(), dSumTotal.data_ptr(),
        dWeightPartials.data_ptr(), dWeight.data_ptr(), rows,
        dNormOutput.scalar_type() == at::kBFloat16,
        c10_npu::getCurrentNPUStream(sumOutput.device().index()).stream());
    return {dSumTotal, dWeight};
}

std::vector<at::Tensor> PackedQkvPostFwd(
    at::Tensor raw, at::Tensor canon, at::Tensor qNorm, at::Tensor kNorm,
    at::Tensor cos, at::Tensor sin, at::Tensor v0, at::Tensor valueMix,
    at::Tensor m1, at::Tensor m2, double eps, bool firstLayer)
{
    CheckQkvArguments(raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2);
    TORCH_CHECK(raw.dim() == 3 && raw.size(2) == 1536,
                "packed raw must be [B, T, 1536]");
    const uint32_t batch = raw.size(0);
    const uint32_t tokens = raw.size(1);
    const uint32_t rows = batch * tokens;
    at::Tensor qOutput = at::empty({rows, 8, 64}, raw.options());
    at::Tensor kOutput = at::empty({rows, 8, 64}, raw.options());
    at::Tensor vOutput = at::empty({rows, 8, 64}, raw.options());
    at::Tensor invRms = at::empty({rows, 16}, canon.options());
    LaunchPackedQkvPostFwd(
        raw.data_ptr(), canon.data_ptr(), qNorm.data_ptr(), kNorm.data_ptr(),
        cos.data_ptr(), sin.data_ptr(), v0.data_ptr(), valueMix.data_ptr(),
        m1.data_ptr(), m2.data_ptr(), qOutput.data_ptr(), kOutput.data_ptr(),
        vOutput.data_ptr(), invRms.data_ptr(), rows, tokens, static_cast<float>(eps), firstLayer,
        c10_npu::getCurrentNPUStream(raw.device().index()).stream());
    return {qOutput, kOutput, vOutput, invRms};
}

std::vector<at::Tensor> PackedQkvPostBwd(
    at::Tensor raw, at::Tensor canon, at::Tensor qNorm, at::Tensor kNorm,
    at::Tensor cos, at::Tensor sin, at::Tensor v0, at::Tensor invRms, at::Tensor valueMix,
    at::Tensor m1, at::Tensor m2, at::Tensor gradQ, at::Tensor gradK,
    at::Tensor gradV, double eps, bool firstLayer)
{
    CheckQkvArguments(raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2);
    CheckFloat(invRms, "inv_rms");
    CheckFloat(gradQ, "grad_q");
    CheckFloat(gradK, "grad_k");
    CheckFloat(gradV, "grad_v");
    TORCH_CHECK(raw.dim() == 3 && raw.size(2) == 1536,
                "packed raw must be [B, T, 1536]");
    TORCH_CHECK(gradQ.numel() == raw.numel() / 3 && gradK.sizes() == gradQ.sizes() &&
                gradV.sizes() == gradQ.sizes(),
                "separate Q/K/V gradients must each contain raw.numel() / 3 values");
    const uint32_t batch = raw.size(0);
    const uint32_t tokens = raw.size(1);
    const uint32_t rows = batch * tokens;
    TORCH_CHECK(invRms.numel() == rows * 16, "inv_rms must contain 16 values per row");
    const uint32_t blocks = HaidassBlockCount(rows);
    at::Tensor dRaw = at::empty_like(raw);
    at::Tensor dCanon = at::empty_like(canon);
    at::Tensor dQNorm = at::empty_like(qNorm);
    at::Tensor dKNorm = at::empty_like(kNorm);
    at::Tensor dValueMix = at::empty_like(valueMix);
    at::Tensor dV0 = at::empty_like(v0);
    at::Tensor dCombined = at::empty_like(raw);
    at::Tensor partials = at::empty({blocks, 5640}, raw.options());
    LaunchPackedQkvPostBwd(
        raw.data_ptr(), canon.data_ptr(), qNorm.data_ptr(), kNorm.data_ptr(),
        cos.data_ptr(), sin.data_ptr(), v0.data_ptr(), invRms.data_ptr(), valueMix.data_ptr(),
        m1.data_ptr(), m2.data_ptr(), gradQ.data_ptr(), gradK.data_ptr(), gradV.data_ptr(),
        dRaw.data_ptr(),
        dCanon.data_ptr(), dQNorm.data_ptr(), dKNorm.data_ptr(),
        dValueMix.data_ptr(), dV0.data_ptr(), dCombined.data_ptr(),
        partials.data_ptr(), rows, tokens, static_cast<float>(eps), firstLayer,
        c10_npu::getCurrentNPUStream(raw.device().index()).stream());
    return {dRaw, dCanon, dQNorm, dKNorm, dValueMix, dV0};
}

std::vector<at::Tensor> PackedQkvPostFwdBf16(
    at::Tensor raw, at::Tensor canon, at::Tensor qNorm, at::Tensor kNorm,
    at::Tensor cos, at::Tensor sin, at::Tensor v0, at::Tensor valueMix,
    at::Tensor m1, at::Tensor m2, double eps, bool firstLayer)
{
    CheckPackedQkvArgumentsBf16(raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2);
    TORCH_CHECK(raw.dim() == 3 && raw.size(2) == 1536,
                "packed raw must be [B, T, 1536]");
    const uint32_t batch = raw.size(0);
    const uint32_t tokens = raw.size(1);
    const uint32_t rows = batch * tokens;
    at::Tensor qOutput = at::empty({rows, 8, 64}, raw.options());
    at::Tensor kOutput = at::empty({rows, 8, 64}, raw.options());
    at::Tensor vOutput = at::empty({rows, 8, 64}, raw.options());
    at::Tensor invRms = at::empty({rows, 16}, canon.options());
    LaunchPackedQkvPostFwdBf16(
        raw.data_ptr(), canon.data_ptr(), qNorm.data_ptr(), kNorm.data_ptr(),
        cos.data_ptr(), sin.data_ptr(), v0.data_ptr(), valueMix.data_ptr(),
        m1.data_ptr(), m2.data_ptr(), qOutput.data_ptr(), kOutput.data_ptr(),
        vOutput.data_ptr(), invRms.data_ptr(), rows, tokens, static_cast<float>(eps), firstLayer,
        c10_npu::getCurrentNPUStream(raw.device().index()).stream());
    return {qOutput, kOutput, vOutput, invRms};
}

std::vector<at::Tensor> PackedQkvPostBwdBf16(
    at::Tensor raw, at::Tensor canon, at::Tensor qNorm, at::Tensor kNorm,
    at::Tensor cos, at::Tensor sin, at::Tensor v0, at::Tensor invRms, at::Tensor valueMix,
    at::Tensor m1, at::Tensor m2, at::Tensor gradQ, at::Tensor gradK,
    at::Tensor gradV, double eps, bool firstLayer)
{
    CheckPackedQkvArgumentsBf16(raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2);
    CheckFloat(invRms, "inv_rms");
    CheckBfloat16(gradQ, "grad_q");
    CheckBfloat16(gradK, "grad_k");
    CheckBfloat16(gradV, "grad_v");
    TORCH_CHECK(raw.dim() == 3 && raw.size(2) == 1536,
                "packed raw must be [B, T, 1536]");
    TORCH_CHECK(gradQ.numel() == raw.numel() / 3 && gradK.sizes() == gradQ.sizes() &&
                gradV.sizes() == gradQ.sizes(),
                "separate Q/K/V gradients must each contain raw.numel() / 3 values");
    const uint32_t batch = raw.size(0);
    const uint32_t tokens = raw.size(1);
    const uint32_t rows = batch * tokens;
    TORCH_CHECK(invRms.numel() == rows * 16, "inv_rms must contain 16 values per row");
    const uint32_t blocks = HaidassBlockCount(rows);
    at::Tensor dRaw = at::empty_like(raw);
    at::Tensor dCanon = at::empty_like(canon);
    at::Tensor dQNorm = at::empty_like(qNorm);
    at::Tensor dKNorm = at::empty_like(kNorm);
    at::Tensor dValueMix = at::empty_like(valueMix);
    at::Tensor dV0 = at::empty_like(v0);
    at::Tensor dCombined = at::empty_like(raw);
    at::Tensor partials = at::empty({blocks, 5640}, canon.options());
    LaunchPackedQkvPostBwdBf16(
        raw.data_ptr(), canon.data_ptr(), qNorm.data_ptr(), kNorm.data_ptr(),
        cos.data_ptr(), sin.data_ptr(), v0.data_ptr(), invRms.data_ptr(), valueMix.data_ptr(),
        m1.data_ptr(), m2.data_ptr(), gradQ.data_ptr(), gradK.data_ptr(), gradV.data_ptr(),
        dRaw.data_ptr(),
        dCanon.data_ptr(), dQNorm.data_ptr(), dKNorm.data_ptr(),
        dValueMix.data_ptr(), dV0.data_ptr(), dCombined.data_ptr(),
        partials.data_ptr(), rows, tokens, static_cast<float>(eps), firstLayer,
        c10_npu::getCurrentNPUStream(raw.device().index()).stream());
    return {dRaw, dCanon, dQNorm, dKNorm, dValueMix, dV0};
}

void CheckNgramArguments(
    const at::Tensor& tail, const at::Tensor& bounds, const at::Tensor& token,
    const at::Tensor& boundary, const at::Tensor& bigramKeys,
    const at::Tensor& bigramRows, const at::Tensor& trigramKeys,
    const at::Tensor& trigramRows, const at::Tensor& table)
{
    CheckInt64(tail, "tail");
    CheckBool(bounds, "bounds");
    CheckInt64(token, "token");
    CheckBool(boundary, "boundary");
    CheckInt64(bigramKeys, "bigram_keys");
    CheckInt64(bigramRows, "bigram_rows");
    CheckInt64(trigramKeys, "trigram_keys");
    CheckInt64(trigramRows, "trigram_rows");
    CheckFloat(table, "table");
    const uint32_t batch = token.numel();
    TORCH_CHECK(tail.numel() == batch * 2 && bounds.numel() == batch * 2,
                "tail/bounds must contain [B, 2]");
    TORCH_CHECK(boundary.numel() == batch, "boundary must contain B values");
    TORCH_CHECK(table.dim() == 2 && table.size(1) == 64,
                "table must be [rows, 64]");
}

at::Tensor NgramLookup(
    at::Tensor tail, at::Tensor bounds, at::Tensor token, at::Tensor boundary,
    at::Tensor bigramKeys, at::Tensor bigramRows, at::Tensor trigramKeys,
    at::Tensor trigramRows, at::Tensor table, int64_t vocab)
{
    CheckNgramArguments(tail, bounds, token, boundary, bigramKeys, bigramRows,
                        trigramKeys, trigramRows, table);
    const uint32_t batch = token.numel();
    at::Tensor output = at::empty({batch, 64}, table.options());
    LaunchNgramLookup(
        tail.data_ptr(), bounds.data_ptr(), token.data_ptr(), boundary.data_ptr(),
        bigramKeys.data_ptr(), bigramRows.data_ptr(), trigramKeys.data_ptr(),
        trigramRows.data_ptr(), table.data_ptr(), output.data_ptr(), batch,
        bigramKeys.numel(), trigramKeys.numel(), vocab,
        c10_npu::getCurrentNPUStream(table.device().index()).stream());
    return output;
}

std::vector<at::Tensor> NgramLookupTrain(
    at::Tensor tail, at::Tensor bounds, at::Tensor token, at::Tensor boundary,
    at::Tensor bigramKeys, at::Tensor bigramRows, at::Tensor trigramKeys,
    at::Tensor trigramRows, at::Tensor table, int64_t vocab)
{
    CheckNgramArguments(tail, bounds, token, boundary, bigramKeys, bigramRows,
                        trigramKeys, trigramRows, table);
    const uint32_t batch = token.numel();
    at::Tensor output = at::empty({batch, 64}, table.options());
    at::Tensor selectedRows = at::empty({batch}, token.options());
    LaunchNgramLookupTrain(
        tail.data_ptr(), bounds.data_ptr(), token.data_ptr(), boundary.data_ptr(),
        bigramKeys.data_ptr(), bigramRows.data_ptr(), trigramKeys.data_ptr(),
        trigramRows.data_ptr(), table.data_ptr(), output.data_ptr(),
        selectedRows.data_ptr(), batch, bigramKeys.numel(), trigramKeys.numel(),
        vocab, c10_npu::getCurrentNPUStream(table.device().index()).stream());
    return {output, selectedRows};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("haidass_decode_qkv_post_ascendc", &DecodeQkvPost);
    module.def("haidass_decode_qkv_post_bf16_ascendc", &DecodeQkvPostBf16);
    module.def("haidass_decode_qkv_post_kvcache_bf16_ascendc", &DecodeQkvPostKvCacheBf16);
    module.def("haidass_head_gate_bf16_ascendc", &HeadGateBf16);
    module.def("haidass_head_gate_bwd_bf16_ascendc", &HeadGateBackwardBf16);
    module.def("haidass_residual_rms_norm_bf16_ascendc", &ResidualRmsNormBf16);
    module.def("haidass_residual_rms_norm_train_fwd_ascendc", &ResidualRmsNormTrainFwd);
    module.def("haidass_residual_rms_norm_train_bwd_ascendc", &ResidualRmsNormTrainBwd);
    module.def("haidass_packed_qkv_post_fwd_ascendc", &PackedQkvPostFwd);
    module.def("haidass_packed_qkv_post_bwd_ascendc", &PackedQkvPostBwd);
    module.def("haidass_packed_qkv_post_fwd_bf16_ascendc", &PackedQkvPostFwdBf16);
    module.def("haidass_packed_qkv_post_bwd_bf16_ascendc", &PackedQkvPostBwdBf16);
    module.def("haidass_ngram_lookup_ascendc", &NgramLookup);
    module.def("haidass_ngram_lookup_train_ascendc", &NgramLookupTrain);
}
