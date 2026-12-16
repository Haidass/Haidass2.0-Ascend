#include "haidass_launch.h"

#define GM_ADDR __gm__ uint8_t*

extern "C" __global__ __aicore__ void haidass_decode_qkv_post_kernel(
    GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
    GM_ADDR m2, GM_ADDR output, uint32_t rows, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_decode_qkv_post_bf16_kernel(
    GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
    GM_ADDR m2, GM_ADDR output, uint32_t rows, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_decode_qkv_post_kvcache_bf16_kernel(
    GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
    GM_ADDR m2, GM_ADDR output, GM_ADDR kCache, GM_ADDR vCache, GM_ADDR ropePos,
    GM_ADDR stepPos, uint32_t rows, uint32_t maxLen, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_head_gate_bf16_kernel(
    GM_ADDR attention, GM_ADDR gate, GM_ADDR output, uint32_t rows);

extern "C" __global__ __aicore__ void haidass_head_gate_bwd_bf16_kernel(
    GM_ADDR attention, GM_ADDR gate, GM_ADDR gradOutput,
    GM_ADDR dAttention, GM_ADDR dGate, uint32_t rows);

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_bf16_kernel(
    GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR sumOutput,
    GM_ADDR normOutput, uint32_t rows, float eps);

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_train_fwd_kernel(
    GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR sumOutput,
    GM_ADDR normOutput, GM_ADDR invRmsOutput, GM_ADDR normFloatOutput,
    uint32_t rows, float eps, uint32_t updateBf16);

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_train_bwd_kernel(
    GM_ADDR dNormOutput, GM_ADDR dSumUpstream, GM_ADDR sumOutput, GM_ADDR invRms,
    GM_ADDR weight, GM_ADDR dSumTotal, GM_ADDR dWeightPartials, uint32_t rows,
    uint32_t gradBf16);

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_train_reduce_kernel(
    GM_ADDR partials, GM_ADDR dWeight, uint32_t blocks);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_fwd_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR qOutput, GM_ADDR kOutput, GM_ADDR vOutput, GM_ADDR invRms,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_fwd_bf16_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR qOutput, GM_ADDR kOutput, GM_ADDR vOutput, GM_ADDR invRms,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_bwd_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR invRms, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR gradQ, GM_ADDR gradK, GM_ADDR gradV,
    GM_ADDR dCombined, GM_ADDR dV0, GM_ADDR partials,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_bwd_bf16_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR invRms, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR gradQ, GM_ADDR gradK, GM_ADDR gradV,
    GM_ADDR dCombined, GM_ADDR dV0, GM_ADDR partials,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_raw_bwd_kernel(
    GM_ADDR canon, GM_ADDR m1, GM_ADDR m2, GM_ADDR dCombined, GM_ADDR dRaw,
    uint32_t rows, uint32_t tokens);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_raw_bwd_bf16_kernel(
    GM_ADDR canon, GM_ADDR m1, GM_ADDR m2, GM_ADDR dCombined, GM_ADDR dRaw,
    uint32_t rows, uint32_t tokens);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_reduce_bwd_kernel(
    GM_ADDR partials, GM_ADDR dCanon, GM_ADDR dQNorm, GM_ADDR dKNorm,
    GM_ADDR dValueMix, uint32_t blocks);

extern "C" __global__ __aicore__ void haidass_ngram_lookup_kernel(
    GM_ADDR tail, GM_ADDR bounds, GM_ADDR token, GM_ADDR boundary,
    GM_ADDR bigramKeys, GM_ADDR bigramRows, GM_ADDR trigramKeys,
    GM_ADDR trigramRows, GM_ADDR table, GM_ADDR output, uint32_t batch,
    uint32_t bigramCount, uint32_t trigramCount, int64_t vocab);

extern "C" __global__ __aicore__ void haidass_ngram_lookup_train_kernel(
    GM_ADDR tail, GM_ADDR bounds, GM_ADDR token, GM_ADDR boundary,
    GM_ADDR bigramKeys, GM_ADDR bigramRows, GM_ADDR trigramKeys,
    GM_ADDR trigramRows, GM_ADDR table, GM_ADDR output, GM_ADDR selectedRows,
    uint32_t batch, uint32_t bigramCount, uint32_t trigramCount, int64_t vocab);

void LaunchDecodeQkvPost(
    void* raw, void* history, void* canon, void* qNorm, void* kNorm,
    void* cos, void* sin, void* v0, void* valueMix, void* m1, void* m2,
    void* output, uint32_t rows, float eps, uint32_t firstLayer, aclrtStream stream)
{
    haidass_decode_qkv_post_kernel<<<HaidassBlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)history, (GM_ADDR)canon, (GM_ADDR)qNorm,
        (GM_ADDR)kNorm, (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0,
        (GM_ADDR)valueMix, (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)output,
        rows, eps, firstLayer);
}

void LaunchDecodeQkvPostBf16(
    void* raw, void* history, void* canon, void* qNorm, void* kNorm,
    void* cos, void* sin, void* v0, void* valueMix, void* m1, void* m2,
    void* output, uint32_t rows, float eps, uint32_t firstLayer, aclrtStream stream)
{
    haidass_decode_qkv_post_bf16_kernel<<<HaidassBlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)history, (GM_ADDR)canon, (GM_ADDR)qNorm,
        (GM_ADDR)kNorm, (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0,
        (GM_ADDR)valueMix, (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)output,
        rows, eps, firstLayer);
}

void LaunchDecodeQkvPostKvCacheBf16(
    void* raw, void* history, void* canon, void* qNorm, void* kNorm,
    void* cos, void* sin, void* v0, void* valueMix, void* m1, void* m2,
    void* output, void* kCache, void* vCache, void* ropePos, void* stepPos,
    uint32_t rows, uint32_t maxLen, float eps, uint32_t firstLayer, aclrtStream stream)
{
    haidass_decode_qkv_post_kvcache_bf16_kernel<<<
        HaidassBlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)history, (GM_ADDR)canon, (GM_ADDR)qNorm,
        (GM_ADDR)kNorm, (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0,
        (GM_ADDR)valueMix, (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)output,
        (GM_ADDR)kCache, (GM_ADDR)vCache, (GM_ADDR)ropePos, (GM_ADDR)stepPos,
        rows, maxLen, eps, firstLayer);
}

void LaunchHeadGateBf16(
    void* attention, void* gate, void* output, uint32_t rows, aclrtStream stream)
{
    haidass_head_gate_bf16_kernel<<<HaidassBlockCount((rows + 31) / 32), nullptr, stream>>>(
        (GM_ADDR)attention, (GM_ADDR)gate, (GM_ADDR)output, rows);
}

void LaunchHeadGateBackwardBf16(
    void* attention, void* gate, void* gradOutput, void* dAttention, void* dGate,
    uint32_t rows, aclrtStream stream)
{
    haidass_head_gate_bwd_bf16_kernel<<<HaidassBlockCount((rows + 21) / 22), nullptr, stream>>>(
        (GM_ADDR)attention, (GM_ADDR)gate, (GM_ADDR)gradOutput,
        (GM_ADDR)dAttention, (GM_ADDR)dGate, rows);
}

void LaunchResidualRmsNormBf16(
    void* residual, void* update, void* weight, void* sumOutput, void* normOutput,
    uint32_t rows, float eps, aclrtStream stream)
{
    haidass_residual_rms_norm_bf16_kernel<<<HaidassBlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)residual, (GM_ADDR)update, (GM_ADDR)weight,
        (GM_ADDR)sumOutput, (GM_ADDR)normOutput, rows, eps);
}

void LaunchResidualRmsNormTrainFwd(
    void* residual, void* update, void* weight, void* sumOutput, void* normOutput,
    void* invRmsOutput, void* normFloatOutput, uint32_t rows, float eps,
    uint32_t updateBf16, aclrtStream stream)
{
    const uint32_t blocks = HaidassBlockCount((rows + 7) / 8);
    haidass_residual_rms_norm_train_fwd_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)residual, (GM_ADDR)update, (GM_ADDR)weight,
        (GM_ADDR)sumOutput, (GM_ADDR)normOutput, (GM_ADDR)invRmsOutput,
        (GM_ADDR)normFloatOutput, rows, eps, updateBf16);
}

void LaunchResidualRmsNormTrainBwd(
    void* dNormOutput, void* dSumUpstream, void* sumOutput, void* invRms,
    void* weight, void* dSumTotal, void* dWeightPartials, void* dWeight,
    uint32_t rows, uint32_t gradBf16, aclrtStream stream)
{
    const uint32_t blocks = HaidassBlockCount((rows + 7) / 8);
    haidass_residual_rms_norm_train_bwd_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)dNormOutput, (GM_ADDR)dSumUpstream, (GM_ADDR)sumOutput,
        (GM_ADDR)invRms, (GM_ADDR)weight, (GM_ADDR)dSumTotal,
        (GM_ADDR)dWeightPartials, rows, gradBf16);
    haidass_residual_rms_norm_train_reduce_kernel<<<1, nullptr, stream>>>(
        (GM_ADDR)dWeightPartials, (GM_ADDR)dWeight, blocks);
}

void LaunchPackedQkvPostFwd(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* valueMix, void* m1, void* m2,
    void* qOutput, void* kOutput, void* vOutput, void* invRms, uint32_t rows,
    uint32_t tokens, float eps, uint32_t firstLayer, aclrtStream stream)
{
    haidass_packed_qkv_post_fwd_kernel<<<HaidassBlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)canon, (GM_ADDR)qNorm, (GM_ADDR)kNorm,
        (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0, (GM_ADDR)valueMix,
        (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)qOutput, (GM_ADDR)kOutput,
        (GM_ADDR)vOutput, (GM_ADDR)invRms, rows, tokens, eps, firstLayer);
}

void LaunchPackedQkvPostFwdBf16(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* valueMix, void* m1, void* m2,
    void* qOutput, void* kOutput, void* vOutput, void* invRms, uint32_t rows,
    uint32_t tokens, float eps, uint32_t firstLayer, aclrtStream stream)
{
    haidass_packed_qkv_post_fwd_bf16_kernel<<<HaidassBlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)canon, (GM_ADDR)qNorm, (GM_ADDR)kNorm,
        (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0, (GM_ADDR)valueMix,
        (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)qOutput, (GM_ADDR)kOutput,
        (GM_ADDR)vOutput, (GM_ADDR)invRms, rows, tokens, eps, firstLayer);
}

void LaunchPackedQkvPostBwd(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* invRms, void* valueMix, void* m1, void* m2,
    void* gradQ, void* gradK, void* gradV,
    void* dRaw, void* dCanon, void* dQNorm, void* dKNorm, void* dValueMix,
    void* dV0, void* dCombined, void* partials, uint32_t rows, uint32_t tokens,
    float eps, uint32_t firstLayer, aclrtStream stream)
{
    const uint32_t blocks = HaidassBlockCount(rows);
    haidass_packed_qkv_post_bwd_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)canon, (GM_ADDR)qNorm, (GM_ADDR)kNorm,
        (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0, (GM_ADDR)invRms, (GM_ADDR)valueMix,
        (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)gradQ, (GM_ADDR)gradK, (GM_ADDR)gradV,
        (GM_ADDR)dCombined, (GM_ADDR)dV0, (GM_ADDR)partials,
        rows, tokens, eps, firstLayer);
    haidass_packed_qkv_post_raw_bwd_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)canon, (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)dCombined,
        (GM_ADDR)dRaw, rows, tokens);
    haidass_packed_qkv_post_reduce_bwd_kernel<<<1, nullptr, stream>>>(
        (GM_ADDR)partials, (GM_ADDR)dCanon, (GM_ADDR)dQNorm, (GM_ADDR)dKNorm,
        (GM_ADDR)dValueMix, blocks);
}

void LaunchPackedQkvPostBwdBf16(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* invRms, void* valueMix, void* m1, void* m2,
    void* gradQ, void* gradK, void* gradV,
    void* dRaw, void* dCanon, void* dQNorm, void* dKNorm, void* dValueMix,
    void* dV0, void* dCombined, void* partials, uint32_t rows, uint32_t tokens,
    float eps, uint32_t firstLayer, aclrtStream stream)
{
    const uint32_t blocks = HaidassBlockCount(rows);
    haidass_packed_qkv_post_bwd_bf16_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)canon, (GM_ADDR)qNorm, (GM_ADDR)kNorm,
        (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0, (GM_ADDR)invRms, (GM_ADDR)valueMix,
        (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)gradQ, (GM_ADDR)gradK, (GM_ADDR)gradV,
        (GM_ADDR)dCombined, (GM_ADDR)dV0, (GM_ADDR)partials,
        rows, tokens, eps, firstLayer);
    haidass_packed_qkv_post_raw_bwd_bf16_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)canon, (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)dCombined,
        (GM_ADDR)dRaw, rows, tokens);
    haidass_packed_qkv_post_reduce_bwd_kernel<<<1, nullptr, stream>>>(
        (GM_ADDR)partials, (GM_ADDR)dCanon, (GM_ADDR)dQNorm, (GM_ADDR)dKNorm,
        (GM_ADDR)dValueMix, blocks);
}

void LaunchNgramLookup(
    void* tail, void* bounds, void* token, void* boundary, void* bigramKeys,
    void* bigramRows, void* trigramKeys, void* trigramRows, void* table,
    void* output, uint32_t batch, uint32_t bigramCount, uint32_t trigramCount,
    int64_t vocab, aclrtStream stream)
{
    haidass_ngram_lookup_kernel<<<HaidassBlockCount(batch), nullptr, stream>>>(
        (GM_ADDR)tail, (GM_ADDR)bounds, (GM_ADDR)token, (GM_ADDR)boundary,
        (GM_ADDR)bigramKeys, (GM_ADDR)bigramRows, (GM_ADDR)trigramKeys,
        (GM_ADDR)trigramRows, (GM_ADDR)table, (GM_ADDR)output, batch,
        bigramCount, trigramCount, vocab);
}

void LaunchNgramLookupTrain(
    void* tail, void* bounds, void* token, void* boundary, void* bigramKeys,
    void* bigramRows, void* trigramKeys, void* trigramRows, void* table,
    void* output, void* selectedRows, uint32_t batch, uint32_t bigramCount,
    uint32_t trigramCount, int64_t vocab, aclrtStream stream)
{
    haidass_ngram_lookup_train_kernel<<<HaidassBlockCount(batch), nullptr, stream>>>(
        (GM_ADDR)tail, (GM_ADDR)bounds, (GM_ADDR)token, (GM_ADDR)boundary,
        (GM_ADDR)bigramKeys, (GM_ADDR)bigramRows, (GM_ADDR)trigramKeys,
        (GM_ADDR)trigramRows, (GM_ADDR)table, (GM_ADDR)output,
        (GM_ADDR)selectedRows, batch, bigramCount, trigramCount, vocab);
}
