#pragma once

#include <cstdint>
#include <acl/acl_rt.h>

inline uint32_t HaidassBlockCount(uint32_t rows)
{
    return rows < 48 ? rows : 48;
}

void LaunchDecodeQkvPost(
    void* raw, void* history, void* canon, void* qNorm, void* kNorm,
    void* cos, void* sin, void* v0, void* valueMix, void* m1, void* m2,
    void* output, uint32_t rows, float eps, uint32_t firstLayer, aclrtStream stream);

void LaunchDecodeQkvPostBf16(
    void* raw, void* history, void* canon, void* qNorm, void* kNorm,
    void* cos, void* sin, void* v0, void* valueMix, void* m1, void* m2,
    void* output, uint32_t rows, float eps, uint32_t firstLayer, aclrtStream stream);

void LaunchDecodeQkvPostKvCacheBf16(
    void* raw, void* history, void* canon, void* qNorm, void* kNorm,
    void* cos, void* sin, void* v0, void* valueMix, void* m1, void* m2,
    void* output, void* kCache, void* vCache, void* ropePos, void* stepPos,
    uint32_t rows, uint32_t maxLen, float eps, uint32_t firstLayer, aclrtStream stream);

void LaunchHeadGateBf16(
    void* attention, void* gate, void* output, uint32_t rows, aclrtStream stream);

void LaunchHeadGateBackwardBf16(
    void* attention, void* gate, void* gradOutput, void* dAttention, void* dGate,
    uint32_t rows, aclrtStream stream);

void LaunchResidualRmsNormBf16(
    void* residual, void* update, void* weight, void* sumOutput, void* normOutput,
    uint32_t rows, float eps, aclrtStream stream);

void LaunchResidualRmsNormTrainFwd(
    void* residual, void* update, void* weight, void* sumOutput, void* normOutput,
    void* invRmsOutput, void* normFloatOutput, uint32_t rows, float eps,
    uint32_t updateBf16, aclrtStream stream);

void LaunchResidualRmsNormTrainBwd(
    void* dNormOutput, void* dSumUpstream, void* sumOutput, void* invRms,
    void* weight, void* dSumTotal, void* dWeightPartials, void* dWeight,
    uint32_t rows, uint32_t gradBf16, aclrtStream stream);

void LaunchPackedQkvPostFwd(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* valueMix, void* m1, void* m2,
    void* qOutput, void* kOutput, void* vOutput, void* invRms, uint32_t rows,
    uint32_t tokens, float eps, uint32_t firstLayer, aclrtStream stream);

void LaunchPackedQkvPostFwdBf16(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* valueMix, void* m1, void* m2,
    void* qOutput, void* kOutput, void* vOutput, void* invRms, uint32_t rows,
    uint32_t tokens, float eps, uint32_t firstLayer, aclrtStream stream);

void LaunchPackedQkvPostBwd(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* invRms, void* valueMix, void* m1, void* m2,
    void* gradQ, void* gradK, void* gradV,
    void* dRaw, void* dCanon, void* dQNorm, void* dKNorm, void* dValueMix,
    void* dV0, void* dCombined, void* partials, uint32_t rows, uint32_t tokens,
    float eps, uint32_t firstLayer, aclrtStream stream);

void LaunchPackedQkvPostBwdBf16(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* invRms, void* valueMix, void* m1, void* m2,
    void* gradQ, void* gradK, void* gradV,
    void* dRaw, void* dCanon, void* dQNorm, void* dKNorm, void* dValueMix,
    void* dV0, void* dCombined, void* partials, uint32_t rows, uint32_t tokens,
    float eps, uint32_t firstLayer, aclrtStream stream);

void LaunchNgramLookup(
    void* tail, void* bounds, void* token, void* boundary, void* bigramKeys,
    void* bigramRows, void* trigramKeys, void* trigramRows, void* table,
    void* output, uint32_t batch, uint32_t bigramCount, uint32_t trigramCount,
    int64_t vocab, aclrtStream stream);

void LaunchNgramLookupTrain(
    void* tail, void* bounds, void* token, void* boundary, void* bigramKeys,
    void* bigramRows, void* trigramKeys, void* trigramRows, void* table,
    void* output, void* selectedRows, uint32_t batch, uint32_t bigramCount,
    uint32_t trigramCount, int64_t vocab, aclrtStream stream);
