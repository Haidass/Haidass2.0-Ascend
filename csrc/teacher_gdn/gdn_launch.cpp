#include "kernel_operator.h"
#include "gdn_launch.h"

#define GM_ADDR __gm__ uint8_t*

extern "C" __global__ __aicore__ void gdn_decode_prepare(
    GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR beta,
    GM_ADDR actualSeqLengths, uint32_t numTokens, uint32_t abRowStride,
    uint32_t numKHeads, uint32_t numVHeads);

extern "C" __global__ __aicore__ void gdn_decode_prepare_fp32(
    GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR beta,
    GM_ADDR actualSeqLengths, uint32_t numTokens, uint32_t abRowStride,
    uint32_t numKHeads, uint32_t numVHeads);

void LaunchGdnDecodePrepare(
    void* mixedQkv, void* a, void* b, void* aLog, void* dtBias,
    void* query, void* key, void* value, void* g, void* beta,
    void* actualSeqLengths, uint32_t numTokens, uint32_t abRowStride,
    uint32_t numKHeads, uint32_t numVHeads, aclrtStream stream)
{
    const uint32_t blocks = numTokens < 48 ? numTokens : 48;
    gdn_decode_prepare<<<blocks, nullptr, stream>>>(
        (GM_ADDR)mixedQkv, (GM_ADDR)a, (GM_ADDR)b, (GM_ADDR)aLog, (GM_ADDR)dtBias,
        (GM_ADDR)query, (GM_ADDR)key, (GM_ADDR)value, (GM_ADDR)g, (GM_ADDR)beta,
        (GM_ADDR)actualSeqLengths, numTokens, abRowStride, numKHeads, numVHeads);
}

void LaunchGdnDecodePrepareFloat(
    void* mixedQkv, void* a, void* b, void* aLog, void* dtBias,
    void* query, void* key, void* value, void* g, void* beta,
    void* actualSeqLengths, uint32_t numTokens, uint32_t abRowStride,
    uint32_t numKHeads, uint32_t numVHeads, aclrtStream stream)
{
    const uint32_t blocks = numTokens < 48 ? numTokens : 48;
    gdn_decode_prepare_fp32<<<blocks, nullptr, stream>>>(
        (GM_ADDR)mixedQkv, (GM_ADDR)a, (GM_ADDR)b, (GM_ADDR)aLog, (GM_ADDR)dtBias,
        (GM_ADDR)query, (GM_ADDR)key, (GM_ADDR)value, (GM_ADDR)g, (GM_ADDR)beta,
        (GM_ADDR)actualSeqLengths, numTokens, abRowStride, numKHeads, numVHeads);
}
