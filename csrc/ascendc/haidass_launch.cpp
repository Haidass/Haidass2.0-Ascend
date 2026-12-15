#include "haidass_launch.h"

#define GM_ADDR __gm__ uint8_t*

extern "C" __global__ __aicore__ void haidass_decode_qkv_post_kernel(
    GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
    GM_ADDR m2, GM_ADDR output, uint32_t rows, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_fwd_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR output, uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer);

extern "C" __global__ __aicore__ void haidass_ngram_lookup_kernel(
    GM_ADDR tail, GM_ADDR bounds, GM_ADDR token, GM_ADDR boundary,
    GM_ADDR bigramKeys, GM_ADDR bigramRows, GM_ADDR trigramKeys,
    GM_ADDR trigramRows, GM_ADDR table, GM_ADDR output, uint32_t batch,
    uint32_t bigramCount, uint32_t trigramCount, int64_t vocab);

static uint32_t BlockCount(uint32_t rows)
{
    return rows < 32 ? rows : 32;
}

void LaunchDecodeQkvPost(
    void* raw, void* history, void* canon, void* qNorm, void* kNorm,
    void* cos, void* sin, void* v0, void* valueMix, void* m1, void* m2,
    void* output, uint32_t rows, float eps, uint32_t firstLayer, aclrtStream stream)
{
    haidass_decode_qkv_post_kernel<<<BlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)history, (GM_ADDR)canon, (GM_ADDR)qNorm,
        (GM_ADDR)kNorm, (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0,
        (GM_ADDR)valueMix, (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)output,
        rows, eps, firstLayer);
}

void LaunchPackedQkvPostFwd(
    void* raw, void* canon, void* qNorm, void* kNorm, void* cos, void* sin,
    void* v0, void* valueMix, void* m1, void* m2, void* output, uint32_t rows,
    uint32_t tokens, float eps, uint32_t firstLayer, aclrtStream stream)
{
    haidass_packed_qkv_post_fwd_kernel<<<BlockCount(rows), nullptr, stream>>>(
        (GM_ADDR)raw, (GM_ADDR)canon, (GM_ADDR)qNorm, (GM_ADDR)kNorm,
        (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)v0, (GM_ADDR)valueMix,
        (GM_ADDR)m1, (GM_ADDR)m2, (GM_ADDR)output, rows, tokens, eps, firstLayer);
}

void LaunchNgramLookup(
    void* tail, void* bounds, void* token, void* boundary, void* bigramKeys,
    void* bigramRows, void* trigramKeys, void* trigramRows, void* table,
    void* output, uint32_t batch, uint32_t bigramCount, uint32_t trigramCount,
    int64_t vocab, aclrtStream stream)
{
    haidass_ngram_lookup_kernel<<<BlockCount(batch), nullptr, stream>>>(
        (GM_ADDR)tail, (GM_ADDR)bounds, (GM_ADDR)token, (GM_ADDR)boundary,
        (GM_ADDR)bigramKeys, (GM_ADDR)bigramRows, (GM_ADDR)trigramKeys,
        (GM_ADDR)trigramRows, (GM_ADDR)table, (GM_ADDR)output, batch,
        bigramCount, trigramCount, vocab);
}
