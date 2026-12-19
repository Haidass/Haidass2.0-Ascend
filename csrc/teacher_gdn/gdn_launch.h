#pragma once

#include <cstdint>
#include <acl/acl_rt.h>

void LaunchGdnDecodePrepare(
    void* mixedQkv, void* a, void* b, void* aLog, void* dtBias,
    void* query, void* key, void* value, void* g, void* beta,
    void* actualSeqLengths, uint32_t numTokens, uint32_t abRowStride,
    uint32_t numKHeads, uint32_t numVHeads, aclrtStream stream);

void LaunchGdnDecodePrepareFloat(
    void* mixedQkv, void* a, void* b, void* aLog, void* dtBias,
    void* query, void* key, void* value, void* g, void* beta,
    void* actualSeqLengths, uint32_t numTokens, uint32_t abRowStride,
    uint32_t numKHeads, uint32_t numVHeads, aclrtStream stream);
