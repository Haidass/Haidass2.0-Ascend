#pragma once

#include <cstdint>
#include <acl/acl_rt.h>

void LaunchSwigluDynamicQuant(
    void* x, void* y, void* scale, uint32_t rows, bool bf16Intermediate,
    aclrtStream stream);
