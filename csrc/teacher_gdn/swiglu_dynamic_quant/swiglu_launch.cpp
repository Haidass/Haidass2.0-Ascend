#include "kernel_operator.h"
#include "swiglu_launch.h"

#define GM_ADDR __gm__ uint8_t*

extern "C" __global__ __aicore__ void swiglu_dynamic_quant_bf16(
    GM_ADDR x, GM_ADDR y, GM_ADDR scale, uint32_t rows);
extern "C" __global__ __aicore__ void swiglu_dynamic_quant_fp32(
    GM_ADDR x, GM_ADDR y, GM_ADDR scale, uint32_t rows);

void LaunchSwigluDynamicQuant(
    void* x, void* y, void* scale, uint32_t rows, bool bf16Intermediate,
    aclrtStream stream)
{
    const uint32_t blocks = rows < 48 ? rows : 48;
    if (bf16Intermediate) {
        swiglu_dynamic_quant_bf16<<<blocks, nullptr, stream>>>(
            (GM_ADDR)x, (GM_ADDR)y, (GM_ADDR)scale, rows);
    } else {
        swiglu_dynamic_quant_fp32<<<blocks, nullptr, stream>>>(
            (GM_ADDR)x, (GM_ADDR)y, (GM_ADDR)scale, rows);
    }
}
