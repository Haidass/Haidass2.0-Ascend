#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t QKV_WIDTH = 1536;
constexpr uint32_t VALUE_WIDTH = 512;
constexpr uint32_t HEAD_DIM = 64;
constexpr uint32_t ROPE_DIM = 32;
constexpr uint32_t ROPE_HALF = 16;

class QkvPostKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
        GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
        GM_ADDR m2, GM_ADDR output, uint32_t rows, uint32_t tokens, bool decode,
        bool firstLayer, float eps)
    {
        rawGm.SetGlobalBuffer((__gm__ float*)raw);
        historyGm.SetGlobalBuffer((__gm__ float*)history);
        canonGm.SetGlobalBuffer((__gm__ float*)canon);
        qNormGm.SetGlobalBuffer((__gm__ float*)qNorm);
        kNormGm.SetGlobalBuffer((__gm__ float*)kNorm);
        cosGm.SetGlobalBuffer((__gm__ float*)cos);
        sinGm.SetGlobalBuffer((__gm__ float*)sin);
        v0Gm.SetGlobalBuffer((__gm__ float*)v0);
        valueMixGm.SetGlobalBuffer((__gm__ float*)valueMix);
        m1Gm.SetGlobalBuffer((__gm__ float*)m1);
        m2Gm.SetGlobalBuffer((__gm__ float*)m2);
        outputGm.SetGlobalBuffer((__gm__ float*)output);
        this->rows = rows;
        this->tokens = tokens;
        this->decode = decode;
        this->firstLayer = firstLayer;
        this->eps = eps;

        pipe.InitBuffer(rawBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous1Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous2Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(canonBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(canonRawBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(workBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(qNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(kNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(cosBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(sinBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(v0Buffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(outputBuffer, QKV_WIDTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> rawLocal = rawBuffer.Get<float>();
        LocalTensor<float> previous1 = previous1Buffer.Get<float>();
        LocalTensor<float> previous2 = previous2Buffer.Get<float>();
        LocalTensor<float> canonLocal = canonBuffer.Get<float>();
        LocalTensor<float> canonRaw = canonRawBuffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        LocalTensor<float> qNorm = qNormBuffer.Get<float>();
        LocalTensor<float> kNorm = kNormBuffer.Get<float>();
        LocalTensor<float> cosLocal = cosBuffer.Get<float>();
        LocalTensor<float> sinLocal = sinBuffer.Get<float>();
        LocalTensor<float> v0Local = v0Buffer.Get<float>();
        LocalTensor<float> output = outputBuffer.Get<float>();

        if (decode) {
            DataCopy(canonLocal, canonGm, QKV_WIDTH * 3);
        } else {
            DataCopy(canonRaw, canonGm, QKV_WIDTH * 3);
        }
        DataCopy(qNorm, qNormGm, VALUE_WIDTH);
        DataCopy(kNorm, kNormGm, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        if (!decode) {
            for (uint32_t channel = 0; channel < QKV_WIDTH; ++channel) {
                for (uint32_t tap = 0; tap < 3; ++tap) {
                    canonLocal.SetValue(tap * QKV_WIDTH + channel,
                                        canonRaw.GetValue(channel * 3 + tap));
                }
            }
            PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            const uint32_t token = decode ? 0 : row % tokens;
            const uint32_t prior1Row = token > 0 ? row - 1 : row;
            const uint32_t prior2Row = token > 1 ? row - 2 : row;
            DataCopy(rawLocal, rawGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
            if (decode) {
                DataCopy(previous1, historyGm[(uint64_t)row * 2 * QKV_WIDTH + QKV_WIDTH], QKV_WIDTH);
                DataCopy(previous2, historyGm[(uint64_t)row * 2 * QKV_WIDTH], QKV_WIDTH);
            } else {
                DataCopy(previous1, rawGm[(uint64_t)prior1Row * QKV_WIDTH], QKV_WIDTH);
                DataCopy(previous2, rawGm[(uint64_t)prior2Row * QKV_WIDTH], QKV_WIDTH);
            }
            DataCopy(cosLocal, cosGm[(uint64_t)row * ROPE_HALF], ROPE_HALF);
            DataCopy(sinLocal, sinGm[(uint64_t)row * ROPE_HALF], ROPE_HALF);
            if (!firstLayer) {
                DataCopy(v0Local, v0Gm[(uint64_t)row * VALUE_WIDTH], VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();

            const float mask1 = m1Gm.GetValue(row);
            const float mask2 = m2Gm.GetValue(row);
            const float mix0 = valueMixGm.GetValue(0);
            const float mix1 = valueMixGm.GetValue(1);
            if (decode) {
                for (uint32_t channel = 0; channel < QKV_WIDTH; ++channel) {
                    const float current = rawLocal.GetValue(channel);
                    const float combined = current * (1.0f + canonLocal.GetValue(channel * 3)) +
                        previous1.GetValue(channel) * mask1 * canonLocal.GetValue(channel * 3 + 1) +
                        previous2.GetValue(channel) * mask2 * canonLocal.GetValue(channel * 3 + 2);
                    output.SetValue(channel, combined);
                }
                NormalizeRope(output, qNorm, cosLocal, sinLocal, 0);
                NormalizeRope(output, kNorm, cosLocal, sinLocal, VALUE_WIDTH);
                for (uint32_t channel = 0; channel < VALUE_WIDTH; ++channel) {
                    const float value = output.GetValue(2 * VALUE_WIDTH + channel);
                    if (firstLayer) {
                        v0Local.SetValue(channel, value);
                    } else {
                        output.SetValue(2 * VALUE_WIDTH + channel,
                                        mix0 * value + mix1 * v0Local.GetValue(channel));
                    }
                }
            } else {
                CombinePacked(rawLocal, previous1, previous2, canonLocal, work, output, mask1, mask2);
                NormalizeRopePacked(output, qNorm, cosLocal, sinLocal, work, 0);
                NormalizeRopePacked(output, kNorm, cosLocal, sinLocal, work, VALUE_WIDTH);
                if (firstLayer) {
                    Adds(v0Local, output[2 * VALUE_WIDTH], 0.0f, VALUE_WIDTH);
                } else {
                    Muls(work, output[2 * VALUE_WIDTH], mix0, VALUE_WIDTH);
                    Muls(work[VALUE_WIDTH], v0Local, mix1, VALUE_WIDTH);
                    Add(output[2 * VALUE_WIDTH], work, work[VALUE_WIDTH], VALUE_WIDTH);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(outputGm[(uint64_t)row * QKV_WIDTH], output, QKV_WIDTH);
            if (firstLayer) {
                DataCopy(v0Gm[(uint64_t)row * VALUE_WIDTH], v0Local, VALUE_WIDTH);
            }
            if (decode) {
                DataCopy(historyGm[(uint64_t)row * 2 * QKV_WIDTH], previous1, QKV_WIDTH);
                DataCopy(historyGm[(uint64_t)row * 2 * QKV_WIDTH + QKV_WIDTH], rawLocal, QKV_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void CombinePacked(
        LocalTensor<float> &rawLocal, LocalTensor<float> &previous1,
        LocalTensor<float> &previous2, LocalTensor<float> &canonLocal,
        LocalTensor<float> &work, LocalTensor<float> &output, float mask1, float mask2)
    {
        Mul(output, rawLocal, canonLocal, QKV_WIDTH);
        Add(output, output, rawLocal, QKV_WIDTH);
        if (mask1 != 0.0f) {
            Mul(work, previous1, canonLocal[QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask1, QKV_WIDTH);
            Add(output, output, work, QKV_WIDTH);
        }
        if (mask2 != 0.0f) {
            Mul(work, previous2, canonLocal[2 * QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask2, QKV_WIDTH);
            Add(output, output, work, QKV_WIDTH);
        }
    }

    __aicore__ inline void NormalizeRopePacked(
        LocalTensor<float> &values, LocalTensor<float> &weight,
        LocalTensor<float> &cosLocal, LocalTensor<float> &sinLocal,
        LocalTensor<float> &work, uint32_t offset)
    {
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            Mul(work[head * HEAD_DIM], values[base], values[base], HEAD_DIM);
            ReduceSum(work[VALUE_WIDTH + head], work[head * HEAD_DIM],
                      work[VALUE_WIDTH + HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Muls(work[VALUE_WIDTH + 8], work[VALUE_WIDTH], 1.0f / HEAD_DIM, 8);
        Adds(work[VALUE_WIDTH + 8], work[VALUE_WIDTH + 8], eps, 8);
        Ln(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 8], 8);
        Muls(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 16], -0.5f, 8);
        Exp(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 16], 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            const float inverse = work.GetValue(VALUE_WIDTH + 16 + head);
            Muls(values[base], values[base], inverse, HEAD_DIM);
            Mul(values[base], values[base], weight[head * HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            for (uint32_t column = 0; column < ROPE_HALF; ++column) {
                const float left = values.GetValue(base + column);
                const float right = values.GetValue(base + column + ROPE_HALF);
                const float cosine = cosLocal.GetValue(column);
                const float sine = sinLocal.GetValue(column);
                values.SetValue(base + column, left * cosine - right * sine);
                values.SetValue(base + column + ROPE_HALF, left * sine + right * cosine);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void NormalizeRope(
        LocalTensor<float> &values, LocalTensor<float> &weight,
        LocalTensor<float> &cosLocal, LocalTensor<float> &sinLocal, uint32_t offset)
    {
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            float sum = 0.0f;
            for (uint32_t column = 0; column < HEAD_DIM; ++column) {
                const float value = values.GetValue(base + column);
                sum += value * value;
            }
            const float inverse = 1.0f / sqrt(sum / HEAD_DIM + eps);
            for (uint32_t column = 0; column < HEAD_DIM; ++column) {
                values.SetValue(base + column,
                                values.GetValue(base + column) * inverse * weight.GetValue(head * HEAD_DIM + column));
            }
            for (uint32_t column = 0; column < ROPE_HALF; ++column) {
                const float left = values.GetValue(base + column);
                const float right = values.GetValue(base + column + ROPE_HALF);
                const float cosine = cosLocal.GetValue(column);
                const float sine = sinLocal.GetValue(column);
                values.SetValue(base + column, left * cosine - right * sine);
                values.SetValue(base + column + ROPE_HALF, left * sine + right * cosine);
            }
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuffer, previous1Buffer, previous2Buffer, canonBuffer;
    TBuf<TPosition::VECCALC> canonRawBuffer, workBuffer;
    TBuf<TPosition::VECCALC> qNormBuffer, kNormBuffer, cosBuffer, sinBuffer;
    TBuf<TPosition::VECCALC> v0Buffer, outputBuffer;
    GlobalTensor<float> rawGm, historyGm, canonGm, qNormGm, kNormGm;
    GlobalTensor<float> cosGm, sinGm, v0Gm, valueMixGm, m1Gm, m2Gm, outputGm;
    uint32_t rows, tokens;
    bool decode, firstLayer;
    float eps;
};

class DecodeQkvPostBf16Kernel {
public:
    __aicore__ inline void Init(
        GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
        GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
        GM_ADDR m2, GM_ADDR output, uint32_t rows, float eps, bool firstLayer)
    {
        rawGm.SetGlobalBuffer((__gm__ bfloat16_t*)raw);
        historyGm.SetGlobalBuffer((__gm__ bfloat16_t*)history);
        canonGm.SetGlobalBuffer((__gm__ bfloat16_t*)canon);
        qNormGm.SetGlobalBuffer((__gm__ bfloat16_t*)qNorm);
        kNormGm.SetGlobalBuffer((__gm__ bfloat16_t*)kNorm);
        cosGm.SetGlobalBuffer((__gm__ float*)cos);
        sinGm.SetGlobalBuffer((__gm__ float*)sin);
        v0Gm.SetGlobalBuffer((__gm__ bfloat16_t*)v0);
        valueMixGm.SetGlobalBuffer((__gm__ bfloat16_t*)valueMix);
        m1Gm.SetGlobalBuffer((__gm__ float*)m1);
        m2Gm.SetGlobalBuffer((__gm__ float*)m2);
        outputGm.SetGlobalBuffer((__gm__ bfloat16_t*)output);
        this->rows = rows;
        this->eps = eps;
        this->firstLayer = firstLayer;
        this->fuseKvCache = false;
        this->maxLen = 0;
        pipe.InitBuffer(rawInputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(previous1InputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(previous2InputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(canonInputBuffer, QKV_WIDTH * 3 * sizeof(bfloat16_t));
        pipe.InitBuffer(qNormInputBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(kNormInputBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(v0InputBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(outputInputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(rawBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous1Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous2Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(canonBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(workBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(qNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(kNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(cosBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(sinBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(v0Buffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(outputBuffer, QKV_WIDTH * sizeof(float));
    }

    __aicore__ inline void InitKvCache(
        GM_ADDR kCache, GM_ADDR vCache, GM_ADDR ropePos, GM_ADDR stepPos, uint32_t maxLen)
    {
        kCacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)kCache);
        vCacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)vCache);
        ropePosGm.SetGlobalBuffer((__gm__ int64_t*)ropePos);
        stepPosGm.SetGlobalBuffer((__gm__ int64_t*)stepPos);
        this->maxLen = maxLen;
        this->fuseKvCache = true;
    }

    __aicore__ inline void Process()
    {
        LocalTensor<bfloat16_t> rawInput = rawInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> previous1Input = previous1InputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> previous2Input = previous2InputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> canonInput = canonInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> qNormInput = qNormInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> kNormInput = kNormInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> v0Input = v0InputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> outputInput = outputInputBuffer.Get<bfloat16_t>();
        LocalTensor<float> rawLocal = rawBuffer.Get<float>();
        LocalTensor<float> previous1 = previous1Buffer.Get<float>();
        LocalTensor<float> previous2 = previous2Buffer.Get<float>();
        LocalTensor<float> canonLocal = canonBuffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        LocalTensor<float> qNorm = qNormBuffer.Get<float>();
        LocalTensor<float> kNorm = kNormBuffer.Get<float>();
        LocalTensor<float> cosLocal = cosBuffer.Get<float>();
        LocalTensor<float> sinLocal = sinBuffer.Get<float>();
        LocalTensor<float> v0Local = v0Buffer.Get<float>();
        LocalTensor<float> output = outputBuffer.Get<float>();
        DataCopy(canonInput, canonGm, QKV_WIDTH * 3);
        DataCopy(qNormInput, qNormGm, VALUE_WIDTH);
        DataCopy(kNormInput, kNormGm, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        Cast(canonLocal, canonInput, RoundMode::CAST_NONE, QKV_WIDTH * 3);
        Cast(qNorm, qNormInput, RoundMode::CAST_NONE, VALUE_WIDTH);
        Cast(kNorm, kNormInput, RoundMode::CAST_NONE, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        const float mix0 = ToFloat(valueMixGm.GetValue(0));
        const float mix1 = ToFloat(valueMixGm.GetValue(1));
        const uint64_t cachePosition = fuseKvCache ?
            (uint64_t)stepPosGm.GetValue(0) : 0;
        for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            DataCopy(rawInput, rawGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
            DataCopy(previous1Input,
                     historyGm[(uint64_t)row * 2 * QKV_WIDTH + QKV_WIDTH], QKV_WIDTH);
            DataCopy(previous2Input, historyGm[(uint64_t)row * 2 * QKV_WIDTH], QKV_WIDTH);
            const uint64_t ropePosition = fuseKvCache ?
                (uint64_t)ropePosGm.GetValue(row) : (uint64_t)row;
            DataCopy(cosLocal, cosGm[ropePosition * ROPE_HALF], ROPE_HALF);
            DataCopy(sinLocal, sinGm[ropePosition * ROPE_HALF], ROPE_HALF);
            if (!firstLayer) {
                DataCopy(v0Input, v0Gm[(uint64_t)row * VALUE_WIDTH], VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(rawLocal, rawInput, RoundMode::CAST_NONE, QKV_WIDTH);
            Cast(previous1, previous1Input, RoundMode::CAST_NONE, QKV_WIDTH);
            Cast(previous2, previous2Input, RoundMode::CAST_NONE, QKV_WIDTH);
            if (!firstLayer) {
                Cast(v0Local, v0Input, RoundMode::CAST_NONE, VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            const float mask1 = m1Gm.GetValue(row);
            const float mask2 = m2Gm.GetValue(row);
            Combine(rawLocal, previous1, previous2, canonLocal, work, output, mask1, mask2);
            NormalizeRope(output, qNorm, cosLocal, sinLocal, work, 0);
            NormalizeRope(output, kNorm, cosLocal, sinLocal, work, VALUE_WIDTH);
            if (!firstLayer) {
                Muls(work, output[2 * VALUE_WIDTH], mix0, VALUE_WIDTH);
                Muls(work[VALUE_WIDTH], v0Local, mix1, VALUE_WIDTH);
                Add(output[2 * VALUE_WIDTH], work, work[VALUE_WIDTH], VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(outputInput, output, RoundMode::CAST_RINT, QKV_WIDTH);
            PipeBarrier<PIPE_ALL>();
            if (fuseKvCache) {
                DataCopy(outputGm[(uint64_t)row * VALUE_WIDTH], outputInput, VALUE_WIDTH);
                for (uint32_t head = 0; head < 8; ++head) {
                    const uint64_t cacheOffset =
                        (((uint64_t)row * 8 + head) * maxLen + cachePosition) * HEAD_DIM;
                    DataCopy(kCacheGm[cacheOffset],
                             outputInput[VALUE_WIDTH + head * HEAD_DIM], HEAD_DIM);
                    DataCopy(vCacheGm[cacheOffset],
                             outputInput[2 * VALUE_WIDTH + head * HEAD_DIM], HEAD_DIM);
                }
            } else {
                DataCopy(outputGm[(uint64_t)row * QKV_WIDTH], outputInput, QKV_WIDTH);
            }
            if (firstLayer) {
                DataCopy(v0Gm[(uint64_t)row * VALUE_WIDTH],
                         outputInput[2 * VALUE_WIDTH], VALUE_WIDTH);
            }
            DataCopy(historyGm[(uint64_t)row * 2 * QKV_WIDTH], previous1Input, QKV_WIDTH);
            DataCopy(historyGm[(uint64_t)row * 2 * QKV_WIDTH + QKV_WIDTH], rawInput, QKV_WIDTH);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void Combine(
        LocalTensor<float> rawLocal, LocalTensor<float> previous1,
        LocalTensor<float> previous2, LocalTensor<float> canonLocal,
        LocalTensor<float> work, LocalTensor<float> output, float mask1, float mask2)
    {
        Mul(output, rawLocal, canonLocal, QKV_WIDTH);
        Add(output, output, rawLocal, QKV_WIDTH);
        if (mask1 != 0.0f) {
            Mul(work, previous1, canonLocal[QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask1, QKV_WIDTH);
            Add(output, output, work, QKV_WIDTH);
        }
        if (mask2 != 0.0f) {
            Mul(work, previous2, canonLocal[2 * QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask2, QKV_WIDTH);
            Add(output, output, work, QKV_WIDTH);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void NormalizeRope(
        LocalTensor<float> values, LocalTensor<float> weight,
        LocalTensor<float> cosLocal, LocalTensor<float> sinLocal,
        LocalTensor<float> work, uint32_t offset)
    {
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            Mul(work[head * HEAD_DIM], values[base], values[base], HEAD_DIM);
            ReduceSum(work[VALUE_WIDTH + head], work[head * HEAD_DIM],
                      work[VALUE_WIDTH + HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Muls(work[VALUE_WIDTH + 8], work[VALUE_WIDTH], 1.0f / HEAD_DIM, 8);
        Adds(work[VALUE_WIDTH + 8], work[VALUE_WIDTH + 8], eps, 8);
        Ln(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 8], 8);
        Muls(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 16], -0.5f, 8);
        Exp(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 16], 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            const float inverse = work.GetValue(VALUE_WIDTH + 16 + head);
            Muls(values[base], values[base], inverse, HEAD_DIM);
            Mul(values[base], values[base], weight[head * HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            Adds(work[base], values[base], 0.0f, ROPE_DIM);
            Mul(values[base], work[base], cosLocal, ROPE_HALF);
            Mul(values[base + ROPE_HALF], work[base], sinLocal, ROPE_HALF);
            Mul(work[base], work[base + ROPE_HALF], sinLocal, ROPE_HALF);
            Mul(work[base + ROPE_HALF], work[base + ROPE_HALF], cosLocal, ROPE_HALF);
            Sub(values[base], values[base], work[base], ROPE_HALF);
            Add(values[base + ROPE_HALF], values[base + ROPE_HALF],
                work[base + ROPE_HALF], ROPE_HALF);
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> rawInputBuffer, previous1InputBuffer, previous2InputBuffer;
    TBuf<TPosition::VECCALC> canonInputBuffer, qNormInputBuffer, kNormInputBuffer;
    TBuf<TPosition::VECCALC> v0InputBuffer, outputInputBuffer;
    TBuf<TPosition::VECCALC> rawBuffer, previous1Buffer, previous2Buffer, canonBuffer;
    TBuf<TPosition::VECCALC> workBuffer, qNormBuffer, kNormBuffer, cosBuffer, sinBuffer;
    TBuf<TPosition::VECCALC> v0Buffer, outputBuffer;
    GlobalTensor<bfloat16_t> rawGm, historyGm, canonGm, qNormGm, kNormGm;
    GlobalTensor<bfloat16_t> v0Gm, valueMixGm, outputGm, kCacheGm, vCacheGm;
    GlobalTensor<float> cosGm, sinGm, m1Gm, m2Gm;
    GlobalTensor<int64_t> ropePosGm, stepPosGm;
    uint32_t rows, maxLen;
    float eps;
    bool firstLayer, fuseKvCache;
};

constexpr uint32_t HEAD_GATE_FWD_TILE_ROWS = 32;
constexpr uint32_t HEAD_GATE_FWD_TILE_VALUES = HEAD_GATE_FWD_TILE_ROWS * VALUE_WIDTH;
constexpr uint32_t HEAD_GATE_FWD_TILE_GATES = HEAD_GATE_FWD_TILE_ROWS * 8;
constexpr uint32_t HEAD_GATE_FWD_UB_BYTES =
    2 * HEAD_GATE_FWD_TILE_VALUES * sizeof(bfloat16_t) +
    HEAD_GATE_FWD_TILE_GATES * sizeof(bfloat16_t) +
    HEAD_GATE_FWD_TILE_VALUES * sizeof(float) +
    2 * HEAD_GATE_FWD_TILE_GATES * sizeof(float);
static_assert(HEAD_GATE_FWD_UB_BYTES <= 160 * 1024, "head_gate forward UB exceeds 160 KiB");

class HeadGateBf16Kernel {
public:
    __aicore__ inline void Init(GM_ADDR attention, GM_ADDR gate, GM_ADDR output, uint32_t rows)
    {
        attentionGm.SetGlobalBuffer((__gm__ bfloat16_t*)attention);
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
        outputGm.SetGlobalBuffer((__gm__ bfloat16_t*)output);
        this->rows = rows;
        pipe.InitBuffer(attentionInputBuffer, HEAD_GATE_FWD_TILE_VALUES * sizeof(bfloat16_t));
        pipe.InitBuffer(outputBuffer, HEAD_GATE_FWD_TILE_VALUES * sizeof(bfloat16_t));
        pipe.InitBuffer(gateInputBuffer, HEAD_GATE_FWD_TILE_GATES * sizeof(bfloat16_t));
        pipe.InitBuffer(attentionBuffer, HEAD_GATE_FWD_TILE_VALUES * sizeof(float));
        pipe.InitBuffer(gateBuffer, 2 * HEAD_GATE_FWD_TILE_GATES * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<bfloat16_t> attentionInput = attentionInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> output = outputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> gateInput = gateInputBuffer.Get<bfloat16_t>();
        LocalTensor<float> attention = attentionBuffer.Get<float>();
        LocalTensor<float> gateWork = gateBuffer.Get<float>();
        const uint32_t tiles = (rows + HEAD_GATE_FWD_TILE_ROWS - 1) / HEAD_GATE_FWD_TILE_ROWS;
        for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            const uint32_t rowBase = tile * HEAD_GATE_FWD_TILE_ROWS;
            const uint32_t rowCount = rows - rowBase < HEAD_GATE_FWD_TILE_ROWS ?
                rows - rowBase : HEAD_GATE_FWD_TILE_ROWS;
            const uint32_t values = rowCount * VALUE_WIDTH;
            const uint32_t gates = rowCount * 8;
            DataCopy(attentionInput, attentionGm[(uint64_t)rowBase * VALUE_WIDTH], values);
            if (rowCount == HEAD_GATE_FWD_TILE_ROWS) {
                DataCopy(gateInput, gateGm[(uint64_t)rowBase * 8], gates);
            } else {
                for (uint32_t index = 0; index < gates; ++index) {
                    gateWork.SetValue(index, ToFloat(gateGm.GetValue(rowBase * 8 + index)));
                }
            }
            PipeBarrier<PIPE_ALL>();
            Cast(attention, attentionInput, RoundMode::CAST_NONE, values);
            if (rowCount == HEAD_GATE_FWD_TILE_ROWS) {
                Cast(gateWork, gateInput, RoundMode::CAST_NONE, gates);
            }
            Muls(gateWork, gateWork, -1.0f, gates);
            Exp(gateWork, gateWork, gates);
            Adds(gateWork, gateWork, 1.0f, gates);
            Duplicate(gateWork[HEAD_GATE_FWD_TILE_GATES], 1.0f, gates);
            Div(gateWork, gateWork[HEAD_GATE_FWD_TILE_GATES], gateWork, gates);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t tileRow = 0; tileRow < rowCount; ++tileRow) {
                const uint32_t offset = tileRow * VALUE_WIDTH;
                const uint32_t gateOffset = tileRow * 8;
                for (uint32_t head = 0; head < 8; ++head) {
                    Muls(attention[offset + head * HEAD_DIM], attention[offset + head * HEAD_DIM],
                         gateWork.GetValue(gateOffset + head), HEAD_DIM);
                }
            }
            PipeBarrier<PIPE_ALL>();
            Cast(output, attention, RoundMode::CAST_RINT, values);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outputGm[(uint64_t)rowBase * VALUE_WIDTH], output, values);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> attentionInputBuffer, outputBuffer, gateInputBuffer;
    TBuf<TPosition::VECCALC> attentionBuffer, gateBuffer;
    GlobalTensor<bfloat16_t> attentionGm, gateGm, outputGm;
    uint32_t rows;
};

constexpr uint32_t HEAD_GATE_BWD_TILE_ROWS = 22;
constexpr uint32_t HEAD_GATE_BWD_TILE_VALUES = HEAD_GATE_BWD_TILE_ROWS * VALUE_WIDTH;
constexpr uint32_t HEAD_GATE_BWD_TILE_GATES = HEAD_GATE_BWD_TILE_ROWS * 8;
constexpr uint32_t HEAD_GATE_BWD_WORK_VALUES = 4 * HEAD_GATE_BWD_TILE_GATES + HEAD_DIM;
constexpr uint32_t HEAD_GATE_BWD_UB_BYTES =
    3 * HEAD_GATE_BWD_TILE_VALUES * sizeof(bfloat16_t) +
    2 * HEAD_GATE_BWD_TILE_GATES * sizeof(bfloat16_t) +
    2 * HEAD_GATE_BWD_TILE_VALUES * sizeof(float) +
    HEAD_GATE_BWD_WORK_VALUES * sizeof(float);
static_assert(HEAD_GATE_BWD_UB_BYTES <= 160 * 1024, "head_gate backward UB exceeds 160 KiB");

class HeadGateBackwardBf16Kernel {
public:
    __aicore__ inline void Init(
        GM_ADDR attention, GM_ADDR gate, GM_ADDR gradOutput,
        GM_ADDR dAttention, GM_ADDR dGate, uint32_t rows)
    {
        attentionGm.SetGlobalBuffer((__gm__ bfloat16_t*)attention);
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
        gradOutputGm.SetGlobalBuffer((__gm__ bfloat16_t*)gradOutput);
        dAttentionGm.SetGlobalBuffer((__gm__ bfloat16_t*)dAttention);
        dGateGm.SetGlobalBuffer((__gm__ bfloat16_t*)dGate);
        this->rows = rows;
        pipe.InitBuffer(attentionInputBuffer, HEAD_GATE_BWD_TILE_VALUES * sizeof(bfloat16_t));
        pipe.InitBuffer(gradInputBuffer, HEAD_GATE_BWD_TILE_VALUES * sizeof(bfloat16_t));
        pipe.InitBuffer(dAttentionBuffer, HEAD_GATE_BWD_TILE_VALUES * sizeof(bfloat16_t));
        pipe.InitBuffer(gateInputBuffer, HEAD_GATE_BWD_TILE_GATES * sizeof(bfloat16_t));
        pipe.InitBuffer(gateOutputBuffer, HEAD_GATE_BWD_TILE_GATES * sizeof(bfloat16_t));
        pipe.InitBuffer(attentionBuffer, HEAD_GATE_BWD_TILE_VALUES * sizeof(float));
        pipe.InitBuffer(gradBuffer, HEAD_GATE_BWD_TILE_VALUES * sizeof(float));
        pipe.InitBuffer(gateBuffer, HEAD_GATE_BWD_WORK_VALUES * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<bfloat16_t> attentionInput = attentionInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> gradInput = gradInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> dAttention = dAttentionBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> gateInput = gateInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> dGate = gateOutputBuffer.Get<bfloat16_t>();
        LocalTensor<float> attention = attentionBuffer.Get<float>();
        LocalTensor<float> gradOutput = gradBuffer.Get<float>();
        LocalTensor<float> gateWork = gateBuffer.Get<float>();
        const uint32_t tiles = (rows + HEAD_GATE_BWD_TILE_ROWS - 1) / HEAD_GATE_BWD_TILE_ROWS;
        for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            const uint32_t rowBase = tile * HEAD_GATE_BWD_TILE_ROWS;
            const uint32_t rowCount = rows - rowBase < HEAD_GATE_BWD_TILE_ROWS ?
                rows - rowBase : HEAD_GATE_BWD_TILE_ROWS;
            const uint32_t values = rowCount * VALUE_WIDTH;
            const uint32_t gates = rowCount * 8;
            DataCopy(attentionInput, attentionGm[(uint64_t)rowBase * VALUE_WIDTH], values);
            DataCopy(gradInput, gradOutputGm[(uint64_t)rowBase * VALUE_WIDTH], values);
            if (rowCount == HEAD_GATE_BWD_TILE_ROWS) {
                DataCopy(gateInput, gateGm[(uint64_t)rowBase * 8], gates);
            } else {
                for (uint32_t index = 0; index < gates; ++index) {
                    gateWork.SetValue(index, ToFloat(gateGm.GetValue(rowBase * 8 + index)));
                }
            }
            PipeBarrier<PIPE_ALL>();
            Cast(attention, attentionInput, RoundMode::CAST_NONE, values);
            Cast(gradOutput, gradInput, RoundMode::CAST_NONE, values);
            if (rowCount == HEAD_GATE_BWD_TILE_ROWS) {
                Cast(gateWork, gateInput, RoundMode::CAST_NONE, gates);
            }
            Muls(gateWork, gateWork, -1.0f, gates);
            Exp(gateWork, gateWork, gates);
            Adds(gateWork, gateWork, 1.0f, gates);
            Duplicate(gateWork[HEAD_GATE_BWD_TILE_GATES], 1.0f, gates);
            Div(gateWork, gateWork[HEAD_GATE_BWD_TILE_GATES], gateWork, gates);
            PipeBarrier<PIPE_ALL>();
            Mul(attention, gradOutput, attention, values);
            for (uint32_t tileRow = 0; tileRow < rowCount; ++tileRow) {
                const uint32_t offset = tileRow * VALUE_WIDTH;
                const uint32_t gateOffset = tileRow * 8;
                for (uint32_t head = 0; head < 8; ++head) {
                    Muls(gradOutput[offset + head * HEAD_DIM], gradOutput[offset + head * HEAD_DIM],
                         gateWork.GetValue(gateOffset + head), HEAD_DIM);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t tileRow = 0; tileRow < rowCount; ++tileRow) {
                const uint32_t offset = tileRow * VALUE_WIDTH;
                const uint32_t gateOffset = tileRow * 8;
                for (uint32_t head = 0; head < 8; ++head) {
                    ReduceSum(gateWork[2 * HEAD_GATE_BWD_TILE_GATES + gateOffset + head],
                              attention[offset + head * HEAD_DIM],
                              gateWork[4 * HEAD_GATE_BWD_TILE_GATES], HEAD_DIM);
                }
            }
            PipeBarrier<PIPE_ALL>();
            Sub(gateWork[3 * HEAD_GATE_BWD_TILE_GATES],
                gateWork[HEAD_GATE_BWD_TILE_GATES], gateWork, gates);
            Mul(gateWork, gateWork, gateWork[3 * HEAD_GATE_BWD_TILE_GATES], gates);
            Mul(gateWork[2 * HEAD_GATE_BWD_TILE_GATES],
                gateWork[2 * HEAD_GATE_BWD_TILE_GATES], gateWork, gates);
            if (rowCount < HEAD_GATE_BWD_TILE_ROWS) {
                Duplicate(gateWork[2 * HEAD_GATE_BWD_TILE_GATES + gates], 0.0f,
                          HEAD_GATE_BWD_TILE_GATES - gates);
            }
            Cast(dAttention, gradOutput, RoundMode::CAST_RINT, values);
            Cast(dGate, gateWork[2 * HEAD_GATE_BWD_TILE_GATES],
                 RoundMode::CAST_RINT, HEAD_GATE_BWD_TILE_GATES);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dAttentionGm[(uint64_t)rowBase * VALUE_WIDTH], dAttention, values);
            const uint32_t copyGates = (gates + 15) / 16 * 16;
            DataCopy(dGateGm[(uint64_t)rowBase * 8], dGate, copyGates);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> attentionInputBuffer, gradInputBuffer, dAttentionBuffer;
    TBuf<TPosition::VECCALC> gateInputBuffer, gateOutputBuffer;
    TBuf<TPosition::VECCALC> attentionBuffer, gradBuffer, gateBuffer;
    GlobalTensor<bfloat16_t> attentionGm, gateGm, gradOutputGm, dAttentionGm, dGateGm;
    uint32_t rows;
};

class ResidualRmsNormBf16Kernel {
public:
    __aicore__ inline void Init(
        GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR sumOutput,
        GM_ADDR normOutput, uint32_t rows, float eps)
    {
        residualGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
        updateGm.SetGlobalBuffer((__gm__ bfloat16_t*)update);
        weightGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
        sumOutputGm.SetGlobalBuffer((__gm__ bfloat16_t*)sumOutput);
        normOutputGm.SetGlobalBuffer((__gm__ bfloat16_t*)normOutput);
        this->rows = rows;
        this->eps = eps;
        pipe.InitBuffer(residualInputBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(updateInputBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(weightInputBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(sumBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(normBuffer, VALUE_WIDTH * sizeof(bfloat16_t));
        pipe.InitBuffer(residualBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(updateBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(weightBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(sumFloatBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(roundedBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(workBuffer, (VALUE_WIDTH + 2 * HEAD_DIM) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<bfloat16_t> residualInput = residualInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> updateInput = updateInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> weightInput = weightInputBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> sum = sumBuffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> norm = normBuffer.Get<bfloat16_t>();
        LocalTensor<float> residual = residualBuffer.Get<float>();
        LocalTensor<float> update = updateBuffer.Get<float>();
        LocalTensor<float> weight = weightBuffer.Get<float>();
        LocalTensor<float> sumFloat = sumFloatBuffer.Get<float>();
        LocalTensor<float> rounded = roundedBuffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        DataCopy(weightInput, weightGm, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        Cast(weight, weightInput, RoundMode::CAST_NONE, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            DataCopy(residualInput, residualGm[(uint64_t)row * VALUE_WIDTH], VALUE_WIDTH);
            DataCopy(updateInput, updateGm[(uint64_t)row * VALUE_WIDTH], VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            Cast(residual, residualInput, RoundMode::CAST_NONE, VALUE_WIDTH);
            Cast(update, updateInput, RoundMode::CAST_NONE, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            Add(sumFloat, residual, update, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            Cast(sum, sumFloat, RoundMode::CAST_RINT, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            DataCopy(sumOutputGm[(uint64_t)row * VALUE_WIDTH], sum, VALUE_WIDTH);
            Cast(rounded, sum, RoundMode::CAST_NONE, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            Mul(work, rounded, rounded, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            ReduceSum(work[VALUE_WIDTH], work, work[VALUE_WIDTH + HEAD_DIM], VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            const float inverse = 1.0f / sqrt(work.GetValue(VALUE_WIDTH) / VALUE_WIDTH + eps);
            Mul(sumFloat, rounded, weight, VALUE_WIDTH);
            Muls(sumFloat, sumFloat, inverse, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            Cast(norm, sumFloat, RoundMode::CAST_RINT, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            DataCopy(normOutputGm[(uint64_t)row * VALUE_WIDTH], norm, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> residualInputBuffer, updateInputBuffer, weightInputBuffer;
    TBuf<TPosition::VECCALC> sumBuffer, normBuffer;
    TBuf<TPosition::VECCALC> residualBuffer, updateBuffer, weightBuffer;
    TBuf<TPosition::VECCALC> sumFloatBuffer, roundedBuffer, workBuffer;
    GlobalTensor<bfloat16_t> residualGm, updateGm, weightGm, sumOutputGm, normOutputGm;
    uint32_t rows;
    float eps;
};

constexpr uint32_t TRAIN_RMS_TILE_ROWS = 8;
constexpr uint32_t TRAIN_RMS_FWD_WORK_VALUES = 3 * TRAIN_RMS_TILE_ROWS + HEAD_DIM;
constexpr uint32_t TRAIN_RMS_BWD_WORK_VALUES = TRAIN_RMS_TILE_ROWS + HEAD_DIM;

template <typename T>
class ResidualRmsNormTrainFwdKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR sumOutput,
        GM_ADDR normOutput, GM_ADDR invRmsOutput, GM_ADDR normFloatOutput,
        uint32_t rows, float eps)
    {
        residualGm.SetGlobalBuffer((__gm__ float*)residual);
        updateGm.SetGlobalBuffer((__gm__ T*)update);
        weightGm.SetGlobalBuffer((__gm__ float*)weight);
        sumOutputGm.SetGlobalBuffer((__gm__ float*)sumOutput);
        normOutputGm.SetGlobalBuffer((__gm__ bfloat16_t*)normOutput);
        invRmsOutputGm.SetGlobalBuffer((__gm__ float*)invRmsOutput);
        normFloatOutputGm.SetGlobalBuffer((__gm__ float*)normFloatOutput);
        this->rows = rows;
        this->eps = eps;
        pipe.InitBuffer(residualBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(updateBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(weightBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(sumBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(workBuffer, TRAIN_RMS_FWD_WORK_VALUES * sizeof(float));
        pipe.InitBuffer(normBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(bfloat16_t));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(updateInputBuffer,
                            TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(bfloat16_t));
        }
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> residual = residualBuffer.Get<float>();
        LocalTensor<float> update = updateBuffer.Get<float>();
        LocalTensor<float> weight = weightBuffer.Get<float>();
        LocalTensor<float> sum = sumBuffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        LocalTensor<bfloat16_t> norm = normBuffer.Get<bfloat16_t>();
        DataCopy(weight, weightGm, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t start = GetBlockIdx() * TRAIN_RMS_TILE_ROWS; start < rows;
             start += GetBlockNum() * TRAIN_RMS_TILE_ROWS) {
            const uint32_t count = rows - start < TRAIN_RMS_TILE_ROWS ?
                rows - start : TRAIN_RMS_TILE_ROWS;
            const uint32_t values = count * VALUE_WIDTH;
            DataCopy(residual, residualGm[(uint64_t)start * VALUE_WIDTH], values);
            if constexpr (sizeof(T) == 2) {
                LocalTensor<bfloat16_t> updateInput = updateInputBuffer.Get<bfloat16_t>();
                DataCopy(updateInput, updateGm[(uint64_t)start * VALUE_WIDTH], values);
                PipeBarrier<PIPE_ALL>();
                Cast(update, updateInput, RoundMode::CAST_NONE, values);
            } else {
                DataCopy(update, updateGm[(uint64_t)start * VALUE_WIDTH], values);
            }
            PipeBarrier<PIPE_ALL>();
            Add(sum, residual, update, values);
            PipeBarrier<PIPE_ALL>();
            DataCopy(sumOutputGm[(uint64_t)start * VALUE_WIDTH], sum, values);
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t offset = index * VALUE_WIDTH;
                Mul(residual[offset], sum[offset], sum[offset], VALUE_WIDTH);
                ReduceSum(work[index], residual[offset],
                          work[3 * TRAIN_RMS_TILE_ROWS], VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            Muls(work[TRAIN_RMS_TILE_ROWS], work, 1.0f / VALUE_WIDTH, count);
            Adds(work[TRAIN_RMS_TILE_ROWS], work[TRAIN_RMS_TILE_ROWS], eps, count);
            Ln(work[2 * TRAIN_RMS_TILE_ROWS], work[TRAIN_RMS_TILE_ROWS], count);
            Muls(work[2 * TRAIN_RMS_TILE_ROWS], work[2 * TRAIN_RMS_TILE_ROWS], -0.5f, count);
            Exp(work[2 * TRAIN_RMS_TILE_ROWS], work[2 * TRAIN_RMS_TILE_ROWS], count);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(invRmsOutputGm[start], work[2 * TRAIN_RMS_TILE_ROWS],
                        DataCopyExtParams(1, count * sizeof(float), 0, 0, 0));
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t offset = index * VALUE_WIDTH;
                const float inverse = work.GetValue(2 * TRAIN_RMS_TILE_ROWS + index);
                Muls(update[offset], sum[offset], inverse, VALUE_WIDTH);
                Mul(update[offset], update[offset], weight, VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            if constexpr (sizeof(T) == 4) {
                DataCopy(normFloatOutputGm[(uint64_t)start * VALUE_WIDTH], update, values);
            }
            Cast(norm, update, RoundMode::CAST_RINT, values);
            PipeBarrier<PIPE_ALL>();
            DataCopy(normOutputGm[(uint64_t)start * VALUE_WIDTH], norm, values);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> residualBuffer, updateBuffer, weightBuffer, sumBuffer;
    TBuf<TPosition::VECCALC> workBuffer, normBuffer, updateInputBuffer;
    GlobalTensor<float> residualGm, weightGm, sumOutputGm, invRmsOutputGm;
    GlobalTensor<float> normFloatOutputGm;
    GlobalTensor<T> updateGm;
    GlobalTensor<bfloat16_t> normOutputGm;
    uint32_t rows;
    float eps;
};

template <typename T>
class ResidualRmsNormTrainBwdKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR dNormOutput, GM_ADDR dSumUpstream, GM_ADDR sumOutput, GM_ADDR invRms,
        GM_ADDR weight, GM_ADDR dSumTotal, GM_ADDR dWeightPartials, uint32_t rows)
    {
        dNormOutputGm.SetGlobalBuffer((__gm__ T*)dNormOutput);
        dSumUpstreamGm.SetGlobalBuffer((__gm__ float*)dSumUpstream);
        sumOutputGm.SetGlobalBuffer((__gm__ float*)sumOutput);
        invRmsGm.SetGlobalBuffer((__gm__ float*)invRms);
        weightGm.SetGlobalBuffer((__gm__ float*)weight);
        dSumTotalGm.SetGlobalBuffer((__gm__ float*)dSumTotal);
        dWeightPartialsGm.SetGlobalBuffer((__gm__ float*)dWeightPartials);
        this->rows = rows;
        pipe.InitBuffer(gradBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(upstreamBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(sumBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(dSumBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(workBuffer, TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(weightBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(partialBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(scratchBuffer, TRAIN_RMS_BWD_WORK_VALUES * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(gradInputBuffer,
                            TRAIN_RMS_TILE_ROWS * VALUE_WIDTH * sizeof(bfloat16_t));
        }
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> grad = gradBuffer.Get<float>();
        LocalTensor<float> upstream = upstreamBuffer.Get<float>();
        LocalTensor<float> sum = sumBuffer.Get<float>();
        LocalTensor<float> dSum = dSumBuffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        LocalTensor<float> weight = weightBuffer.Get<float>();
        LocalTensor<float> partial = partialBuffer.Get<float>();
        LocalTensor<float> scratch = scratchBuffer.Get<float>();
        DataCopy(weight, weightGm, VALUE_WIDTH);
        Duplicate(partial, 0.0f, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t start = GetBlockIdx() * TRAIN_RMS_TILE_ROWS; start < rows;
             start += GetBlockNum() * TRAIN_RMS_TILE_ROWS) {
            const uint32_t count = rows - start < TRAIN_RMS_TILE_ROWS ?
                rows - start : TRAIN_RMS_TILE_ROWS;
            const uint32_t values = count * VALUE_WIDTH;
            if constexpr (sizeof(T) == 2) {
                LocalTensor<bfloat16_t> gradInput = gradInputBuffer.Get<bfloat16_t>();
                DataCopy(gradInput, dNormOutputGm[(uint64_t)start * VALUE_WIDTH], values);
                DataCopy(upstream, dSumUpstreamGm[(uint64_t)start * VALUE_WIDTH], values);
                DataCopy(sum, sumOutputGm[(uint64_t)start * VALUE_WIDTH], values);
                PipeBarrier<PIPE_ALL>();
                Cast(grad, gradInput, RoundMode::CAST_NONE, values);
            } else {
                DataCopy(grad, dNormOutputGm[(uint64_t)start * VALUE_WIDTH], values);
                DataCopy(upstream, dSumUpstreamGm[(uint64_t)start * VALUE_WIDTH], values);
                DataCopy(sum, sumOutputGm[(uint64_t)start * VALUE_WIDTH], values);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t row = start + index;
                const uint32_t offset = index * VALUE_WIDTH;
                const float inverse = invRmsGm.GetValue(row);
                Mul(work[offset], grad[offset], weight, VALUE_WIDTH);
                Mul(grad[offset], grad[offset], sum[offset], VALUE_WIDTH);
                Muls(grad[offset], grad[offset], inverse, VALUE_WIDTH);
                Add(partial, partial, grad[offset], VALUE_WIDTH);
                Mul(dSum[offset], work[offset], sum[offset], VALUE_WIDTH);
                ReduceSum(scratch[index], dSum[offset],
                          scratch[TRAIN_RMS_TILE_ROWS], VALUE_WIDTH);
                Muls(work[offset], work[offset], inverse, VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t row = start + index;
                const uint32_t offset = index * VALUE_WIDTH;
                const float inverse = invRmsGm.GetValue(row);
                const float dot = scratch.GetValue(index);
                Muls(dSum[offset], sum[offset],
                     inverse * inverse * inverse * dot / VALUE_WIDTH, VALUE_WIDTH);
                Sub(dSum[offset], work[offset], dSum[offset], VALUE_WIDTH);
                Add(dSum[offset], dSum[offset], upstream[offset], VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(dSumTotalGm[(uint64_t)start * VALUE_WIDTH], dSum, values);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(dWeightPartialsGm[(uint64_t)GetBlockIdx() * VALUE_WIDTH],
                 partial, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> gradBuffer, upstreamBuffer, sumBuffer, dSumBuffer;
    TBuf<TPosition::VECCALC> workBuffer, weightBuffer, partialBuffer, scratchBuffer;
    TBuf<TPosition::VECCALC> gradInputBuffer;
    GlobalTensor<T> dNormOutputGm;
    GlobalTensor<float> dSumUpstreamGm, sumOutputGm, invRmsGm, weightGm;
    GlobalTensor<float> dSumTotalGm, dWeightPartialsGm;
    uint32_t rows;
};

class ResidualRmsNormTrainReduceKernel {
public:
    __aicore__ inline void Init(GM_ADDR partials, GM_ADDR dWeight, uint32_t blocks)
    {
        partialsGm.SetGlobalBuffer((__gm__ float*)partials);
        dWeightGm.SetGlobalBuffer((__gm__ float*)dWeight);
        this->blocks = blocks;
        pipe.InitBuffer(partialBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(reducedBuffer, VALUE_WIDTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> partial = partialBuffer.Get<float>();
        LocalTensor<float> reduced = reducedBuffer.Get<float>();
        Duplicate(reduced, 0.0f, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t block = 0; block < blocks; ++block) {
            DataCopy(partial, partialsGm[(uint64_t)block * VALUE_WIDTH], VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            Add(reduced, reduced, partial, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(dWeightGm, reduced, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> partialBuffer, reducedBuffer;
    GlobalTensor<float> partialsGm, dWeightGm;
    uint32_t blocks;
};

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_train_fwd_kernel(
    GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR sumOutput,
    GM_ADDR normOutput, GM_ADDR invRmsOutput, GM_ADDR normFloatOutput,
    uint32_t rows, float eps, uint32_t updateBf16)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (updateBf16 != 0) {
        ResidualRmsNormTrainFwdKernel<bfloat16_t> op;
        op.Init(residual, update, weight, sumOutput, normOutput, invRmsOutput,
                normFloatOutput, rows, eps);
        op.Process();
    } else {
        ResidualRmsNormTrainFwdKernel<float> op;
        op.Init(residual, update, weight, sumOutput, normOutput, invRmsOutput,
                normFloatOutput, rows, eps);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_train_bwd_kernel(
    GM_ADDR dNormOutput, GM_ADDR dSumUpstream, GM_ADDR sumOutput, GM_ADDR invRms,
    GM_ADDR weight, GM_ADDR dSumTotal, GM_ADDR dWeightPartials, uint32_t rows,
    uint32_t gradBf16)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (gradBf16 != 0) {
        ResidualRmsNormTrainBwdKernel<bfloat16_t> op;
        op.Init(dNormOutput, dSumUpstream, sumOutput, invRms, weight,
                dSumTotal, dWeightPartials, rows);
        op.Process();
    } else {
        ResidualRmsNormTrainBwdKernel<float> op;
        op.Init(dNormOutput, dSumUpstream, sumOutput, invRms, weight,
                dSumTotal, dWeightPartials, rows);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_train_reduce_kernel(
    GM_ADDR partials, GM_ADDR dWeight, uint32_t blocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ResidualRmsNormTrainReduceKernel op;
    op.Init(partials, dWeight, blocks);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_decode_qkv_post_kvcache_bf16_kernel(
    GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
    GM_ADDR m2, GM_ADDR output, GM_ADDR kCache, GM_ADDR vCache, GM_ADDR ropePos,
    GM_ADDR stepPos, uint32_t rows, uint32_t maxLen, float eps, uint32_t firstLayer)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DecodeQkvPostBf16Kernel op;
    op.Init(raw, history, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2,
            output, rows, eps, firstLayer != 0);
    op.InitKvCache(kCache, vCache, ropePos, stepPos, maxLen);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_head_gate_bf16_kernel(
    GM_ADDR attention, GM_ADDR gate, GM_ADDR output, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    HeadGateBf16Kernel op;
    op.Init(attention, gate, output, rows);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_head_gate_bwd_bf16_kernel(
    GM_ADDR attention, GM_ADDR gate, GM_ADDR gradOutput,
    GM_ADDR dAttention, GM_ADDR dGate, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    HeadGateBackwardBf16Kernel op;
    op.Init(attention, gate, gradOutput, dAttention, dGate, rows);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_residual_rms_norm_bf16_kernel(
    GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR sumOutput,
    GM_ADDR normOutput, uint32_t rows, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ResidualRmsNormBf16Kernel op;
    op.Init(residual, update, weight, sumOutput, normOutput, rows, eps);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_decode_qkv_post_bf16_kernel(
    GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
    GM_ADDR m2, GM_ADDR output, uint32_t rows, float eps, uint32_t firstLayer)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DecodeQkvPostBf16Kernel op;
    op.Init(raw, history, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2,
            output, rows, eps, firstLayer != 0);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_decode_qkv_post_kernel(
    GM_ADDR raw, GM_ADDR history, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1,
    GM_ADDR m2, GM_ADDR output, uint32_t rows, float eps, uint32_t firstLayer)
{
    QkvPostKernel op;
    op.Init(raw, history, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2,
            output, rows, 1, true, firstLayer != 0, eps);
    op.Process();
}

constexpr uint32_t PACKED_FWD_OUT_ROWS = 9;

template <typename T>
class PackedQkvForwardKernel {
    static constexpr uint32_t TILE_ROWS = sizeof(T) == 2 ? 9 : 4;
    static constexpr uint32_t OUT_ROWS = PACKED_FWD_OUT_ROWS;
    // Live UB: BF16=159424 B; FP32=146176 B, including all queues and staging buffers.
    static constexpr uint32_t UB_BYTES =
        TILE_ROWS * QKV_WIDTH * sizeof(T) +
        OUT_ROWS * QKV_WIDTH * sizeof(float) +
        2 * TILE_ROWS * ROPE_HALF * sizeof(float) +
        OUT_ROWS * VALUE_WIDTH * sizeof(float) +
        (3 * QKV_WIDTH + 2 * VALUE_WIDTH + 3 * QKV_WIDTH + QKV_WIDTH) * sizeof(float) +
        TILE_ROWS * 2 * 8 * sizeof(float) +
        (sizeof(T) == 2 ? TILE_ROWS * VALUE_WIDTH * sizeof(T) : 0);
    static_assert(UB_BYTES <= 160 * 1024, "packed QKV forward UB exceeds 160 KiB");
    static_assert(sizeof(T) != 2 || TILE_ROWS == OUT_ROWS,
                  "BF16 output staging requires one output group per input tile");
public:
    __aicore__ inline void Init(
        GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
        GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
        GM_ADDR qOutput, GM_ADDR kOutput, GM_ADDR vOutput, GM_ADDR invRmsOutput,
        uint32_t rows, float eps, bool firstLayer)
    {
        rawGm.SetGlobalBuffer((__gm__ T*)raw);
        canonGm.SetGlobalBuffer((__gm__ float*)canon);
        qNormGm.SetGlobalBuffer((__gm__ float*)qNorm);
        kNormGm.SetGlobalBuffer((__gm__ float*)kNorm);
        cosGm.SetGlobalBuffer((__gm__ float*)cos);
        sinGm.SetGlobalBuffer((__gm__ float*)sin);
        v0Gm.SetGlobalBuffer((__gm__ T*)v0);
        valueMixGm.SetGlobalBuffer((__gm__ float*)valueMix);
        m1Gm.SetGlobalBuffer((__gm__ float*)m1);
        m2Gm.SetGlobalBuffer((__gm__ float*)m2);
        qOutputGm.SetGlobalBuffer((__gm__ T*)qOutput);
        kOutputGm.SetGlobalBuffer((__gm__ T*)kOutput);
        vOutputGm.SetGlobalBuffer((__gm__ T*)vOutput);
        invRmsGm.SetGlobalBuffer((__gm__ float*)invRmsOutput);
        this->rows = rows;
        this->eps = eps;
        this->firstLayer = firstLayer;
        pipe.InitBuffer(rawQueue, 1, TILE_ROWS * QKV_WIDTH * sizeof(T));
        pipe.InitBuffer(outputQueue, 1, OUT_ROWS * QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(cosQueue, 1, TILE_ROWS * ROPE_HALF * sizeof(float));
        pipe.InitBuffer(sinQueue, 1, TILE_ROWS * ROPE_HALF * sizeof(float));
        pipe.InitBuffer(v0Buffer, OUT_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(canonBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(qNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(kNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(rawFloatBuffer, 3 * QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(workBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(invRmsBuffer, TILE_ROWS * 2 * 8 * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(v0InputBuffer, TILE_ROWS * VALUE_WIDTH * sizeof(bfloat16_t));
        }
        copyEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> canonLocal = canonBuffer.Get<float>();
        LocalTensor<float> qNorm = qNormBuffer.Get<float>();
        LocalTensor<float> kNorm = kNormBuffer.Get<float>();
        DataCopy(canonLocal, canonGm, QKV_WIDTH * 3);
        DataCopy(qNorm, qNormGm, VALUE_WIDTH);
        DataCopy(kNorm, kNormGm, VALUE_WIDTH);
        PipeBarrier<PIPE_ALL>();
        const float mix0 = valueMixGm.GetValue(0);
        const float mix1 = valueMixGm.GetValue(1);
        uint32_t start = GetBlockIdx() * TILE_ROWS;
        if (start >= rows) {
            return;
        }
        while (true) {
            InitializePrefix(start);
            CopyIn(start, TileCount(start));
            Compute(start, TileCount(start), canonLocal, qNorm, kNorm, mix0, mix1);
            const uint32_t next = start + GetBlockNum() * TILE_ROWS;
            if (next >= rows) {
                break;
            }
            start = next;
        }
    }

private:
    __aicore__ inline uint32_t TileCount(uint32_t start) const
    {
        return rows - start < TILE_ROWS ? rows - start : TILE_ROWS;
    }

    __aicore__ inline void InitializePrefix(uint32_t start)
    {
        if (start == 0) {
            return;
        }
        LocalTensor<float> rawFloat = rawFloatBuffer.Get<float>();
        const uint32_t count = start >= 2 ? 2 : 1;
        if constexpr (sizeof(T) == 2) {
            LocalTensor<bfloat16_t> input = v0InputBuffer.Get<bfloat16_t>();
            DataCopy(input, rawGm[(uint64_t)(start - count) * QKV_WIDTH], count * QKV_WIDTH);
            SetFlag<HardEvent::MTE2_V>(copyEvent);
            WaitFlag<HardEvent::MTE2_V>(copyEvent);
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t row = start - count + index;
                Cast(rawFloat[(row % 3) * QKV_WIDTH], input[index * QKV_WIDTH],
                     RoundMode::CAST_NONE, QKV_WIDTH);
            }
        } else {
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t row = start - count + index;
                DataCopy(rawFloat[(row % 3) * QKV_WIDTH],
                         rawGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
            }
            SetFlag<HardEvent::MTE2_V>(copyEvent);
            WaitFlag<HardEvent::MTE2_V>(copyEvent);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyIn(uint32_t start, uint32_t count)
    {
        LocalTensor<T> rawLocal = rawQueue.AllocTensor<T>();
        LocalTensor<float> cosLocal = cosQueue.AllocTensor<float>();
        LocalTensor<float> sinLocal = sinQueue.AllocTensor<float>();
        DataCopy(rawLocal, rawGm[(uint64_t)start * QKV_WIDTH], count * QKV_WIDTH);
        DataCopy(cosLocal, cosGm[(uint64_t)start * ROPE_HALF], count * ROPE_HALF);
        DataCopy(sinLocal, sinGm[(uint64_t)start * ROPE_HALF], count * ROPE_HALF);
        rawQueue.EnQue(rawLocal);
        cosQueue.EnQue(cosLocal);
        sinQueue.EnQue(sinLocal);
    }

    __aicore__ inline void Compute(
        uint32_t start, uint32_t count, LocalTensor<float> canonLocal,
        LocalTensor<float> qNorm, LocalTensor<float> kNorm, float mix0, float mix1)
    {
        LocalTensor<T> rawLocal = rawQueue.DeQue<T>();
        LocalTensor<float> cosLocal = cosQueue.DeQue<float>();
        LocalTensor<float> sinLocal = sinQueue.DeQue<float>();
        LocalTensor<float> rawFloat = rawFloatBuffer.Get<float>();
        LocalTensor<float> v0Local = v0Buffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        LocalTensor<float> invRms = invRmsBuffer.Get<float>();
        const uint32_t halves = (count + OUT_ROWS - 1) / OUT_ROWS;
        for (uint32_t half = 0; half < halves; ++half) {
            const uint32_t localBase = half * OUT_ROWS;
            const uint32_t rowBase = start + localBase;
            const uint32_t outCount = count - localBase < OUT_ROWS ?
                count - localBase : OUT_ROWS;
            if (!firstLayer) {
                if constexpr (sizeof(T) == 2) {
                    LocalTensor<bfloat16_t> input = v0InputBuffer.Get<bfloat16_t>();
                    DataCopy(input, v0Gm[(uint64_t)rowBase * VALUE_WIDTH], outCount * VALUE_WIDTH);
                    SetFlag<HardEvent::MTE2_V>(copyEvent);
                    WaitFlag<HardEvent::MTE2_V>(copyEvent);
                    Cast(v0Local, input, RoundMode::CAST_NONE, outCount * VALUE_WIDTH);
                } else {
                    DataCopy(v0Local, v0Gm[(uint64_t)rowBase * VALUE_WIDTH], outCount * VALUE_WIDTH);
                    SetFlag<HardEvent::MTE2_V>(copyEvent);
                    WaitFlag<HardEvent::MTE2_V>(copyEvent);
                }
            }
            LocalTensor<float> output = outputQueue.AllocTensor<float>();
            for (uint32_t index = 0; index < outCount; ++index) {
                const uint32_t localRow = localBase + index;
                const uint32_t row = rowBase + index;
                LocalTensor<float> current = rawFloat[(row % 3) * QKV_WIDTH];
                if constexpr (sizeof(T) == 2) {
                    Cast(current, rawLocal[localRow * QKV_WIDTH], RoundMode::CAST_NONE, QKV_WIDTH);
                } else {
                    Adds(current, rawLocal[localRow * QKV_WIDTH], 0.0f, QKV_WIDTH);
                }
                LocalTensor<float> previous1 = row > 0 ?
                    rawFloat[((row - 1) % 3) * QKV_WIDTH] : current;
                LocalTensor<float> previous2 = row > 1 ?
                    rawFloat[((row - 2) % 3) * QKV_WIDTH] : current;
                LocalTensor<float> result = output[index * QKV_WIDTH];
                const float mask1 = m1Gm.GetValue(row);
                const float mask2 = m2Gm.GetValue(row);
                Combine(current, previous1, previous2, canonLocal, work, result, mask1, mask2);
                NormalizeRope(result, qNorm, cosLocal[localRow * ROPE_HALF],
                              sinLocal[localRow * ROPE_HALF], work, invRms[localRow * 16], 0);
                NormalizeRope(result, kNorm, cosLocal[localRow * ROPE_HALF],
                              sinLocal[localRow * ROPE_HALF], work, invRms[localRow * 16 + 8],
                              VALUE_WIDTH);
                if (!firstLayer) {
                    LocalTensor<float> state = v0Local[index * VALUE_WIDTH];
                    Muls(work, result[2 * VALUE_WIDTH], mix0, VALUE_WIDTH);
                    Muls(work[VALUE_WIDTH], state, mix1, VALUE_WIDTH);
                    Add(result[2 * VALUE_WIDTH], work, work[VALUE_WIDTH], VALUE_WIDTH);
                }
            }
            outputQueue.EnQue(output);
            LocalTensor<float> copy = outputQueue.DeQue<float>();
            if constexpr (sizeof(T) == 2) {
                LocalTensor<bfloat16_t> packed = rawLocal;
                Cast(packed, copy, RoundMode::CAST_RINT, outCount * QKV_WIDTH);
                PipeBarrier<PIPE_ALL>();
                const DataCopyParams separate(outCount, VALUE_WIDTH * sizeof(bfloat16_t) / 32,
                    (QKV_WIDTH - VALUE_WIDTH) * sizeof(bfloat16_t) / 32, 0);
                DataCopy(qOutputGm[(uint64_t)rowBase * VALUE_WIDTH], packed, separate);
                DataCopy(kOutputGm[(uint64_t)rowBase * VALUE_WIDTH], packed[VALUE_WIDTH], separate);
                DataCopy(vOutputGm[(uint64_t)rowBase * VALUE_WIDTH], packed[2 * VALUE_WIDTH], separate);
                if (firstLayer) {
                    DataCopy(v0Gm[(uint64_t)rowBase * VALUE_WIDTH],
                             packed[2 * VALUE_WIDTH], separate);
                }
            } else {
                const DataCopyParams separate(outCount, VALUE_WIDTH * sizeof(float) / 32,
                    (QKV_WIDTH - VALUE_WIDTH) * sizeof(float) / 32, 0);
                DataCopy(qOutputGm[(uint64_t)rowBase * VALUE_WIDTH], copy, separate);
                DataCopy(kOutputGm[(uint64_t)rowBase * VALUE_WIDTH], copy[VALUE_WIDTH], separate);
                DataCopy(vOutputGm[(uint64_t)rowBase * VALUE_WIDTH], copy[2 * VALUE_WIDTH], separate);
                if (firstLayer) {
                    DataCopy(v0Gm[(uint64_t)rowBase * VALUE_WIDTH],
                             copy[2 * VALUE_WIDTH], separate);
                }
            }
            outputQueue.FreeTensor(copy);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(invRmsGm[(uint64_t)start * 16], invRms, count * 16);
        PipeBarrier<PIPE_ALL>();
        rawQueue.FreeTensor(rawLocal);
        cosQueue.FreeTensor(cosLocal);
        sinQueue.FreeTensor(sinLocal);
    }

    __aicore__ inline void Combine(
        LocalTensor<float> current, LocalTensor<float> previous1,
        LocalTensor<float> previous2, LocalTensor<float> canonLocal,
        LocalTensor<float> work, LocalTensor<float> output, float mask1, float mask2)
    {
        Mul(output, current, canonLocal, QKV_WIDTH);
        Add(output, output, current, QKV_WIDTH);
        if (mask1 != 0.0f) {
            Mul(work, previous1, canonLocal[QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask1, QKV_WIDTH);
            Add(output, output, work, QKV_WIDTH);
        }
        if (mask2 != 0.0f) {
            Mul(work, previous2, canonLocal[2 * QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask2, QKV_WIDTH);
            Add(output, output, work, QKV_WIDTH);
        }
    }

    __aicore__ inline void NormalizeRope(
        LocalTensor<float> values, LocalTensor<float> weight,
        LocalTensor<float> cosLocal, LocalTensor<float> sinLocal,
        LocalTensor<float> work, LocalTensor<float> invRms, uint32_t offset)
    {
        Mul(work, values[offset], values[offset], VALUE_WIDTH);
        for (uint32_t head = 0; head < 8; ++head) {
            ReduceSum(work[VALUE_WIDTH + head], work[head * HEAD_DIM],
                      work[VALUE_WIDTH + HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Muls(work[VALUE_WIDTH + 8], work[VALUE_WIDTH], 1.0f / HEAD_DIM, 8);
        Adds(work[VALUE_WIDTH + 8], work[VALUE_WIDTH + 8], eps, 8);
        Ln(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 8], 8);
        Muls(work[VALUE_WIDTH + 16], work[VALUE_WIDTH + 16], -0.5f, 8);
        Exp(invRms, work[VALUE_WIDTH + 16], 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            const float inverse = invRms.GetValue(head);
            Muls(values[base], values[base], inverse, HEAD_DIM);
            Mul(values[base], values[base], weight[head * HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            Adds(work[base], values[base], 0.0f, ROPE_DIM);
            Mul(values[base], work[base], cosLocal, ROPE_HALF);
            Mul(values[base + ROPE_HALF], work[base], sinLocal, ROPE_HALF);
            Mul(work[base], work[base + ROPE_HALF], sinLocal, ROPE_HALF);
            Mul(work[base + ROPE_HALF], work[base + ROPE_HALF], cosLocal, ROPE_HALF);
            Sub(values[base], values[base], work[base], ROPE_HALF);
            Add(values[base + ROPE_HALF], values[base + ROPE_HALF],
                work[base + ROPE_HALF], ROPE_HALF);
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 1> rawQueue, cosQueue, sinQueue;
    TQue<TPosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> v0Buffer, canonBuffer, qNormBuffer, kNormBuffer;
    TBuf<TPosition::VECCALC> rawFloatBuffer, workBuffer, invRmsBuffer;
    TBuf<TPosition::VECCALC> v0InputBuffer;
    GlobalTensor<T> rawGm, v0Gm, qOutputGm, kOutputGm, vOutputGm;
    GlobalTensor<float> canonGm, qNormGm, kNormGm, cosGm, sinGm;
    GlobalTensor<float> valueMixGm, m1Gm, m2Gm, invRmsGm;
    uint32_t rows;
    float eps;
    bool firstLayer;
    event_t copyEvent;
};

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_fwd_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR qOutput, GM_ADDR kOutput, GM_ADDR vOutput, GM_ADDR invRms,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer)
{
    PackedQkvForwardKernel<float> op;
    op.Init(raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2,
            qOutput, kOutput, vOutput, invRms, rows, eps, firstLayer != 0);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_fwd_bf16_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR qOutput, GM_ADDR kOutput, GM_ADDR vOutput, GM_ADDR invRms,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer)
{
    PackedQkvForwardKernel<bfloat16_t> op;
    op.Init(raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2,
            qOutput, kOutput, vOutput, invRms, rows, eps, firstLayer != 0);
    op.Process();
}

constexpr uint32_t QKV_BACKWARD_PARTIAL_WIDTH = 5640;
constexpr uint32_t QKV_BACKWARD_PARTIAL_VALUES = 5634;
constexpr uint32_t QKV_BACKWARD_Q_OFFSET = 4608;
constexpr uint32_t QKV_BACKWARD_K_OFFSET = 5120;
constexpr uint32_t QKV_BACKWARD_MIX_OFFSET = 5632;

class PackedQkvBackwardKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
        GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
        GM_ADDR gradOutput, GM_ADDR dCombined, GM_ADDR dV0, GM_ADDR partials,
        uint32_t rows, uint32_t tokens, float eps, bool firstLayer)
    {
        rawGm.SetGlobalBuffer((__gm__ float*)raw);
        canonGm.SetGlobalBuffer((__gm__ float*)canon);
        qNormGm.SetGlobalBuffer((__gm__ float*)qNorm);
        kNormGm.SetGlobalBuffer((__gm__ float*)kNorm);
        cosGm.SetGlobalBuffer((__gm__ float*)cos);
        sinGm.SetGlobalBuffer((__gm__ float*)sin);
        v0Gm.SetGlobalBuffer((__gm__ float*)v0);
        valueMixGm.SetGlobalBuffer((__gm__ float*)valueMix);
        m1Gm.SetGlobalBuffer((__gm__ float*)m1);
        m2Gm.SetGlobalBuffer((__gm__ float*)m2);
        gradOutputGm.SetGlobalBuffer((__gm__ float*)gradOutput);
        dCombinedGm.SetGlobalBuffer((__gm__ float*)dCombined);
        dV0Gm.SetGlobalBuffer((__gm__ float*)dV0);
        partialsGm.SetGlobalBuffer((__gm__ float*)partials);
        this->rows = rows;
        this->tokens = tokens;
        this->eps = eps;
        this->firstLayer = firstLayer;

        pipe.InitBuffer(rawBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous1Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous2Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(canonBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(canonRawBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(workBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(qNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(kNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(cosBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(sinBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(v0Buffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(gradOutputBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(combinedBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(dCombinedBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(dV0Buffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(partialBuffer, QKV_BACKWARD_PARTIAL_WIDTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> rawLocal = rawBuffer.Get<float>();
        LocalTensor<float> previous1 = previous1Buffer.Get<float>();
        LocalTensor<float> previous2 = previous2Buffer.Get<float>();
        LocalTensor<float> canonLocal = canonBuffer.Get<float>();
        LocalTensor<float> canonRaw = canonRawBuffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        LocalTensor<float> qNorm = qNormBuffer.Get<float>();
        LocalTensor<float> kNorm = kNormBuffer.Get<float>();
        LocalTensor<float> cosLocal = cosBuffer.Get<float>();
        LocalTensor<float> sinLocal = sinBuffer.Get<float>();
        LocalTensor<float> v0Local = v0Buffer.Get<float>();
        LocalTensor<float> gradOutput = gradOutputBuffer.Get<float>();
        LocalTensor<float> combined = combinedBuffer.Get<float>();
        LocalTensor<float> dCombined = dCombinedBuffer.Get<float>();
        LocalTensor<float> dV0 = dV0Buffer.Get<float>();
        LocalTensor<float> partial = partialBuffer.Get<float>();

        DataCopy(canonLocal, canonGm, QKV_WIDTH * 3);
        DataCopy(qNorm, qNormGm, VALUE_WIDTH);
        DataCopy(kNorm, kNormGm, VALUE_WIDTH);
        Duplicate(partial, 0.0f, QKV_BACKWARD_PARTIAL_WIDTH);
        PipeBarrier<PIPE_ALL>();
        const float mix0 = valueMixGm.GetValue(0);
        const float mix1 = valueMixGm.GetValue(1);

        for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            const uint32_t token = row % tokens;
            const uint32_t prior1Row = token > 0 ? row - 1 : row;
            const uint32_t prior2Row = token > 1 ? row - 2 : row;
            DataCopy(rawLocal, rawGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
            DataCopy(previous1, rawGm[(uint64_t)prior1Row * QKV_WIDTH], QKV_WIDTH);
            DataCopy(previous2, rawGm[(uint64_t)prior2Row * QKV_WIDTH], QKV_WIDTH);
            DataCopy(cosLocal, cosGm[(uint64_t)row * ROPE_HALF], ROPE_HALF);
            DataCopy(sinLocal, sinGm[(uint64_t)row * ROPE_HALF], ROPE_HALF);
            DataCopy(gradOutput, gradOutputGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
            if (!firstLayer) {
                DataCopy(v0Local, v0Gm[(uint64_t)row * VALUE_WIDTH], VALUE_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();

            const float mask1 = m1Gm.GetValue(row);
            const float mask2 = m2Gm.GetValue(row);
            CombinePacked(rawLocal, previous1, previous2, canonLocal, work,
                          combined, mask1, mask2);
            BackwardRmsRope(combined, gradOutput, qNorm, cosLocal, sinLocal,
                            canonRaw, work, dCombined, partial, 0,
                            QKV_BACKWARD_Q_OFFSET);
            BackwardRmsRope(combined, gradOutput, kNorm, cosLocal, sinLocal,
                            canonRaw, work, dCombined, partial, VALUE_WIDTH,
                            QKV_BACKWARD_K_OFFSET);

            if (firstLayer) {
                Adds(dCombined[2 * VALUE_WIDTH], gradOutput[2 * VALUE_WIDTH],
                     0.0f, VALUE_WIDTH);
                Duplicate(dV0, 0.0f, VALUE_WIDTH);
            } else {
                Muls(dCombined[2 * VALUE_WIDTH], gradOutput[2 * VALUE_WIDTH],
                     mix0, VALUE_WIDTH);
                Muls(dV0, gradOutput[2 * VALUE_WIDTH], mix1, VALUE_WIDTH);
                Mul(work, gradOutput[2 * VALUE_WIDTH], combined[2 * VALUE_WIDTH],
                    VALUE_WIDTH);
                ReduceSum(work[VALUE_WIDTH], work, work[VALUE_WIDTH + HEAD_DIM],
                          VALUE_WIDTH);
                Mul(work, gradOutput[2 * VALUE_WIDTH], v0Local, VALUE_WIDTH);
                ReduceSum(work[VALUE_WIDTH + 1], work, work[VALUE_WIDTH + HEAD_DIM],
                          VALUE_WIDTH);
                PipeBarrier<PIPE_ALL>();
                partial.SetValue(QKV_BACKWARD_MIX_OFFSET,
                    partial.GetValue(QKV_BACKWARD_MIX_OFFSET) +
                    work.GetValue(VALUE_WIDTH));
                partial.SetValue(QKV_BACKWARD_MIX_OFFSET + 1,
                    partial.GetValue(QKV_BACKWARD_MIX_OFFSET + 1) +
                    work.GetValue(VALUE_WIDTH + 1));
            }
            Mul(work, dCombined, rawLocal, QKV_WIDTH);
            Add(partial, partial, work, QKV_WIDTH);
            if (mask1 != 0.0f) {
                Mul(work, dCombined, previous1, QKV_WIDTH);
                Muls(work, work, mask1, QKV_WIDTH);
                Add(partial[QKV_WIDTH], partial[QKV_WIDTH], work, QKV_WIDTH);
            }
            if (mask2 != 0.0f) {
                Mul(work, dCombined, previous2, QKV_WIDTH);
                Muls(work, work, mask2, QKV_WIDTH);
                Add(partial[2 * QKV_WIDTH], partial[2 * QKV_WIDTH], work, QKV_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(dCombinedGm[(uint64_t)row * QKV_WIDTH], dCombined, QKV_WIDTH);
            DataCopy(dV0Gm[(uint64_t)row * VALUE_WIDTH], dV0, VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(partialsGm[(uint64_t)GetBlockIdx() * QKV_BACKWARD_PARTIAL_WIDTH],
                 partial, QKV_BACKWARD_Q_OFFSET);
        DataCopy(partialsGm[(uint64_t)GetBlockIdx() * QKV_BACKWARD_PARTIAL_WIDTH +
                            QKV_BACKWARD_Q_OFFSET],
                 partial[QKV_BACKWARD_Q_OFFSET],
                 QKV_BACKWARD_PARTIAL_WIDTH - QKV_BACKWARD_Q_OFFSET);
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void CombinePacked(
        LocalTensor<float> &rawLocal, LocalTensor<float> &previous1,
        LocalTensor<float> &previous2, LocalTensor<float> &canonLocal,
        LocalTensor<float> &work, LocalTensor<float> &combined,
        float mask1, float mask2)
    {
        Mul(combined, rawLocal, canonLocal, QKV_WIDTH);
        Add(combined, combined, rawLocal, QKV_WIDTH);
        if (mask1 != 0.0f) {
            Mul(work, previous1, canonLocal[QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask1, QKV_WIDTH);
            Add(combined, combined, work, QKV_WIDTH);
        }
        if (mask2 != 0.0f) {
            Mul(work, previous2, canonLocal[2 * QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask2, QKV_WIDTH);
            Add(combined, combined, work, QKV_WIDTH);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void BackwardRmsRope(
        LocalTensor<float> &combined, LocalTensor<float> &gradOutput,
        LocalTensor<float> &weight, LocalTensor<float> &cosLocal,
        LocalTensor<float> &sinLocal, LocalTensor<float> &scratch,
        LocalTensor<float> &work, LocalTensor<float> &dCombined,
        LocalTensor<float> &partial, uint32_t offset, uint32_t partialOffset)
    {
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            Mul(scratch[base], combined[base], combined[base], HEAD_DIM);
            ReduceSum(scratch[QKV_WIDTH + head], scratch[base],
                      scratch[QKV_WIDTH + HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Muls(scratch[QKV_WIDTH + 16], scratch[QKV_WIDTH], 1.0f / HEAD_DIM, 8);
        Adds(scratch[QKV_WIDTH + 16], scratch[QKV_WIDTH + 16], eps, 8);
        Ln(scratch[QKV_WIDTH + 8], scratch[QKV_WIDTH + 16], 8);
        Muls(scratch[QKV_WIDTH + 8], scratch[QKV_WIDTH + 8], -0.5f, 8);
        Exp(scratch[QKV_WIDTH + 8], scratch[QKV_WIDTH + 8], 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            const float inverse = scratch.GetValue(QKV_WIDTH + 8 + head);
            Adds(work[base], gradOutput[base], 0.0f, HEAD_DIM);
            Mul(scratch[base], gradOutput[base], cosLocal, ROPE_HALF);
            Mul(scratch[base + ROPE_HALF], gradOutput[base + ROPE_HALF],
                sinLocal, ROPE_HALF);
            Add(work[base], scratch[base], scratch[base + ROPE_HALF], ROPE_HALF);
            Mul(scratch[base], gradOutput[base + ROPE_HALF], cosLocal, ROPE_HALF);
            Mul(scratch[base + ROPE_HALF], gradOutput[base], sinLocal, ROPE_HALF);
            Sub(work[base + ROPE_HALF], scratch[base],
                scratch[base + ROPE_HALF], ROPE_HALF);
            Mul(dCombined[base], work[base], weight[head * HEAD_DIM], HEAD_DIM);
            Mul(scratch[base], work[base], combined[base], HEAD_DIM);
            Muls(scratch[base], scratch[base], inverse, HEAD_DIM);
            Add(partial[partialOffset + head * HEAD_DIM],
                partial[partialOffset + head * HEAD_DIM], scratch[base], HEAD_DIM);
            Mul(work[base], dCombined[base], combined[base], HEAD_DIM);
            ReduceSum(scratch[QKV_WIDTH + head], work[base],
                      scratch[QKV_WIDTH + HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            const float inverse = scratch.GetValue(QKV_WIDTH + 8 + head);
            const float dot = scratch.GetValue(QKV_WIDTH + head);
            Muls(dCombined[base], dCombined[base], inverse, HEAD_DIM);
            Muls(work[base], combined[base],
                 inverse * inverse * inverse * dot / HEAD_DIM, HEAD_DIM);
            Sub(dCombined[base], dCombined[base], work[base], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuffer, previous1Buffer, previous2Buffer, canonBuffer;
    TBuf<TPosition::VECCALC> canonRawBuffer, workBuffer;
    TBuf<TPosition::VECCALC> qNormBuffer, kNormBuffer, cosBuffer, sinBuffer;
    TBuf<TPosition::VECCALC> v0Buffer, gradOutputBuffer;
    TBuf<TPosition::VECCALC> combinedBuffer, dCombinedBuffer, dV0Buffer, partialBuffer;
    GlobalTensor<float> rawGm, canonGm, qNormGm, kNormGm, cosGm, sinGm;
    GlobalTensor<float> v0Gm, valueMixGm, m1Gm, m2Gm, gradOutputGm;
    GlobalTensor<float> dCombinedGm, dV0Gm, partialsGm;
    uint32_t rows, tokens;
    float eps;
    bool firstLayer;
};

template <typename T>
class PackedQkvRawBackwardKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR canon, GM_ADDR m1, GM_ADDR m2, GM_ADDR dCombined, GM_ADDR dRaw,
        uint32_t rows, uint32_t tokens)
    {
        canonGm.SetGlobalBuffer((__gm__ float*)canon);
        m1Gm.SetGlobalBuffer((__gm__ float*)m1);
        m2Gm.SetGlobalBuffer((__gm__ float*)m2);
        dCombinedGm.SetGlobalBuffer((__gm__ T*)dCombined);
        dRawGm.SetGlobalBuffer((__gm__ T*)dRaw);
        this->rows = rows;
        this->tokens = tokens;
        pipe.InitBuffer(canonBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(canonRawBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(currentBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(next1Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(next2Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(dRawBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(workBuffer, QKV_WIDTH * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(currentInputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
            pipe.InitBuffer(next1InputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
            pipe.InitBuffer(next2InputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
            pipe.InitBuffer(dRawInputBuffer, QKV_WIDTH * sizeof(bfloat16_t));
        }
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> canonLocal = canonBuffer.Get<float>();
        LocalTensor<float> canonRaw = canonRawBuffer.Get<float>();
        LocalTensor<float> current = currentBuffer.Get<float>();
        LocalTensor<float> next1 = next1Buffer.Get<float>();
        LocalTensor<float> next2 = next2Buffer.Get<float>();
        LocalTensor<float> dRaw = dRawBuffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        DataCopy(canonLocal, canonGm, QKV_WIDTH * 3);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            const uint32_t token = row % tokens;
            const bool hasNext1 = token + 1 < tokens;
            const bool hasNext2 = token + 2 < tokens;
            const uint32_t next1Row = hasNext1 ? row + 1 : row;
            const uint32_t next2Row = hasNext2 ? row + 2 : row;
            const float mask1 = hasNext1 ? m1Gm.GetValue(row + 1) : 0.0f;
            const float mask2 = hasNext2 ? m2Gm.GetValue(row + 2) : 0.0f;
            if constexpr (sizeof(T) == 2) {
                LocalTensor<bfloat16_t> currentInput = currentInputBuffer.Get<bfloat16_t>();
                LocalTensor<bfloat16_t> next1Input = next1InputBuffer.Get<bfloat16_t>();
                LocalTensor<bfloat16_t> next2Input = next2InputBuffer.Get<bfloat16_t>();
                DataCopy(currentInput, dCombinedGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
                DataCopy(next1Input, dCombinedGm[(uint64_t)next1Row * QKV_WIDTH], QKV_WIDTH);
                DataCopy(next2Input, dCombinedGm[(uint64_t)next2Row * QKV_WIDTH], QKV_WIDTH);
                PipeBarrier<PIPE_ALL>();
                Cast(current, currentInput, RoundMode::CAST_NONE, QKV_WIDTH);
                Cast(next1, next1Input, RoundMode::CAST_NONE, QKV_WIDTH);
                Cast(next2, next2Input, RoundMode::CAST_NONE, QKV_WIDTH);
            } else {
                DataCopy(current, dCombinedGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
                DataCopy(next1, dCombinedGm[(uint64_t)next1Row * QKV_WIDTH], QKV_WIDTH);
                DataCopy(next2, dCombinedGm[(uint64_t)next2Row * QKV_WIDTH], QKV_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            Mul(dRaw, current, canonLocal, QKV_WIDTH);
            Add(dRaw, dRaw, current, QKV_WIDTH);
            if (mask1 != 0.0f) {
                Mul(work, next1, canonLocal[QKV_WIDTH], QKV_WIDTH);
                Muls(work, work, mask1, QKV_WIDTH);
                Add(dRaw, dRaw, work, QKV_WIDTH);
            }
            if (mask2 != 0.0f) {
                Mul(work, next2, canonLocal[2 * QKV_WIDTH], QKV_WIDTH);
                Muls(work, work, mask2, QKV_WIDTH);
                Add(dRaw, dRaw, work, QKV_WIDTH);
            }
            if (token == 0) {
                Mul(work, current, canonLocal[QKV_WIDTH], QKV_WIDTH);
                Muls(work, work, m1Gm.GetValue(row), QKV_WIDTH);
                Add(dRaw, dRaw, work, QKV_WIDTH);
            }
            if (token <= 1) {
                Mul(work, current, canonLocal[2 * QKV_WIDTH], QKV_WIDTH);
                Muls(work, work, m2Gm.GetValue(row), QKV_WIDTH);
                Add(dRaw, dRaw, work, QKV_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
            if constexpr (sizeof(T) == 2) {
                LocalTensor<bfloat16_t> packed = dRawInputBuffer.Get<bfloat16_t>();
                Cast(packed, dRaw, RoundMode::CAST_RINT, QKV_WIDTH);
                PipeBarrier<PIPE_ALL>();
                DataCopy(dRawGm[(uint64_t)row * QKV_WIDTH], packed, QKV_WIDTH);
            } else {
                DataCopy(dRawGm[(uint64_t)row * QKV_WIDTH], dRaw, QKV_WIDTH);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> canonBuffer, canonRawBuffer, currentBuffer;
    TBuf<TPosition::VECCALC> next1Buffer, next2Buffer, dRawBuffer, workBuffer;
    TBuf<TPosition::VECCALC> currentInputBuffer, next1InputBuffer, next2InputBuffer;
    TBuf<TPosition::VECCALC> dRawInputBuffer;
    GlobalTensor<float> canonGm, m1Gm, m2Gm;
    GlobalTensor<T> dCombinedGm, dRawGm;
    uint32_t rows, tokens;
};

class PackedQkvReduceBackwardKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR partials, GM_ADDR dCanon, GM_ADDR dQNorm, GM_ADDR dKNorm,
        GM_ADDR dValueMix, uint32_t blocks)
    {
        partialsGm.SetGlobalBuffer((__gm__ float*)partials);
        dCanonGm.SetGlobalBuffer((__gm__ float*)dCanon);
        dQNormGm.SetGlobalBuffer((__gm__ float*)dQNorm);
        dKNormGm.SetGlobalBuffer((__gm__ float*)dKNorm);
        dValueMixGm.SetGlobalBuffer((__gm__ float*)dValueMix);
        this->blocks = blocks;
        pipe.InitBuffer(partialBuffer, QKV_BACKWARD_PARTIAL_WIDTH * sizeof(float));
        pipe.InitBuffer(reducedBuffer, QKV_BACKWARD_PARTIAL_WIDTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> partial = partialBuffer.Get<float>();
        LocalTensor<float> reduced = reducedBuffer.Get<float>();
        Duplicate(reduced, 0.0f, QKV_BACKWARD_PARTIAL_WIDTH);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t block = 0; block < blocks; ++block) {
            DataCopy(partial, partialsGm[(uint64_t)block * QKV_BACKWARD_PARTIAL_WIDTH],
                     QKV_BACKWARD_PARTIAL_WIDTH);
            PipeBarrier<PIPE_ALL>();
            Add(reduced, reduced, partial, QKV_BACKWARD_PARTIAL_WIDTH);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(dCanonGm, reduced, QKV_BACKWARD_Q_OFFSET);
        DataCopy(dQNormGm, reduced[QKV_BACKWARD_Q_OFFSET], VALUE_WIDTH);
        DataCopy(dKNormGm, reduced[QKV_BACKWARD_K_OFFSET], VALUE_WIDTH);
        dValueMixGm.SetValue(0, reduced.GetValue(QKV_BACKWARD_MIX_OFFSET));
        dValueMixGm.SetValue(1, reduced.GetValue(QKV_BACKWARD_MIX_OFFSET + 1));
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> partialBuffer, reducedBuffer;
    GlobalTensor<float> partialsGm, dCanonGm, dQNormGm, dKNormGm, dValueMixGm;
    uint32_t blocks;
};

constexpr uint32_t PACKED_BWD_TILE_ROWS = 4;
constexpr uint32_t PACKED_BWD_OUT_ROWS = 2;

template <typename T>
class PackedQkvBackwardTiledKernel {
    static constexpr uint32_t TILE_ROWS = sizeof(T) == 2 ? 6 : PACKED_BWD_TILE_ROWS;
    static constexpr uint32_t UB_BYTES =
        2 * TILE_ROWS * QKV_WIDTH * sizeof(T) +
        PACKED_BWD_OUT_ROWS * QKV_WIDTH * sizeof(float) +
        2 * TILE_ROWS * ROPE_HALF * sizeof(float) +
        TILE_ROWS * VALUE_WIDTH * sizeof(float) +
        (3 * QKV_WIDTH + QKV_WIDTH + 2 * VALUE_WIDTH + QKV_WIDTH +
         QKV_BACKWARD_PARTIAL_WIDTH + QKV_WIDTH + 2 * HEAD_DIM + TILE_ROWS * 16 +
         4 * QKV_WIDTH) * sizeof(float) +
        (sizeof(T) == 2 ?
         (PACKED_BWD_OUT_ROWS * QKV_WIDTH + TILE_ROWS * VALUE_WIDTH) * sizeof(T) : 0);
    static_assert(UB_BYTES <= 160 * 1024, "packed QKV backward UB exceeds 160 KiB");
public:
    __aicore__ inline void Init(
        GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
        GM_ADDR sin, GM_ADDR v0, GM_ADDR invRms, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
        GM_ADDR gradQ, GM_ADDR gradK, GM_ADDR gradV,
        GM_ADDR dCombined, GM_ADDR dV0, GM_ADDR partials,
        uint32_t rows, float eps, bool firstLayer)
    {
        rawGm.SetGlobalBuffer((__gm__ T*)raw);
        canonGm.SetGlobalBuffer((__gm__ float*)canon);
        qNormGm.SetGlobalBuffer((__gm__ float*)qNorm);
        kNormGm.SetGlobalBuffer((__gm__ float*)kNorm);
        cosGm.SetGlobalBuffer((__gm__ float*)cos);
        sinGm.SetGlobalBuffer((__gm__ float*)sin);
        v0Gm.SetGlobalBuffer((__gm__ T*)v0);
        invRmsGm.SetGlobalBuffer((__gm__ float*)invRms);
        valueMixGm.SetGlobalBuffer((__gm__ float*)valueMix);
        m1Gm.SetGlobalBuffer((__gm__ float*)m1);
        m2Gm.SetGlobalBuffer((__gm__ float*)m2);
        gradQGm.SetGlobalBuffer((__gm__ T*)gradQ);
        gradKGm.SetGlobalBuffer((__gm__ T*)gradK);
        gradVGm.SetGlobalBuffer((__gm__ T*)gradV);
        dCombinedGm.SetGlobalBuffer((__gm__ T*)dCombined);
        dV0Gm.SetGlobalBuffer((__gm__ T*)dV0);
        partialsGm.SetGlobalBuffer((__gm__ float*)partials);
        this->rows = rows;
        this->eps = eps;
        this->firstLayer = firstLayer;
        pipe.InitBuffer(rawQueue, 1, TILE_ROWS * QKV_WIDTH * sizeof(T));
        pipe.InitBuffer(gradQueue, 1, TILE_ROWS * QKV_WIDTH * sizeof(T));
        pipe.InitBuffer(outputQueue, 1, PACKED_BWD_OUT_ROWS * QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(cosQueue, 1, TILE_ROWS * ROPE_HALF * sizeof(float));
        pipe.InitBuffer(sinQueue, 1, TILE_ROWS * ROPE_HALF * sizeof(float));
        pipe.InitBuffer(v0Buffer, TILE_ROWS * VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(canonBuffer, QKV_WIDTH * 3 * sizeof(float));
        pipe.InitBuffer(workBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(qNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(kNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(combinedBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(partialBuffer, QKV_BACKWARD_PARTIAL_WIDTH * sizeof(float));
        pipe.InitBuffer(scratchBuffer, (QKV_WIDTH + 2 * HEAD_DIM) * sizeof(float));
        pipe.InitBuffer(invRmsBuffer, TILE_ROWS * 16 * sizeof(float));
        pipe.InitBuffer(rawFloatBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(gradFloatBuffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous1Buffer, QKV_WIDTH * sizeof(float));
        pipe.InitBuffer(previous2Buffer, QKV_WIDTH * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(outputInputBuffer,
                            PACKED_BWD_OUT_ROWS * QKV_WIDTH * sizeof(bfloat16_t));
            pipe.InitBuffer(v0InputBuffer, TILE_ROWS * VALUE_WIDTH * sizeof(bfloat16_t));
        }
        copyEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> canonLocal = canonBuffer.Get<float>();
        LocalTensor<float> qNorm = qNormBuffer.Get<float>();
        LocalTensor<float> kNorm = kNormBuffer.Get<float>();
        LocalTensor<float> partial = partialBuffer.Get<float>();
        DataCopy(canonLocal, canonGm, QKV_WIDTH * 3);
        DataCopy(qNorm, qNormGm, VALUE_WIDTH);
        DataCopy(kNorm, kNormGm, VALUE_WIDTH);
        Duplicate(partial, 0.0f, QKV_BACKWARD_PARTIAL_WIDTH);
        PipeBarrier<PIPE_ALL>();
        const float mix0 = valueMixGm.GetValue(0);
        const float mix1 = valueMixGm.GetValue(1);
        uint32_t start = GetBlockIdx() * TILE_ROWS;
        if (start >= rows) {
            WritePartials(partial);
            return;
        }
        CopyIn(start, TileCount(start));
        while (true) {
            const uint32_t next = start + GetBlockNum() * TILE_ROWS;
            Compute(start, TileCount(start), canonLocal, qNorm, kNorm, partial, mix0, mix1);
            if (next >= rows) {
                break;
            }
            start = next;
            CopyIn(start, TileCount(start));
        }
        WritePartials(partial);
    }

private:
    __aicore__ inline uint32_t TileCount(uint32_t start) const
    {
        return rows - start < TILE_ROWS ? rows - start : TILE_ROWS;
    }

    __aicore__ inline void CopyIn(uint32_t start, uint32_t count)
    {
        LocalTensor<T> rawLocal = rawQueue.AllocTensor<T>();
        LocalTensor<T> gradLocal = gradQueue.AllocTensor<T>();
        LocalTensor<float> cosLocal = cosQueue.AllocTensor<float>();
        LocalTensor<float> sinLocal = sinQueue.AllocTensor<float>();
        DataCopy(rawLocal, rawGm[(uint64_t)start * QKV_WIDTH], count * QKV_WIDTH);
        const DataCopyParams separate(count, VALUE_WIDTH * sizeof(T) / 32, 0,
            (QKV_WIDTH - VALUE_WIDTH) * sizeof(T) / 32);
        DataCopy(gradLocal, gradQGm[(uint64_t)start * VALUE_WIDTH], separate);
        DataCopy(gradLocal[VALUE_WIDTH], gradKGm[(uint64_t)start * VALUE_WIDTH], separate);
        DataCopy(gradLocal[2 * VALUE_WIDTH], gradVGm[(uint64_t)start * VALUE_WIDTH], separate);
        DataCopy(cosLocal, cosGm[(uint64_t)start * ROPE_HALF], count * ROPE_HALF);
        DataCopy(sinLocal, sinGm[(uint64_t)start * ROPE_HALF], count * ROPE_HALF);
        rawQueue.EnQue(rawLocal);
        gradQueue.EnQue(gradLocal);
        cosQueue.EnQue(cosLocal);
        sinQueue.EnQue(sinLocal);
    }

    __aicore__ inline void Compute(
        uint32_t start, uint32_t count, LocalTensor<float> canonLocal,
        LocalTensor<float> qNorm, LocalTensor<float> kNorm,
        LocalTensor<float> partial, float mix0, float mix1)
    {
        LocalTensor<T> rawLocal = rawQueue.DeQue<T>();
        LocalTensor<T> gradLocal = gradQueue.DeQue<T>();
        LocalTensor<float> cosLocal = cosQueue.DeQue<float>();
        LocalTensor<float> sinLocal = sinQueue.DeQue<float>();
        LocalTensor<float> v0Local = v0Buffer.Get<float>();
        LocalTensor<float> work = workBuffer.Get<float>();
        LocalTensor<float> combined = combinedBuffer.Get<float>();
        LocalTensor<float> scratch = scratchBuffer.Get<float>();
        LocalTensor<float> invRms = invRmsBuffer.Get<float>();
        DataCopy(invRms, invRmsGm[(uint64_t)start * 16], count * 16);
        SetFlag<HardEvent::MTE2_V>(copyEvent);
        WaitFlag<HardEvent::MTE2_V>(copyEvent);
        if (!firstLayer) {
            if constexpr (sizeof(T) == 2) {
                LocalTensor<bfloat16_t> input = v0InputBuffer.Get<bfloat16_t>();
                DataCopy(input, v0Gm[(uint64_t)start * VALUE_WIDTH], count * VALUE_WIDTH);
                PipeBarrier<PIPE_ALL>();
                Cast(v0Local, input, RoundMode::CAST_NONE, count * VALUE_WIDTH);
            } else {
                DataCopy(v0Local, v0Gm[(uint64_t)start * VALUE_WIDTH], count * VALUE_WIDTH);
            }
            SetFlag<HardEvent::MTE2_V>(copyEvent);
            WaitFlag<HardEvent::MTE2_V>(copyEvent);
        }
        const uint32_t halves = (count + PACKED_BWD_OUT_ROWS - 1) / PACKED_BWD_OUT_ROWS;
        for (uint32_t half = 0; half < halves; ++half) {
            const uint32_t localBase = half * PACKED_BWD_OUT_ROWS;
            const uint32_t outCount = count - localBase < PACKED_BWD_OUT_ROWS ?
                count - localBase : PACKED_BWD_OUT_ROWS;
            LocalTensor<float> output = outputQueue.AllocTensor<float>();
            for (uint32_t index = 0; index < outCount; ++index) {
                const uint32_t localRow = localBase + index;
                const uint32_t row = start + localRow;
                LocalTensor<float> current = rawFloatBuffer.Get<float>();
                LocalTensor<float> gradOutput = gradFloatBuffer.Get<float>();
                if constexpr (sizeof(T) == 2) {
                    Cast(current, rawLocal[localRow * QKV_WIDTH], RoundMode::CAST_NONE, QKV_WIDTH);
                    Cast(gradOutput, gradLocal[localRow * QKV_WIDTH], RoundMode::CAST_NONE, QKV_WIDTH);
                } else {
                    Adds(current, rawLocal[localRow * QKV_WIDTH], 0.0f, QKV_WIDTH);
                    Adds(gradOutput, gradLocal[localRow * QKV_WIDTH], 0.0f, QKV_WIDTH);
                }
                LocalTensor<float> dCombined = output[index * QKV_WIDTH];
                LocalTensor<float> state = v0Local[localRow * VALUE_WIDTH];
                LocalTensor<float> previous1 = previous1Buffer.Get<float>();
                LocalTensor<float> previous2 = previous2Buffer.Get<float>();
                const float mask1 = m1Gm.GetValue(row);
                const float mask2 = m2Gm.GetValue(row);
                if (mask1 != 0.0f) {
                    LoadPrevious(previous1, rawLocal, localRow, row, 1);
                }
                if (mask2 != 0.0f) {
                    LoadPrevious(previous2, rawLocal, localRow, row, 2);
                }
                Combine(current, previous1, previous2, canonLocal, work, combined, mask1, mask2);
                BackwardRmsRope(combined, gradOutput, qNorm,
                                cosLocal[localRow * ROPE_HALF], sinLocal[localRow * ROPE_HALF],
                                scratch, work, invRms[localRow * 16], dCombined, partial, 0,
                                QKV_BACKWARD_Q_OFFSET);
                BackwardRmsRope(combined, gradOutput, kNorm,
                                cosLocal[localRow * ROPE_HALF], sinLocal[localRow * ROPE_HALF],
                                scratch, work, invRms[localRow * 16 + 8], dCombined, partial,
                                VALUE_WIDTH, QKV_BACKWARD_K_OFFSET);
                if (firstLayer) {
                    Adds(dCombined[2 * VALUE_WIDTH], gradOutput[2 * VALUE_WIDTH],
                         0.0f, VALUE_WIDTH);
                    Duplicate(state, 0.0f, VALUE_WIDTH);
                } else {
                    Muls(dCombined[2 * VALUE_WIDTH], gradOutput[2 * VALUE_WIDTH],
                         mix0, VALUE_WIDTH);
                    Mul(work, gradOutput[2 * VALUE_WIDTH], combined[2 * VALUE_WIDTH],
                        VALUE_WIDTH);
                    ReduceSum(work[VALUE_WIDTH], work, work[VALUE_WIDTH + HEAD_DIM],
                              VALUE_WIDTH);
                    Mul(work, gradOutput[2 * VALUE_WIDTH], state, VALUE_WIDTH);
                    ReduceSum(work[VALUE_WIDTH + 1], work, work[VALUE_WIDTH + HEAD_DIM],
                              VALUE_WIDTH);
                    PipeBarrier<PIPE_ALL>();
                    partial.SetValue(QKV_BACKWARD_MIX_OFFSET,
                        partial.GetValue(QKV_BACKWARD_MIX_OFFSET) + work.GetValue(VALUE_WIDTH));
                    partial.SetValue(QKV_BACKWARD_MIX_OFFSET + 1,
                        partial.GetValue(QKV_BACKWARD_MIX_OFFSET + 1) +
                        work.GetValue(VALUE_WIDTH + 1));
                    Muls(state, gradOutput[2 * VALUE_WIDTH], mix1, VALUE_WIDTH);
                }
                Mul(work, dCombined, current, QKV_WIDTH);
                Add(partial, partial, work, QKV_WIDTH);
                if (mask1 != 0.0f) {
                    Mul(work, dCombined, previous1, QKV_WIDTH);
                    Muls(work, work, mask1, QKV_WIDTH);
                    Add(partial[QKV_WIDTH], partial[QKV_WIDTH], work, QKV_WIDTH);
                }
                if (mask2 != 0.0f) {
                    Mul(work, dCombined, previous2, QKV_WIDTH);
                    Muls(work, work, mask2, QKV_WIDTH);
                    Add(partial[2 * QKV_WIDTH], partial[2 * QKV_WIDTH], work, QKV_WIDTH);
                }
            }
            outputQueue.EnQue(output);
            LocalTensor<float> copy = outputQueue.DeQue<float>();
            if constexpr (sizeof(T) == 2) {
                LocalTensor<bfloat16_t> packed = outputInputBuffer.Get<bfloat16_t>();
                Cast(packed, copy, RoundMode::CAST_RINT, outCount * QKV_WIDTH);
                PipeBarrier<PIPE_ALL>();
                DataCopy(dCombinedGm[(uint64_t)(start + localBase) * QKV_WIDTH],
                         packed, outCount * QKV_WIDTH);
            } else {
                DataCopy(dCombinedGm[(uint64_t)(start + localBase) * QKV_WIDTH],
                         copy, outCount * QKV_WIDTH);
            }
            outputQueue.FreeTensor(copy);
        }
        PipeBarrier<PIPE_ALL>();
        if constexpr (sizeof(T) == 2) {
            LocalTensor<bfloat16_t> packed = outputInputBuffer.Get<bfloat16_t>();
            Cast(packed, v0Local, RoundMode::CAST_RINT, count * VALUE_WIDTH);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dV0Gm[(uint64_t)start * VALUE_WIDTH], packed, count * VALUE_WIDTH);
        } else {
            DataCopy(dV0Gm[(uint64_t)start * VALUE_WIDTH], v0Local, count * VALUE_WIDTH);
        }
        PipeBarrier<PIPE_ALL>();
        rawQueue.FreeTensor(rawLocal);
        gradQueue.FreeTensor(gradLocal);
        cosQueue.FreeTensor(cosLocal);
        sinQueue.FreeTensor(sinLocal);
    }

    __aicore__ inline void LoadRaw(LocalTensor<float> destination, uint32_t row)
    {
        PipeBarrier<PIPE_ALL>();
        if constexpr (sizeof(T) == 2) {
            LocalTensor<bfloat16_t> input = v0InputBuffer.Get<bfloat16_t>();
            DataCopy(input, rawGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
            SetFlag<HardEvent::MTE2_V>(copyEvent);
            WaitFlag<HardEvent::MTE2_V>(copyEvent);
            Cast(destination, input, RoundMode::CAST_NONE, QKV_WIDTH);
        } else {
            DataCopy(destination, rawGm[(uint64_t)row * QKV_WIDTH], QKV_WIDTH);
            SetFlag<HardEvent::MTE2_V>(copyEvent);
            WaitFlag<HardEvent::MTE2_V>(copyEvent);
        }
    }

    __aicore__ inline void LoadPrevious(
        LocalTensor<float> destination, LocalTensor<T> rawLocal,
        uint32_t localRow, uint32_t row, uint32_t lag)
    {
        if (localRow >= lag) {
            if constexpr (sizeof(T) == 2) {
                Cast(destination, rawLocal[(localRow - lag) * QKV_WIDTH],
                     RoundMode::CAST_NONE, QKV_WIDTH);
            } else {
                Adds(destination, rawLocal[(localRow - lag) * QKV_WIDTH], 0.0f, QKV_WIDTH);
            }
        } else {
            LoadRaw(destination, row - lag);
        }
    }

    __aicore__ inline void Combine(
        LocalTensor<float> current, LocalTensor<float> previous1,
        LocalTensor<float> previous2, LocalTensor<float> canonLocal,
        LocalTensor<float> work, LocalTensor<float> combined, float mask1, float mask2)
    {
        Mul(combined, current, canonLocal, QKV_WIDTH);
        Add(combined, combined, current, QKV_WIDTH);
        if (mask1 != 0.0f) {
            Mul(work, previous1, canonLocal[QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask1, QKV_WIDTH);
            Add(combined, combined, work, QKV_WIDTH);
        }
        if (mask2 != 0.0f) {
            Mul(work, previous2, canonLocal[2 * QKV_WIDTH], QKV_WIDTH);
            Muls(work, work, mask2, QKV_WIDTH);
            Add(combined, combined, work, QKV_WIDTH);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void BackwardRmsRope(
        LocalTensor<float> combined, LocalTensor<float> gradOutput,
        LocalTensor<float> weight, LocalTensor<float> cosLocal,
        LocalTensor<float> sinLocal, LocalTensor<float> scratch,
        LocalTensor<float> work, LocalTensor<float> invRms, LocalTensor<float> dCombined,
        LocalTensor<float> partial, uint32_t offset, uint32_t partialOffset)
    {
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            const float inverse = invRms.GetValue(head);
            Adds(work[base], gradOutput[base], 0.0f, HEAD_DIM);
            Mul(scratch[base], gradOutput[base], cosLocal, ROPE_HALF);
            Mul(scratch[base + ROPE_HALF], gradOutput[base + ROPE_HALF],
                sinLocal, ROPE_HALF);
            Add(work[base], scratch[base], scratch[base + ROPE_HALF], ROPE_HALF);
            Mul(scratch[base], gradOutput[base + ROPE_HALF], cosLocal, ROPE_HALF);
            Mul(scratch[base + ROPE_HALF], gradOutput[base], sinLocal, ROPE_HALF);
            Sub(work[base + ROPE_HALF], scratch[base],
                scratch[base + ROPE_HALF], ROPE_HALF);
            Mul(dCombined[base], work[base], weight[head * HEAD_DIM], HEAD_DIM);
            Mul(scratch[base], work[base], combined[base], HEAD_DIM);
            Muls(scratch[base], scratch[base], inverse, HEAD_DIM);
            Add(partial[partialOffset + head * HEAD_DIM],
                partial[partialOffset + head * HEAD_DIM], scratch[base], HEAD_DIM);
            Mul(work[base], dCombined[base], combined[base], HEAD_DIM);
            ReduceSum(scratch[QKV_WIDTH + head], work[base],
                      scratch[QKV_WIDTH + HEAD_DIM], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t base = offset + head * HEAD_DIM;
            const float inverse = invRms.GetValue(head);
            const float dot = scratch.GetValue(QKV_WIDTH + head);
            Muls(dCombined[base], dCombined[base], inverse, HEAD_DIM);
            Muls(work[base], combined[base],
                 inverse * inverse * inverse * dot / HEAD_DIM, HEAD_DIM);
            Sub(dCombined[base], dCombined[base], work[base], HEAD_DIM);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WritePartials(LocalTensor<float> partial)
    {
        PipeBarrier<PIPE_ALL>();
        DataCopy(partialsGm[(uint64_t)GetBlockIdx() * QKV_BACKWARD_PARTIAL_WIDTH],
                 partial, QKV_BACKWARD_PARTIAL_WIDTH);
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 1> rawQueue, gradQueue, cosQueue, sinQueue;
    TQue<TPosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> v0Buffer, canonBuffer, workBuffer;
    TBuf<TPosition::VECCALC> qNormBuffer, kNormBuffer, combinedBuffer;
    TBuf<TPosition::VECCALC> partialBuffer, scratchBuffer, invRmsBuffer;
    TBuf<TPosition::VECCALC> rawFloatBuffer, gradFloatBuffer, previous1Buffer, previous2Buffer;
    TBuf<TPosition::VECCALC> outputInputBuffer, v0InputBuffer;
    GlobalTensor<T> rawGm, v0Gm, gradQGm, gradKGm, gradVGm, dCombinedGm, dV0Gm;
    GlobalTensor<float> canonGm, qNormGm, kNormGm, cosGm, sinGm;
    GlobalTensor<float> invRmsGm, valueMixGm, m1Gm, m2Gm, partialsGm;
    uint32_t rows;
    float eps;
    bool firstLayer;
    event_t copyEvent;
};

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_bwd_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR invRms, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR gradQ, GM_ADDR gradK, GM_ADDR gradV,
    GM_ADDR dCombined, GM_ADDR dV0, GM_ADDR partials,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer)
{
    PackedQkvBackwardTiledKernel<float> op;
    op.Init(raw, canon, qNorm, kNorm, cos, sin, v0, invRms, valueMix, m1, m2,
            gradQ, gradK, gradV, dCombined, dV0, partials, rows, eps, firstLayer != 0);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_bwd_bf16_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR invRms, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR gradQ, GM_ADDR gradK, GM_ADDR gradV,
    GM_ADDR dCombined, GM_ADDR dV0, GM_ADDR partials,
    uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer)
{
    PackedQkvBackwardTiledKernel<bfloat16_t> op;
    op.Init(raw, canon, qNorm, kNorm, cos, sin, v0, invRms, valueMix, m1, m2,
            gradQ, gradK, gradV, dCombined, dV0, partials, rows, eps, firstLayer != 0);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_raw_bwd_kernel(
    GM_ADDR canon, GM_ADDR m1, GM_ADDR m2, GM_ADDR dCombined, GM_ADDR dRaw,
    uint32_t rows, uint32_t tokens)
{
    PackedQkvRawBackwardKernel<float> op;
    op.Init(canon, m1, m2, dCombined, dRaw, rows, tokens);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_raw_bwd_bf16_kernel(
    GM_ADDR canon, GM_ADDR m1, GM_ADDR m2, GM_ADDR dCombined, GM_ADDR dRaw,
    uint32_t rows, uint32_t tokens)
{
    PackedQkvRawBackwardKernel<bfloat16_t> op;
    op.Init(canon, m1, m2, dCombined, dRaw, rows, tokens);
    op.Process();
}

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_reduce_bwd_kernel(
    GM_ADDR partials, GM_ADDR dCanon, GM_ADDR dQNorm, GM_ADDR dKNorm,
    GM_ADDR dValueMix, uint32_t blocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PackedQkvReduceBackwardKernel op;
    op.Init(partials, dCanon, dQNorm, dKNorm, dValueMix, blocks);
    op.Process();
}

class NgramLookupKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR tail, GM_ADDR bounds, GM_ADDR token, GM_ADDR boundary,
        GM_ADDR bigramKeys, GM_ADDR bigramRows, GM_ADDR trigramKeys,
        GM_ADDR trigramRows, GM_ADDR table, GM_ADDR output, uint32_t batch,
        uint32_t bigramCount, uint32_t trigramCount, int64_t vocab)
    {
        tailGm.SetGlobalBuffer((__gm__ int64_t*)tail);
        boundsGm.SetGlobalBuffer((__gm__ uint8_t*)bounds);
        tokenGm.SetGlobalBuffer((__gm__ int64_t*)token);
        boundaryGm.SetGlobalBuffer((__gm__ uint8_t*)boundary);
        bigramKeysGm.SetGlobalBuffer((__gm__ int64_t*)bigramKeys);
        bigramRowsGm.SetGlobalBuffer((__gm__ int64_t*)bigramRows);
        trigramKeysGm.SetGlobalBuffer((__gm__ int64_t*)trigramKeys);
        trigramRowsGm.SetGlobalBuffer((__gm__ int64_t*)trigramRows);
        tableGm.SetGlobalBuffer((__gm__ float*)table);
        outputGm.SetGlobalBuffer((__gm__ float*)output);
        this->batch = batch;
        this->bigramCount = bigramCount;
        this->trigramCount = trigramCount;
        this->vocab = vocab;
        pipe.InitBuffer(outputBuffer, HEAD_DIM * sizeof(float));
        pipe.InitBuffer(selectedBuffer, 4 * sizeof(int64_t));
    }

    __aicore__ inline int64_t Search(GlobalTensor<int64_t> &keys,
                                     GlobalTensor<int64_t> &rows,
                                     uint32_t count, int64_t query)
    {
        if (query < 0) {
            return 0;
        }
        uint32_t left = 0;
        uint32_t right = count;
        while (left < right) {
            const uint32_t middle = left + (right - left) / 2;
            if (keys.GetValue(middle) < query) {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        if (left < count && keys.GetValue(left) == query) {
            return rows.GetValue(left);
        }
        return 0;
    }

    template <bool SaveRows>
    __aicore__ inline void Process(GM_ADDR selectedRows)
    {
        GlobalTensor<int64_t> selectedRowsGm;
        if constexpr (SaveRows) {
            selectedRowsGm.SetGlobalBuffer((__gm__ int64_t*)selectedRows);
        }
        LocalTensor<float> output = outputBuffer.Get<float>();
        LocalTensor<int64_t> selected = selectedBuffer.Get<int64_t>();
        for (uint32_t row = GetBlockIdx(); row < batch; row += GetBlockNum()) {
            const int64_t current = tokenGm.GetValue(row);
            const int64_t previous = tailGm.GetValue(row * 2 + 1);
            const int64_t previous2 = tailGm.GetValue(row * 2);
            const bool reset = boundaryGm.GetValue(row) != 0;
            const int64_t bigramQuery = reset ? -1 : previous * vocab + current;
            const bool trigramOk = !reset && boundsGm.GetValue(row * 2 + 1) == 0;
            const int64_t trigramQuery = trigramOk ?
                (previous2 * vocab + previous) * vocab + current : -1;
            const int64_t bigram = Search(bigramKeysGm, bigramRowsGm, bigramCount, bigramQuery);
            const int64_t trigram = Search(trigramKeysGm, trigramRowsGm, trigramCount, trigramQuery);
            const int64_t tableRow = trigram != 0 ? trigram : bigram;
            if constexpr (SaveRows) {
                selected.SetValue(0, tableRow);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(selectedRowsGm[row], selected,
                            DataCopyExtParams(1, sizeof(int64_t), 0, 0, 0));
            }
            DataCopy(output, tableGm[tableRow * HEAD_DIM], HEAD_DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outputGm[(uint64_t)row * HEAD_DIM], output, HEAD_DIM);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> outputBuffer;
    TBuf<TPosition::VECCALC> selectedBuffer;
    GlobalTensor<int64_t> tailGm, tokenGm, bigramKeysGm, bigramRowsGm;
    GlobalTensor<int64_t> trigramKeysGm, trigramRowsGm;
    GlobalTensor<uint8_t> boundsGm, boundaryGm;
    GlobalTensor<float> tableGm, outputGm;
    uint32_t batch, bigramCount, trigramCount;
    int64_t vocab;
};

extern "C" __global__ __aicore__ void haidass_ngram_lookup_kernel(
    GM_ADDR tail, GM_ADDR bounds, GM_ADDR token, GM_ADDR boundary,
    GM_ADDR bigramKeys, GM_ADDR bigramRows, GM_ADDR trigramKeys,
    GM_ADDR trigramRows, GM_ADDR table, GM_ADDR output, uint32_t batch,
    uint32_t bigramCount, uint32_t trigramCount, int64_t vocab)
{
    NgramLookupKernel op;
    op.Init(tail, bounds, token, boundary, bigramKeys, bigramRows, trigramKeys,
            trigramRows, table, output, batch, bigramCount, trigramCount, vocab);
    op.Process<false>(nullptr);
}

extern "C" __global__ __aicore__ void haidass_ngram_lookup_train_kernel(
    GM_ADDR tail, GM_ADDR bounds, GM_ADDR token, GM_ADDR boundary,
    GM_ADDR bigramKeys, GM_ADDR bigramRows, GM_ADDR trigramKeys,
    GM_ADDR trigramRows, GM_ADDR table, GM_ADDR output, GM_ADDR selectedRows,
    uint32_t batch, uint32_t bigramCount, uint32_t trigramCount, int64_t vocab)
{
    NgramLookupKernel op;
    op.Init(tail, bounds, token, boundary, bigramKeys, bigramRows, trigramKeys,
            trigramRows, table, output, batch, bigramCount, trigramCount, vocab);
    op.Process<true>(selectedRows);
}
