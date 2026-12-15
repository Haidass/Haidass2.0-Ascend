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
        pipe.InitBuffer(qNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(kNormBuffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(cosBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(sinBuffer, ROPE_HALF * sizeof(float));
        pipe.InitBuffer(v0Buffer, VALUE_WIDTH * sizeof(float));
        pipe.InitBuffer(valueMixBuffer, 2 * sizeof(float));
        pipe.InitBuffer(outputBuffer, QKV_WIDTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> rawLocal = rawBuffer.Get<float>();
        LocalTensor<float> previous1 = previous1Buffer.Get<float>();
        LocalTensor<float> previous2 = previous2Buffer.Get<float>();
        LocalTensor<float> canonLocal = canonBuffer.Get<float>();
        LocalTensor<float> qNorm = qNormBuffer.Get<float>();
        LocalTensor<float> kNorm = kNormBuffer.Get<float>();
        LocalTensor<float> cosLocal = cosBuffer.Get<float>();
        LocalTensor<float> sinLocal = sinBuffer.Get<float>();
        LocalTensor<float> v0Local = v0Buffer.Get<float>();
        LocalTensor<float> valueMix = valueMixBuffer.Get<float>();
        LocalTensor<float> output = outputBuffer.Get<float>();

        DataCopy(canonLocal, canonGm, QKV_WIDTH * 3);
        DataCopy(qNorm, qNormGm, VALUE_WIDTH);
        DataCopy(kNorm, kNormGm, VALUE_WIDTH);
        DataCopy(valueMix, valueMixGm, 2);
        PipeBarrier<PIPE_ALL>();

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
            for (uint32_t channel = 0; channel < QKV_WIDTH; ++channel) {
                const float current = rawLocal.GetValue(channel);
                const float combined = current * (1.0f + canonLocal.GetValue(channel * 3)) +
                    previous1.GetValue(channel) * mask1 * canonLocal.GetValue(channel * 3 + 1) +
                    previous2.GetValue(channel) * mask2 * canonLocal.GetValue(channel * 3 + 2);
                output.SetValue(channel, combined);
            }

            NormalizeRope(output, qNorm, cosLocal, sinLocal, 0);
            NormalizeRope(output, kNorm, cosLocal, sinLocal, VALUE_WIDTH);
            const float mix0 = valueMix.GetValue(0);
            const float mix1 = valueMix.GetValue(1);
            for (uint32_t channel = 0; channel < VALUE_WIDTH; ++channel) {
                const float value = output.GetValue(VALUE_WIDTH + channel);
                if (firstLayer) {
                    v0Local.SetValue(channel, value);
                } else {
                    output.SetValue(VALUE_WIDTH + channel,
                                    mix0 * value + mix1 * v0Local.GetValue(channel));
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
    TBuf<TPosition::VECCALC> qNormBuffer, kNormBuffer, cosBuffer, sinBuffer;
    TBuf<TPosition::VECCALC> v0Buffer, valueMixBuffer, outputBuffer;
    GlobalTensor<float> rawGm, historyGm, canonGm, qNormGm, kNormGm;
    GlobalTensor<float> cosGm, sinGm, v0Gm, valueMixGm, m1Gm, m2Gm, outputGm;
    uint32_t rows, tokens;
    bool decode, firstLayer;
    float eps;
};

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

extern "C" __global__ __aicore__ void haidass_packed_qkv_post_fwd_kernel(
    GM_ADDR raw, GM_ADDR canon, GM_ADDR qNorm, GM_ADDR kNorm, GM_ADDR cos,
    GM_ADDR sin, GM_ADDR v0, GM_ADDR valueMix, GM_ADDR m1, GM_ADDR m2,
    GM_ADDR output, uint32_t rows, uint32_t tokens, float eps, uint32_t firstLayer)
{
    QkvPostKernel op;
    op.Init(raw, raw, canon, qNorm, kNorm, cos, sin, v0, valueMix, m1, m2,
            output, rows, tokens, false, firstLayer != 0, eps);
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

    __aicore__ inline void Process()
    {
        LocalTensor<float> output = outputBuffer.Get<float>();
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
            DataCopy(output, tableGm[tableRow * HEAD_DIM], HEAD_DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outputGm[(uint64_t)row * HEAD_DIM], output, HEAD_DIM);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> outputBuffer;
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
    op.Process();
}
