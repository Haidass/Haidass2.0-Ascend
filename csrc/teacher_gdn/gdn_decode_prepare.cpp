#include "kernel_operator.h"
#include "activation/sigmoid.h"
#include "reduce/reduce.h"

using namespace AscendC;

namespace {
constexpr uint32_t MAX_K_HEADS = 16;
constexpr uint32_t MAX_V_HEADS = 48;
constexpr uint32_t HEAD_DIM = 128;
constexpr uint32_t Q_SIZE = MAX_K_HEADS * HEAD_DIM;
constexpr uint32_t K_SIZE = MAX_K_HEADS * HEAD_DIM;
constexpr uint32_t V_SIZE = MAX_V_HEADS * HEAD_DIM;
constexpr uint32_t PACKED_SIZE = Q_SIZE + K_SIZE + V_SIZE;
constexpr uint32_t HEADS_PADDED = 64;
constexpr uint32_t WORK_FLOATS = 1024;
constexpr uint32_t MAX_TOKENS = 96;
constexpr uint32_t SEQ_CAPACITY = 128;
constexpr float L2_EPS = 1e-6f;

class GdnDecodePrepare {
public:
    __aicore__ inline void Init(GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR beta,
                                GM_ADDR actualSeqLengths)
    {
        mixedQkvGm_.SetGlobalBuffer((__gm__ bfloat16_t *)mixedQkv);
        aGm_.SetGlobalBuffer((__gm__ bfloat16_t *)a);
        bGm_.SetGlobalBuffer((__gm__ bfloat16_t *)b);
        aLogGm_.SetGlobalBuffer((__gm__ float *)aLog);
        dtBiasGm_.SetGlobalBuffer((__gm__ bfloat16_t *)dtBias);
        queryGm_.SetGlobalBuffer((__gm__ bfloat16_t *)query);
        keyGm_.SetGlobalBuffer((__gm__ bfloat16_t *)key);
        valueGm_.SetGlobalBuffer((__gm__ bfloat16_t *)value);
        gGm_.SetGlobalBuffer((__gm__ float *)g);
        betaGm_.SetGlobalBuffer((__gm__ bfloat16_t *)beta);
        actualSeqLengthsGm_.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengths);

        pipe_.InitBuffer(mixedQkvQueue_, 1, PACKED_SIZE * sizeof(bfloat16_t));
        pipe_.InitBuffer(aQueue_, 1, HEADS_PADDED * sizeof(bfloat16_t));
        pipe_.InitBuffer(bQueue_, 1, HEADS_PADDED * sizeof(bfloat16_t));
        pipe_.InitBuffer(aLogQueue_, 1, HEADS_PADDED * sizeof(float));
        pipe_.InitBuffer(dtBiasQueue_, 1, HEADS_PADDED * sizeof(bfloat16_t));
        pipe_.InitBuffer(queryQueue_, 1, Q_SIZE * sizeof(bfloat16_t));
        pipe_.InitBuffer(keyQueue_, 1, K_SIZE * sizeof(bfloat16_t));
        pipe_.InitBuffer(valueQueue_, 1, V_SIZE * sizeof(bfloat16_t));
        pipe_.InitBuffer(gQueue_, 1, HEADS_PADDED * sizeof(float));
        pipe_.InitBuffer(betaQueue_, 1, HEADS_PADDED * sizeof(bfloat16_t));
        pipe_.InitBuffer(actualSeqLengthsQueue_, 1, SEQ_CAPACITY * sizeof(int32_t));
        pipe_.InitBuffer(workBuffer_, WORK_FLOATS * sizeof(float));
        work_ = workBuffer_.Get<float>();
    }

    __aicore__ inline void Process(uint32_t numTokens, uint32_t abRowStride,
                                   uint32_t numKHeads, uint32_t numVHeads)
    {
        if (GetBlockIdx() == 0) {
            LocalTensor<int32_t> actualSeqLengths = actualSeqLengthsQueue_.AllocTensor<int32_t>();
            for (uint32_t index = 0; index < SEQ_CAPACITY; ++index) {
                actualSeqLengths.SetValue(index, index >= 1 && index <= numTokens ? 1 : 0);
            }
            actualSeqLengthsQueue_.EnQue(actualSeqLengths);
            actualSeqLengths = actualSeqLengthsQueue_.DeQue<int32_t>();
            DataCopyPad(actualSeqLengthsGm_, actualSeqLengths,
                        DataCopyParams{1, static_cast<uint16_t>((numTokens + 1) * sizeof(int32_t)), 0, 0});
            actualSeqLengthsQueue_.FreeTensor(actualSeqLengths);
        }
        for (uint32_t token = GetBlockIdx(); token < numTokens; token += GetBlockNum()) {
            ProcessToken(token, abRowStride, numKHeads, numVHeads);
        }
    }

private:
    __aicore__ inline void NormalizeHead(const LocalTensor<bfloat16_t> &src,
                                         const LocalTensor<bfloat16_t> &dst)
    {
        LocalTensor<float> value = work_[0];
        LocalTensor<float> square = work_[HEAD_DIM];
        LocalTensor<float> rstd = work_[2 * HEAD_DIM];
        Cast(value, src, RoundMode::CAST_NONE, HEAD_DIM);
        Mul(square, value, value, HEAD_DIM);
        PipeBarrier<PIPE_V>();
        ReduceSum(rstd, square, work_[3 * HEAD_DIM], HEAD_DIM);
        PipeBarrier<PIPE_V>();
        Adds(rstd, rstd, L2_EPS, 1);
        PipeBarrier<PIPE_V>();
        event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
        const float scale = 1.0f / sqrt(rstd.GetValue(0));
        Muls(value, value, scale, HEAD_DIM);
        Cast(dst, value, RoundMode::CAST_RINT, HEAD_DIM);
    }

    __aicore__ inline void ProcessToken(uint32_t token, uint32_t abRowStride,
                                        uint32_t numKHeads, uint32_t numVHeads)
    {
        const uint32_t qSize = numKHeads * HEAD_DIM;
        const uint32_t kSize = qSize;
        const uint32_t vSize = numVHeads * HEAD_DIM;
        const uint32_t packedSize = qSize + kSize + vSize;
        LocalTensor<bfloat16_t> packed = mixedQkvQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> aLocal = aQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> bLocal = bQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> aLogLocal = aLogQueue_.AllocTensor<float>();
        LocalTensor<bfloat16_t> dtBiasLocal = dtBiasQueue_.AllocTensor<bfloat16_t>();
        DataCopyPad(packed, mixedQkvGm_[token * packedSize],
                    DataCopyParams{1, static_cast<uint16_t>(packedSize * sizeof(bfloat16_t)), 0, 0},
                    DataCopyPadParams{});
        DataCopyPad(aLocal, aGm_[token * abRowStride],
                    DataCopyParams{1, static_cast<uint16_t>(numVHeads * sizeof(bfloat16_t)), 0, 0},
                    DataCopyPadParams{});
        DataCopyPad(bLocal, bGm_[token * abRowStride],
                    DataCopyParams{1, static_cast<uint16_t>(numVHeads * sizeof(bfloat16_t)), 0, 0},
                    DataCopyPadParams{});
        DataCopyPad(aLogLocal, aLogGm_,
                    DataCopyParams{1, static_cast<uint16_t>(numVHeads * sizeof(float)), 0, 0},
                    DataCopyPadParams{});
        DataCopyPad(dtBiasLocal, dtBiasGm_,
                    DataCopyParams{1, static_cast<uint16_t>(numVHeads * sizeof(bfloat16_t)), 0, 0},
                    DataCopyPadParams{});
        mixedQkvQueue_.EnQue(packed);
        aQueue_.EnQue(aLocal);
        bQueue_.EnQue(bLocal);
        aLogQueue_.EnQue(aLogLocal);
        dtBiasQueue_.EnQue(dtBiasLocal);
        packed = mixedQkvQueue_.DeQue<bfloat16_t>();
        aLocal = aQueue_.DeQue<bfloat16_t>();
        bLocal = bQueue_.DeQue<bfloat16_t>();
        aLogLocal = aLogQueue_.DeQue<float>();
        dtBiasLocal = dtBiasQueue_.DeQue<bfloat16_t>();

        LocalTensor<bfloat16_t> query = queryQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> key = keyQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> value = valueQueue_.AllocTensor<bfloat16_t>();
        LocalTensor<float> g = gQueue_.AllocTensor<float>();
        LocalTensor<bfloat16_t> beta = betaQueue_.AllocTensor<bfloat16_t>();

        for (uint32_t head = 0; head < numKHeads; ++head) {
            NormalizeHead(packed[head * HEAD_DIM], query[head * HEAD_DIM]);
            NormalizeHead(packed[qSize + head * HEAD_DIM], key[head * HEAD_DIM]);
        }
        DataCopy(value, packed[qSize + kSize], vSize);

        LocalTensor<float> aFloat = work_[384];
        LocalTensor<float> bFloat = work_[448];
        LocalTensor<float> x = work_[512];
        LocalTensor<float> tmp = work_[576];
        LocalTensor<float> softplus = work_[640];
        LocalTensor<float> aExp = work_[704];
        LocalTensor<float> betaFloat = work_[768];
        LocalTensor<float> dtBiasFloat = work_[832];
        Cast(aFloat, aLocal, RoundMode::CAST_NONE, HEADS_PADDED);
        Cast(bFloat, bLocal, RoundMode::CAST_NONE, HEADS_PADDED);
        Cast(dtBiasFloat, dtBiasLocal, RoundMode::CAST_NONE, HEADS_PADDED);
        Add(x, aFloat, dtBiasFloat, HEADS_PADDED);
        Abs(tmp, x, HEADS_PADDED);
        Muls(tmp, tmp, -1.0f, HEADS_PADDED);
        Exp(tmp, tmp, HEADS_PADDED);
        Adds(tmp, tmp, 1.0f, HEADS_PADDED);
        Ln(tmp, tmp, HEADS_PADDED);
        Maxs(softplus, x, 0.0f, HEADS_PADDED);
        Add(softplus, softplus, tmp, HEADS_PADDED);
        Exp(aExp, aLogLocal, HEADS_PADDED);
        Muls(aExp, aExp, -1.0f, HEADS_PADDED);
        Mul(g, aExp, softplus, HEADS_PADDED);
        Sigmoid(betaFloat, bFloat, HEADS_PADDED);
        Cast(beta, betaFloat, RoundMode::CAST_RINT, HEADS_PADDED);
        PipeBarrier<PIPE_V>();

        queryQueue_.EnQue(query);
        keyQueue_.EnQue(key);
        valueQueue_.EnQue(value);
        gQueue_.EnQue(g);
        betaQueue_.EnQue(beta);
        mixedQkvQueue_.FreeTensor(packed);
        aQueue_.FreeTensor(aLocal);
        bQueue_.FreeTensor(bLocal);
        aLogQueue_.FreeTensor(aLogLocal);
        dtBiasQueue_.FreeTensor(dtBiasLocal);

        query = queryQueue_.DeQue<bfloat16_t>();
        key = keyQueue_.DeQue<bfloat16_t>();
        value = valueQueue_.DeQue<bfloat16_t>();
        g = gQueue_.DeQue<float>();
        beta = betaQueue_.DeQue<bfloat16_t>();
        DataCopyPad(queryGm_[token * qSize], query,
                    DataCopyParams{1, static_cast<uint16_t>(qSize * sizeof(bfloat16_t)), 0, 0});
        DataCopyPad(keyGm_[token * kSize], key,
                    DataCopyParams{1, static_cast<uint16_t>(kSize * sizeof(bfloat16_t)), 0, 0});
        DataCopyPad(valueGm_[token * vSize], value,
                    DataCopyParams{1, static_cast<uint16_t>(vSize * sizeof(bfloat16_t)), 0, 0});
        DataCopyPad(gGm_[token * numVHeads], g,
                    DataCopyParams{1, static_cast<uint16_t>(numVHeads * sizeof(float)), 0, 0});
        DataCopyPad(betaGm_[token * numVHeads], beta,
                    DataCopyParams{1, static_cast<uint16_t>(numVHeads * sizeof(bfloat16_t)), 0, 0});
        queryQueue_.FreeTensor(query);
        keyQueue_.FreeTensor(key);
        valueQueue_.FreeTensor(value);
        gQueue_.FreeTensor(g);
        betaQueue_.FreeTensor(beta);
    }

    GlobalTensor<bfloat16_t> mixedQkvGm_, aGm_, bGm_, dtBiasGm_, queryGm_, keyGm_, valueGm_, betaGm_;
    GlobalTensor<float> aLogGm_, gGm_;
    GlobalTensor<int32_t> actualSeqLengthsGm_;
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> mixedQkvQueue_, aQueue_, bQueue_, aLogQueue_, dtBiasQueue_;
    TQue<QuePosition::VECOUT, 1> queryQueue_, keyQueue_, valueQueue_, gQueue_, betaQueue_;
    TQue<QuePosition::VECOUT, 1> actualSeqLengthsQueue_;
    TBuf<TPosition::VECCALC> workBuffer_;
    LocalTensor<float> work_;
};
} // namespace

extern "C" __global__ __aicore__ void gdn_decode_prepare(
    GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR beta,
    GM_ADDR actualSeqLengths, uint32_t numTokens, uint32_t abRowStride,
    uint32_t numKHeads, uint32_t numVHeads)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GdnDecodePrepare op;
    op.Init(mixedQkv, a, b, aLog, dtBias, query, key, value, g, beta, actualSeqLengths);
    op.Process(numTokens, abRowStride, numKHeads, numVHeads);
}
