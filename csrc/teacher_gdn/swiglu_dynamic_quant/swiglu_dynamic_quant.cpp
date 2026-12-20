#include "kernel_operator.h"
#include "reduce/reduce.h"

using namespace AscendC;

namespace {
constexpr uint32_t HALF_WIDTH = 17408;
constexpr uint32_t INPUT_WIDTH = 2 * HALF_WIDTH;
constexpr uint32_t TILE = 1024;
constexpr uint32_t TILES_PER_ROW = HALF_WIDTH / TILE;
constexpr uint32_t WORK_ITEMS = 8 * TILE;
constexpr float QUANT_MAX = 127.0f;

template <bool Bf16Intermediate>
class SwigluDynamicQuant {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale)
    {
        xGm_.SetGlobalBuffer((__gm__ bfloat16_t *)x);
        yGm_.SetGlobalBuffer((__gm__ int8_t *)y);
        scaleGm_.SetGlobalBuffer((__gm__ float *)scale);
        pipe_.InitBuffer(gateQueue_, 1, TILE * sizeof(bfloat16_t));
        pipe_.InitBuffer(upQueue_, 1, TILE * sizeof(bfloat16_t));
        pipe_.InitBuffer(yQueue_, 1, TILE * sizeof(int8_t));
        pipe_.InitBuffer(scaleQueue_, 1, 8 * sizeof(float));
        pipe_.InitBuffer(hBuffer_, HALF_WIDTH * sizeof(float));
        pipe_.InitBuffer(hBf16Buffer_, TILE * sizeof(bfloat16_t));
        pipe_.InitBuffer(workBuffer_, WORK_ITEMS * sizeof(float));
        hStorage_ = hBuffer_.Get<float>();
        hBf16_ = hBf16Buffer_.Get<bfloat16_t>();
        work_ = workBuffer_.Get<float>();
    }

    __aicore__ inline void Process(uint32_t rows)
    {
        for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            ProcessRow(row);
            if (row + GetBlockNum() < rows) {
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    __aicore__ inline float ScalarValue(const LocalTensor<float> &value)
    {
        event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
        return value.GetValue(0);
    }

    __aicore__ inline float ComputeRow(uint32_t row)
    {
        LocalTensor<float> gate = work_[0];
        LocalTensor<float> up = work_[TILE];
        LocalTensor<float> temporary = work_[2 * TILE];
        LocalTensor<float> one = work_[3 * TILE];
        LocalTensor<float> absolute = work_[5 * TILE];
        LocalTensor<float> reduced = work_[6 * TILE];
        LocalTensor<float> reduceWork = work_[7 * TILE];
        Duplicate(one, 1.0f, TILE);
        float absmax = 0.0f;
        for (uint32_t tile = 0; tile < TILES_PER_ROW; ++tile) {
            const uint32_t offset = tile * TILE;
            LocalTensor<bfloat16_t> gateInput = gateQueue_.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> upInput = upQueue_.AllocTensor<bfloat16_t>();
            DataCopyPad(gateInput, xGm_[row * INPUT_WIDTH + offset],
                        DataCopyParams{1, TILE * sizeof(bfloat16_t), 0, 0}, DataCopyPadParams{});
            DataCopyPad(upInput, xGm_[row * INPUT_WIDTH + HALF_WIDTH + offset],
                        DataCopyParams{1, TILE * sizeof(bfloat16_t), 0, 0}, DataCopyPadParams{});
            gateQueue_.EnQue(gateInput);
            upQueue_.EnQue(upInput);
            gateInput = gateQueue_.DeQue<bfloat16_t>();
            upInput = upQueue_.DeQue<bfloat16_t>();

            Cast(gate, gateInput, RoundMode::CAST_NONE, TILE);
            Cast(up, upInput, RoundMode::CAST_NONE, TILE);
            Muls(temporary, gate, -1.0f, TILE);
            Exp(temporary, temporary, TILE);
            Adds(temporary, temporary, 1.0f, TILE);
            Div(temporary, one, temporary, TILE);
            LocalTensor<float> h = hStorage_[offset];
            Mul(h, gate, temporary, TILE);
            Mul(h, h, up, TILE);
            if constexpr (Bf16Intermediate) {
                Cast(hBf16_, h, RoundMode::CAST_RINT, TILE);
                PipeBarrier<PIPE_V>();
                Cast(h, hBf16_, RoundMode::CAST_NONE, TILE);
            }
            PipeBarrier<PIPE_V>();
            Abs(absolute, h, TILE);
            PipeBarrier<PIPE_V>();
            ReduceMax(reduced, absolute, reduceWork, TILE);
            const float tileMax = ScalarValue(reduced);
            absmax = tileMax > absmax ? tileMax : absmax;
            gateQueue_.FreeTensor(gateInput);
            upQueue_.FreeTensor(upInput);
        }
        return absmax;
    }

    __aicore__ inline void WriteScale(uint32_t row, float scale)
    {
        LocalTensor<float> output = scaleQueue_.AllocTensor<float>();
        output.SetValue(0, scale);
        scaleQueue_.EnQue(output);
        output = scaleQueue_.DeQue<float>();
        DataCopyPad(scaleGm_[row], output, DataCopyParams{1, sizeof(float), 0, 0});
        scaleQueue_.FreeTensor(output);
    }

    __aicore__ inline void QuantizeRow(uint32_t row, float scale)
    {
        LocalTensor<float> denominator = work_[3 * TILE];
        LocalTensor<float> quantized = work_[4 * TILE];
        LocalTensor<half> quantizedHalf = hBf16_.ReinterpretCast<half>();
        Duplicate(denominator, scale, TILE);
        for (uint32_t tile = 0; tile < TILES_PER_ROW; ++tile) {
            const uint32_t offset = tile * TILE;
            LocalTensor<float> h = hStorage_[offset];
            Div(quantized, h, denominator, TILE);
            Maxs(quantized, quantized, -QUANT_MAX, TILE);
            Mins(quantized, quantized, QUANT_MAX, TILE);
            LocalTensor<int8_t> output = yQueue_.AllocTensor<int8_t>();
            Cast(quantizedHalf, quantized, RoundMode::CAST_RINT, TILE);
            PipeBarrier<PIPE_V>();
            Cast(output, quantizedHalf, RoundMode::CAST_RINT, TILE);
            yQueue_.EnQue(output);
            output = yQueue_.DeQue<int8_t>();
            DataCopyPad(yGm_[row * HALF_WIDTH + offset], output,
                        DataCopyParams{1, TILE * sizeof(int8_t), 0, 0});
            yQueue_.FreeTensor(output);
        }
    }

    __aicore__ inline void ProcessRow(uint32_t row)
    {
        const float absmax = ComputeRow(row);
        const float scale = absmax / QUANT_MAX;
        const float safeScale = absmax > 0.0f ? scale : 1.0f;
        WriteScale(row, scale);
        QuantizeRow(row, safeScale);
    }

    GlobalTensor<bfloat16_t> xGm_;
    GlobalTensor<int8_t> yGm_;
    GlobalTensor<float> scaleGm_;
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> gateQueue_, upQueue_;
    TQue<QuePosition::VECOUT, 1> yQueue_, scaleQueue_;
    TBuf<TPosition::VECCALC> hBuffer_, hBf16Buffer_, workBuffer_;
    LocalTensor<float> hStorage_, work_;
    LocalTensor<bfloat16_t> hBf16_;
};
} // namespace

extern "C" __global__ __aicore__ void swiglu_dynamic_quant_bf16(
    GM_ADDR x, GM_ADDR y, GM_ADDR scale, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SwigluDynamicQuant<true> op;
    op.Init(x, y, scale);
    op.Process(rows);
}

extern "C" __global__ __aicore__ void swiglu_dynamic_quant_fp32(
    GM_ADDR x, GM_ADDR y, GM_ADDR scale, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SwigluDynamicQuant<false> op;
    op.Init(x, y, scale);
    op.Process(rows);
}
