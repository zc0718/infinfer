// Conan::ImportStart
#pragma once
#include <cmath>
#include <cstddef>
#include <stdint.h>

#include <infinfer/runtime/tensor.h>
// Conan::ImportEnd

/* The fp32 order is part of the contract, so it is pinned in the source rather than in the build:
 * every kernel and every composition accumulates in the order written, never as a fused
 * multiply-add. Clang honours the standard pragma, GCC needs its own spelling, and MSVC does not
 * contract unless asked. Without the pin, Apple clang on arm64 fuses the tail of a dot product and
 * the bitwise comparison against the training reference fails by one ulp (gaps G-231); the build
 * files are the template's surface, which is why this cannot be a compile flag here.
 *
 * fp32 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC 不主动融合。没有这个钉子，
 * Apple clang 在 arm64 上会把点积尾部融成 FMA，与训练参考的逐位比较就差一个 ulp（gaps G-231）；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/*!
 * @ingroup group_runtime
 * @file shape_internal.hpp
 *
 * @brief [en] Shape arithmetic shared by the L2 operators; not part of the public API.
 * @brief [zh] L2 算子共用的尺寸算术；不属于公开 API。
 * @note [en] There is exactly one spelling of "how many outputs fit along one axis",
 *            because two spellings drift. It was about to be copied into the pooling
 *            operator as well, which is the point at which a helper is cheaper than a
 *            second copy.
 * @note [zh] "一条轴能放下几个输出"只有一种写法，因为两种写法必然漂移。它本来快要
 *            被复制进池化算子，而那正是"抽一个 helper 比复制第二份更便宜"的临界点。
 * @since 0.1.0
 */

namespace infr_detail {

/**
 * @brief [en] Output extent for a strided window with symmetric zero padding (floor).
 * @brief [zh] 带对称零填充的滑动窗口输出长度（向下取整）。
 * @param in [en] Input extent along this axis.
 * @param in [zh] 该轴上的输入长度。
 * @param kernel [en] Window extent; 0 is rejected.
 * @param kernel [zh] 窗口长度；0 被拒绝。
 * @param pad [en] Padding on each side.
 * @param pad [zh] 每侧的填充量。
 * @param stride [en] Step between windows; 0 is rejected.
 * @param stride [zh] 相邻窗口的步长；0 被拒绝。
 * @param out [en] Receives the extent; untouched on failure.
 * @param out [zh] 接收输出长度；失败时不改动。
 * @return INFR_OK, or INFR_ERR_INVALID_ARGUMENT when the window cannot fit at all.
 * @note [en] The window may hang off the *end* (floor drops the partial one) but may
 *            not be longer than the padded input: that case has no output at all and
 *            is an argument error rather than an empty result.
 * @note [zh] 窗口可以从**末端**溢出（向下取整丢掉不完整的那一个），但不能比补齐后的
 *            输入还长：那种情况一个输出都没有，属于参数错误而不是空结果。
 * @since 0.1.0
 */
inline infr_status out_extent(uint32_t in, uint32_t kernel, uint32_t pad, uint32_t stride, uint32_t* out) {
    if (stride == 0U || kernel == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t padded = in + (2U * pad);
    if (padded < kernel) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *out = ((padded - kernel) / stride) + 1U;
    return INFR_OK;
}

/**
 * @brief [en] Output extent when the two sides are padded differently.
 * @brief [zh] 两侧填充不同时的输出长度。
 * @since 0.1.0
 */
inline infr_status out_extent_asym(uint32_t in, uint32_t kernel, uint32_t pad_lo, uint32_t pad_hi, uint32_t stride,
                                   uint32_t* out) {
    if (stride == 0U || kernel == 0U || in + pad_lo + pad_hi < kernel) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *out = ((in + pad_lo + pad_hi - kernel) / stride) + 1U;
    return INFR_OK;
}

/**
 * @brief [en] Whether a tensor is fp32 and unquantized -- the only dtype the L2
 *            operators currently promise.
 * @brief [zh] 张量是否为 fp32 且未量化——这是 L2 算子目前唯一承诺的类型。
 * @param tensor [en] Tensor to inspect; must not be NULL.
 * @param tensor [zh] 要检查的张量；不得为 NULL。
 * @return True when `dtype == INFR_DTYPE_F32` and `quant.kind == INFR_QUANT_NONE`.
 * @since 0.1.0
 */
inline bool is_f32(const infr_tensor* tensor) {
    return tensor->dtype == INFR_DTYPE_F32 && tensor->quant.kind == INFR_QUANT_NONE;
}

/**
 * @brief [en] Whether a quantisation record is a usable per-tensor INT8 record.
 * @brief [zh] 量化记录是否为可用的逐张量 INT8 记录。
 * @since 0.1.0
 */
inline bool per_tensor_i8_ok(const infr_quant& quant) {
    return quant.kind == INFR_QUANT_PER_TENSOR && quant.scale > 0.0F;
}

/**
 * @brief [en] Decode one INT8 byte with a per-tensor record into its real value.
 * @brief [zh] 用逐张量记录把一个 INT8 字节解成实值。
 * @since 0.1.0
 */
inline float dequantize_i8(int8_t value, const infr_quant& quant) {
    return (static_cast<float>(value) - static_cast<float>(quant.zero_point)) * quant.scale;
}

/**
 * @brief [en] Quantise one real value with a per-tensor record: round half away from zero, add
 *            the zero point, saturate to int8.
 * @brief [zh] 用逐张量记录把实值量化：半远离零舍入、加零点、饱和到 int8。
 * @since 0.1.0
 */
inline int8_t quantize_i8(float value, const infr_quant& quant) {
    const float scaled = std::round(value / quant.scale) + static_cast<float>(quant.zero_point);
    if (scaled <= -128.0F) {
        return static_cast<int8_t>(-128);
    }
    if (scaled >= 127.0F) {
        return static_cast<int8_t>(127);
    }
    return static_cast<int8_t>(scaled);
}

/**
 * @brief [en] Scale for one channel of a per-tensor or per-channel record.
 * @brief [zh] 逐张量或逐通道记录中某一路的 scale。
 * @since 0.1.0
 */
inline float quant_channel_scale(const infr_quant& quant, uint32_t channel) {
    return quant.kind == INFR_QUANT_PER_CHANNEL && quant.channel_scales != nullptr ? quant.channel_scales[channel]
                                                                                   : quant.scale;
}

/**
 * @brief [en] Zero point for one channel of a per-tensor or per-channel record.
 * @brief [zh] 逐张量或逐通道记录中某一路的 zero point。
 * @since 0.1.0
 */
inline int32_t quant_channel_zero(const infr_quant& quant, uint32_t channel) {
    return quant.kind == INFR_QUANT_PER_CHANNEL && quant.channel_zero_points != nullptr
               ? quant.channel_zero_points[channel]
               : quant.zero_point;
}

/**
 * @brief [en] Whether an affine INT8 record is usable for a vector of `count` channels.
 * @brief [zh] 仿射 INT8 记录是否可用于 `count` 路向量。
 * @since 0.1.0
 */
inline bool affine_i8_ok(const infr_quant& quant, size_t count) {
    if (quant.kind == INFR_QUANT_PER_TENSOR) {
        return quant.scale > 0.0F;
    }
    if (quant.kind != INFR_QUANT_PER_CHANNEL || quant.channel_scales == nullptr || quant.channel_count != count) {
        return false;
    }
    for (size_t i = 0U; i < count; ++i) {
        if (!(quant.channel_scales[i] > 0.0F)) {
            return false;
        }
    }
    return true;
}

/**
 * @brief [en] Whether two quantisation records denote the same real-value mapping.
 * @brief [zh] 两个量化记录是否表示同一个实值映射。
 * @param a [en] First record; must not be NULL's pointee.
 * @param a [zh] 第一个记录。
 * @param b [en] Second record.
 * @param b [zh] 第二个记录。
 * @return True when the two records map bytes to real values identically.
 * @return [zh] 两个记录把字节映射到实值的方式完全相同时为真。
 * @note [en] This exists because of a measured external fact, not for tidiness: TFLite's own
 *            reference kernels refuse a `CONCATENATION` (and a pool, a resize, a transpose, a
 *            slice) whose operands carry even slightly different scales -- the converter run that
 *            produced the int8 baseline for this repo built such a graph and its validator
 *            stopped at `concatenation.cc: ... params.scale != output->params.scale` (G-339).
 *            The reason is the same one this library already states for mixed dtypes: an operator
 *            that moves bytes without arithmetic cannot change their meaning, so bytes moved
 *            between two different mappings produce a tensor whose values are wrong by a scale
 *            factor, and nothing downstream can tell.
 * @note [zh] 它存在是因为一个**实测的外部事实**，而不是为了整齐：TFLite 自己的参考内核会拒绝
 *            操作数 scale 哪怕只差一点点的 `CONCATENATION`（以及池化、缩放、转置、切片）——
 *            本轮为本仓产出 int8 基线的那次转换就造出了这样的图，而它的校验器停在
 *            `concatenation.cc: ... params.scale != output->params.scale`（G-339）。理由与
 *            本库为混 dtype 已经写过的那个完全相同：不做算术、只搬字节的算子不能改变字节的
 *            含义，否则搬完得到的是一个整体差了 scale 倍的张量，而下游无从分辨。
 * @note [en] `PER_CHANNEL` compares the declared arrays too, because two per-channel records with
 *            the same scalar arm can still disagree channel by channel. `requant_*` is not
 *            compared: those fields belong to kernels that compute, and a byte move has none.
 * @note [zh] `PER_CHANNEL` 还要比较声明的数组，因为两个逐通道记录可能标量那一支相同、逐通道却
 *            不同。`requant_*` 不参与比较：那些字段属于会做算术的内核，而搬字节的算子没有算术。
 * @since 0.1.0
 */
inline bool same_quant_mapping(const infr_quant& a, const infr_quant& b) {
    if (a.kind != b.kind) {
        return false;
    }
    if (a.kind == INFR_QUANT_NONE) {
        return true;
    }
    if (a.scale != b.scale || a.zero_point != b.zero_point) {
        return false;
    }
    if (a.kind == INFR_QUANT_PER_CHANNEL) {
        if (a.channel_count != b.channel_count || a.axis != b.axis) {
            return false;
        }
        for (uint32_t channel = 0U; channel < a.channel_count; ++channel) {
            const float scale_a = a.channel_scales != nullptr ? a.channel_scales[channel] : a.scale;
            const float scale_b = b.channel_scales != nullptr ? b.channel_scales[channel] : b.scale;
            if (scale_a != scale_b) {
                return false;
            }
            const int32_t zero_a = a.channel_zero_points != nullptr ? a.channel_zero_points[channel] : a.zero_point;
            const int32_t zero_b = b.channel_zero_points != nullptr ? b.channel_zero_points[channel] : b.zero_point;
            if (zero_a != zero_b) {
                return false;
            }
        }
    }
    return true;
}

/**
 * @brief [en] Advance a mixed-radix odometer and keep an offset in step with it.
 * @brief [zh] 推进混合进制里程计，并让偏移跟随它。
 * @param idx [en] Digits; modified in place.
 * @param idx [zh] 各位数字；就地修改。
 * @param dim [en] Radix of each digit.
 * @param dim [zh] 各位的进制。
 * @param delta [en] Offset contributed by one step of each digit.
 * @param delta [zh] 各位走一步贡献的偏移。
 * @param count [en] Number of digits, 1..INFR_TENSOR_MAX_RANK.
 * @param count [zh] 位数，1..INFR_TENSOR_MAX_RANK。
 * @param offset [en] Running offset; updated in place.
 * @param offset [zh] 运行中的偏移；就地更新。
 * @return [en] False when `count` is outside 1..INFR_TENSOR_MAX_RANK or once the odometer has run
 *         past its last position.
 * @return [zh] `count` 超出 1..INFR_TENSOR_MAX_RANK 时，或里程计走完最后一个位置后返回 false。
 * @note [en] This sits here for the same reason `out_extent` does: `transpose` and `slice` both
 *            walk a strided view, and a second spelling of the carry correction would drift. The
 *            correction subtracts `dim * delta` after having just added `delta`, which leaves
 *            the digit at 0 with its contribution removed -- an off-by-one-delta carry is the
 *            classic "one wrong element per row" bug, so the arithmetic is written out.
 * @note [zh] 它放在这里的理由和 `out_extent` 相同：`transpose` 与 `slice` 都要走带步长的视图，
 *            第二份进位修正的写法必然漂移。修正是刚加过 `delta` 之后再减 `dim * delta`，于是
 *            该位回到 0 且贡献被移除——少见/多减一个 `delta` 正是经典的「每行错一个元素」，
 *            所以把算术写明白。
 * @since 0.1.0
 */
inline bool advance_odometer(uint32_t* idx, const uint32_t* dim, const ptrdiff_t* delta, uint32_t count,
                             ptrdiff_t* offset) {
    if (count == 0U || count > INFR_TENSOR_MAX_RANK) {
        return false;
    }
    for (uint32_t a = count; a-- > 0U;) {
        ++idx[a];
        *offset += delta[a];
        if (idx[a] < dim[a]) {
            return true;
        }
        idx[a] = 0U;
        *offset -= static_cast<ptrdiff_t>(dim[a]) * delta[a];
    }
    return false;
}

} // namespace infr_detail
