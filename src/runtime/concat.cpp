// Conan::ImportStart
#include <limits>

#include <infinfer/runtime/graph.h>

#include "graph_internal.hpp"
#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Concatenation as an L2 composition: every input is a run of copies into a strided window of the output.
 * @brief [zh] 拼接作为 L2 组合：每个输入都是往输出里一个带步长的窗口做若干段拷贝。
 * @since 0.1.0
 */

/* Why this operator is shaped the way it is.
 *
 * Concatenation touches no arithmetic at all, which makes it tempting to write as one
 * hand-rolled loop with `memcpy` in the middle. It is not, for one reason: the composed
 * layer names the kernels it uses, and a gate checks those names, so a data-movement
 * operator has to be built out of a declared primitive. `copy` is that primitive.
 *
 * The loop is over *runs*, not over elements: with the concatenated axis innermost (the
 * NHWC channel case, which is what the real models do) each run is one pixel's channel
 * block, so a 56x56 concat of two 64-channel maps costs 2 x 3136 calls for 401 408
 * outputs -- 0.016 calls per output element, three orders of magnitude below the
 * one-call-per-element line the call-count metric draws. Getting that wrong is not a
 * hypothetical: it is the shape of three separate incidents (G-129, G-132).
 *
 * 为什么这个算子是现在这个形状。
 *
 * 拼接完全不碰算术，所以很容易写成中间一段 `memcpy` 的手工循环。之所以不那么写，原因
 * 只有一个：组合层要点名它用的内核，而门禁会核对这些名字，所以搬运类算子必须由被声明
 * 过的原语拼出来。`copy` 就是这个原语。
 *
 * 循环是按**段**而不是按元素：当被拼的轴在最内层（NHWC 的通道情形，也是真实模型的情形）
 * 每段就是"一个像素的通道块"，于是 56x56 上拼两张 64 通道图是 2 x 3136 次调用对应
 * 401 408 个输出——每输出元素 0.016 次调用，比「每元素一次」那条线低三个数量级。写错
 * 不是假设：那个形状已经造成过三次事故（G-129、G-132）。
 */

namespace {

/**
 * @brief [en] The three numbers a concat needs: how many runs, how long each is, how wide the output is.
 * @brief [zh] 拼接需要的三个数：多少段、每段多长、输出有多宽。
 */
struct concat_plan {
    /**
     * @brief [en] Runs per input: the product of the axes before the concatenated one.
     * @brief [zh] 每个输入的段数：被拼那条轴之前各轴长度之积。
     */
    uint32_t outer;
    /**
     * @brief [en] Elements after the concatenated axis, per unit of that axis.
     * @brief [zh] 被拼那条轴之后、每单位该轴的元素数。
     */
    uint32_t inner;
    /**
     * @brief [en] Sum of the axis extents across inputs.
     * @brief [zh] 各输入在该轴上的长度之和。
     */
    uint32_t total_axis;
};

/**
 * @brief [en] Validate the inputs against each other and against the output, and derive the plan.
 * @brief [zh] 校验各输入之间以及与输出之间的一致性，并推导 plan。
 * @note [en] Every axis except the concatenated one must agree exactly. That is not pedantry:
 *            a mismatched `W` would copy rows of the wrong length into the output and produce a
 *            tensor that is well-formed and wrong, which no downstream shape check catches.
 * @note [zh] 除被拼的那条轴外，每条轴都必须严格相等。这不是抠字眼：`W` 不一致会把长度
 *            不对的行拷进输出，产出一个形状合法但内容错误的张量，下游任何形状检查都发现不了。
 * @since 0.1.0
 */
infr_status build_concat_plan(const infr_tensor* const* inputs, const infr_concat_params* params,
                              const infr_tensor* output, concat_plan* plan) {
    if (params->input_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape& first = inputs[0]->shape;
    const uint32_t rank = first.rank;
    if (rank == 0U || rank > INFR_TENSOR_MAX_RANK || params->axis >= rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    uint32_t outer = 1U;
    for (uint32_t a = 0U; a < params->axis; ++a) {
        outer *= first.dims[a];
    }
    uint32_t inner = 1U;
    for (uint32_t a = params->axis + 1U; a < rank; ++a) {
        inner *= first.dims[a];
    }

    uint32_t total_axis = 0U;
    for (uint32_t i = 0U; i < params->input_count; ++i) {
        const infr_tensor* in = inputs[i];
        if (in == nullptr || in->data == nullptr) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        /* Two dtypes, and both are declared in the matrix: a concat moves runs, so int8 joins as
         * soon as `copy` has a one-byte width. Any other dtype is still refused by name rather
         * than silently reinterpreted.
         *
         * 两种 dtype，且都在矩阵里声明过：拼接搬的是段，所以 `copy` 有了一字节宽度之后 int8 就
         * 可以加入。其它 dtype 依旧按名拒绝，而不是悄悄重新解释。 */
        if (!infr_detail::is_f32(in) && in->dtype != INFR_DTYPE_I8 && in->dtype != INFR_DTYPE_F16) {
            return INFR_ERR_UNSUPPORTED;
        }
        if (in->dtype != inputs[0]->dtype) {
            /* Mixed dtypes would need a conversion per run, which is a different operator; refuse
             * instead of copying bytes that mean different things.
             *
             * 混 dtype 需要每段一次转换，那是另一个算子；这里拒绝，而不是搬含义不同的字节。 */
            return INFR_ERR_UNSUPPORTED;
        }
        if (!infr_detail::same_quant_mapping(inputs[0]->quant, in->quant)) {
            /* Same reasoning one level down: two int8 tensors with different scales are also a
             * conversion per run, and TFLite's own kernel refuses the graph that would be needed
             * to make them one (`concatenation.cc: params.scale != output->params.scale`, G-339).
             *
             * 同一理由再往下一层：两个 scale 不同的 int8 张量同样需要每段一次转换，而 TFLite 自己
             * 的内核也拒绝这种图（`concatenation.cc: params.scale != output->params.scale`，G-339）。 */
            return INFR_ERR_UNSUPPORTED;
        }
        if (in->shape.rank != rank) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < rank; ++a) {
            if (a != params->axis && in->shape.dims[a] != first.dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        total_axis += in->shape.dims[params->axis];
    }

    if (output->shape.rank != rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t a = 0U; a < rank; ++a) {
        const uint32_t want = (a == params->axis) ? total_axis : first.dims[a];
        if (output->shape.dims[a] != want) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }

    if (!infr_detail::same_quant_mapping(inputs[0]->quant, output->quant)) {
        /* The runs are copied, not converted, so the output has to agree with the inputs on what a
         * byte means (G-339).
         *
         * 段是**拷贝**而不是转换，所以输出必须与输入对一个字节的含义取得一致（G-339）。 */
        return INFR_ERR_UNSUPPORTED;
    }

    plan->outer = outer;
    plan->inner = inner;
    plan->total_axis = total_axis;
    return INFR_OK;
}

} // namespace

namespace {
template <typename Shapes>
infr_status concat_output_shape_core(const infr_concat_params* params, const Shapes& shapes, infr_shape* out_shape) {
    if (params == nullptr || out_shape == nullptr || params->input_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_shape* first = shapes.at(0U);
    if (first == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t rank = first->rank;
    if (rank == 0U || rank > INFR_TENSOR_MAX_RANK || params->axis >= rank) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    *out_shape = *first;
    uint32_t total_axis = 0U;
    for (uint32_t i = 0U; i < params->input_count; ++i) {
        const infr_shape* shape = shapes.at(i);
        if (shape == nullptr || shape->rank != rank) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t a = 0U; a < rank; ++a) {
            if (a != params->axis && shape->dims[a] != first->dims[a]) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
        }
        total_axis += shape->dims[params->axis];
    }
    /* The result is built through `infr_shape_init` rather than by overwriting `dims[axis]` on the
     * copy made above, because `elem_count` is **derived** from the dims and copying the input's
     * shape leaves the input's element count in place. Measured: a `[2,3]` joined with a `[2,3]`
     * along axis 1 returned dims `[2,6]` with `elem_count == 6`, so any caller that compared element
     * counts -- which is how a graph validates an output slot -- refused a perfectly legal
     * concatenation. The bug was invisible while this helper had no caller.
     *
     * 结果经 `infr_shape_init` 构造，而不是在上面的副本上改写 `dims[axis]`：`elem_count` 是由 dims
     * **推导**出来的，直接拷输入的形状会把输入的元素数留在原地。实测：`[2,3]` 与 `[2,3]` 沿轴 1 拼接
     * 返回 `dims == [2,6]` 而 `elem_count == 6`，于是任何按元素数比较的调用方——图校验输出槽正是这么
     * 做的——都会拒掉一次完全合法的拼接。这个 bug 在本函数没有调用方的时候是看不见的。 */
    uint32_t joined[INFR_TENSOR_MAX_RANK] = {0U, 0U, 0U, 0U};
    for (uint32_t a = 0U; a < rank; ++a) {
        joined[a] = a == params->axis ? total_axis : first->dims[a];
    }
    return infr_shape_init(out_shape, static_cast<uint8_t>(rank), joined);
}

struct TensorShapes {
    const infr_tensor* const* inputs;

    const infr_shape* at(uint32_t i) const {
        if (inputs[i] == nullptr) {
            return nullptr;
        }
        return &inputs[i]->shape;
    }
};

struct ShapePointers {
    const infr_shape* const* shapes;

    const infr_shape* at(uint32_t i) const { return shapes[i]; }
};
} // namespace

/**
 * @brief [en] Shape of the concatenation of `inputs` along `params->axis`.
 * @brief [zh] 各输入沿 `params->axis` 拼接后的形状。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_concat_output_shape(const infr_tensor* const* inputs, const infr_concat_params* params,
                                     infr_shape* out_shape) {
    if (inputs == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return concat_output_shape_core(params, TensorShapes{inputs}, out_shape);
}

namespace infr_detail {
infr_status concat_output_shape_from_shapes(const infr_shape* const* shapes, const infr_concat_params* params,
                                            infr_shape* out_shape) {
    if (shapes == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return concat_output_shape_core(params, ShapePointers{shapes}, out_shape);
}
} // namespace infr_detail

/**
 * @brief [en] fp32 concatenation of `params->input_count` tensors along one axis.
 * @brief [zh] 把 `params->input_count` 个张量沿一条轴做 fp32 拼接。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_concat_f32(const infr_tensor* const* inputs, const infr_concat_params* params, infr_tensor* output,
                            infr_workspace* workspace) {
    /* Concatenation allocates nothing; the parameter exists so the operator table stays
     * uniform. It is still required to be non-null, for the same reason as its siblings.
     *
     * 拼接不分配任何东西；这个参数存在只是为了算子表保持一致。它仍然必须非空，理由与
     * 同层的其它算子相同。 */
    (void)workspace;
    if (inputs == nullptr || params == nullptr || output == nullptr || workspace == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    concat_plan plan{};
    infr_status status = build_concat_plan(inputs, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }

    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    /* The element width comes from the output tensor, and the copy kernel is looked up for **that**
     * dtype instead of a hard-coded `F32`. The run arithmetic below is in elements either way, and
     * the kernel reads its count in elements; one byte per element is the kernel's business.
     *
     * 元素宽度取自输出张量，`copy` 按**那个** dtype 去查，而不是写死 `F32`。下面的段算术两种
     * dtype 都按元素算，内核也按元素收计数；每元素一字节是内核自己的事。 */
    const infr_dtype element_dtype = output->dtype;
    const infr_kernel_desc* copy = infr_kernel_find_best("copy", element_dtype, INFR_QUANT_NONE);
    if (copy == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    auto* dst = static_cast<unsigned char*>(output->data);
    const size_t element_bytes = infr_dtype_size(element_dtype);
    uint32_t axis_offset = 0U;
    for (uint32_t i = 0U; i < params->input_count; ++i) {
        const auto* src = static_cast<const unsigned char*>(inputs[i]->data);
        const uint32_t width = inputs[i]->shape.dims[params->axis];
        const size_t run = static_cast<size_t>(plan.inner) * width;
        if (run > std::numeric_limits<uint32_t>::max()) {
            /* A single run wider than a `uint32_t` count cannot be handed to the kernel, and
             * splitting it would mean inventing a second copy path. Refuse instead.
             *
             * 单段宽度超过 `uint32_t` 计数时无法交给内核，而拆段意味着再造一条拷贝路径。
             * 这里选择拒绝。 */
            return INFR_ERR_UNSUPPORTED;
        }
        for (uint32_t o = 0U; o < plan.outer; ++o) {
            /* Byte offsets: `run` and the destination window are element counts, so both are
             * multiplied by the element width. The first version of this change forgot the factor
             * and the fp32 case silently copied a quarter of each run.
             *
             * 字节偏移：`run` 与目标窗口都是元素计数，所以两者都乘元素宽度。本改动的第一版漏了这
             * 个因子，fp32 情形于是每段只拷了四分之一——而它不会报错。 */
            const void* in1[1] = {src + ((static_cast<size_t>(o) * run) * element_bytes)};
            void* out1[1] = {dst +
                             (((static_cast<size_t>(o) * plan.total_axis) + axis_offset) * plan.inner) * element_bytes};
            status = copy->fn(in1, out1, static_cast<uint32_t>(run), nullptr);
            if (status != INFR_OK) {
                return status;
            }
        }
        axis_offset += width;
    }
    return INFR_OK;
}
