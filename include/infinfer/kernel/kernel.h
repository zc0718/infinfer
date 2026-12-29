// Conan::ImportStart
#pragma once
#include <stddef.h>
#include <stdint.h>
// Conan::ImportEnd

// C linkage, because a C header has to survive being included from C++.
//
// The recipe's `_make_c_compatible()` wraps every installed `.h`, so a consumer
// of the *package* sees an `extern "C"` guard; a consumer of the *tree* (and
// every in-tree gate that builds) does not. The guard here makes both worlds
// agree; it nests inside the packager's own wrapper, which is legal.
//
// 一个 C 头文件必须能从 C++ 里被包含而不出问题：打包器会给装机头文件套
// `extern "C"`，但树内消费方看不到那层包裹。保护放在这里，两个世界就一致。
// 对 C 调用方没有任何变化：`__cplusplus` 未定义时这两行在预处理阶段就没了。
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * @ingroup group_kernel
 * @file kernel.h
 *
 * @brief [en] Kernel contract: a kernel is a pure function over (pointer,
 * length, dtype, quant); shape and stride belong to the graph layer, never to
 * this interface.
 * @brief [zh] 内核契约：内核是只认（指针、长度、dtype、quant）的纯函数；
 *            shape 与 stride 属于图层的职责，不得出现在本接口里。
 * @note [en] Claim `kat-tier-parity` (L2), pinned by `k3_tier_parity` (KAT chain `k3`).
 * @note [zh] 主张 `kat-tier-parity`（L2），由 `k3_tier_parity`（KAT 链 `k3`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] Status codes; numeric values are stable across releases.
 * @brief [zh] 状态码；数值在各版本间保持稳定。
 * @note [en] Every enum in this header carries `NOLINT(performance-enum-size)`, and the reason is a
 *            language limit rather than a preference. That check's advice is "use `std::uint8_t` as
 *            the base type", a C++-only spelling: `typedef enum : uint8_t` does not parse as C99,
 *            and this header is the C ABI -- the C99 header check holds it to C99 on purpose. The
 *            only way to narrow an enum from C is `-fshort-enums`, which changes every enum at once
 *            and is therefore an ABI decision, not a per-enum one. Suppressing it here rather than
 *            in `.github/misc/.clang-tidy` is deliberate: that file belongs to the template, and a
 *            zero-change scaffold contract is worth more than a tidy configuration that reads
 *            slightly better.
 * @note [zh] 本头文件里每个枚举都带 `NOLINT(performance-enum-size)`，理由在语言限制而不在偏好。那条
 *            检查的建议是「用 `std::uint8_t` 作基类型」，这是 **C++ 专有**写法：
 *            `typedef enum : uint8_t` 在 C99 里不解析，而本头就是 C ABI——C99 头文件检查是**故意**要求它按
 *            C99 过的。从 C 里把枚举变窄只剩 `-fshort-enums` 一条路，那是一次性改变所有枚举的 ABI
 *            决定，不是逐个枚举的决定。抑制写在这里而不是 `.github/misc/.clang-tidy` 是刻意的：那个
 *            文件属于模板，而「脚手架零变更」这份契约比一份读起来顺一点的 tidy 配置更值钱。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_status { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                           /**
   * @brief [en] Success.
   * @brief [zh] 成功。
   */
                           INFR_OK = 0,
                           /**
   * @brief [en] A pointer, length or parameter is invalid.
   * @brief [zh] 指针、长度或参数非法。
   */
                           INFR_ERR_INVALID_ARGUMENT = 1,
                           /**
   * @brief [en] The requested combination is not declared in the matrix.
   * @brief [zh] 请求的组合未在矩阵中声明。
   */
                           INFR_ERR_UNSUPPORTED = 2,
                           /**
   * @brief [en] The destination cannot hold the result.
   * @brief [zh] 目标缓冲区容不下结果。
   */
                           INFR_ERR_BUFFER_TOO_SMALL = 3,
                           /**
   * @brief [en] The contract exists but the implementation does not.
   * @brief [zh] 契约存在但实现缺失。
   */
                           INFR_ERR_NOT_IMPLEMENTED = 4
} infr_status;

/**
 * @brief [en] Element types a kernel may be instantiated for.
 * @brief [zh] 内核可被实例化的元素类型。
 * @note [en] The set is closed on purpose: the legal dtype x quant pairs live
 * in `src/kernel/matrix.yml`, and a pair declared there without a test case is
 * a defect rather than a detail. Numeric values are stable; new scalar dtypes
 * are appended only.
 * @note [zh] 该集合刻意封闭：合法的 dtype x quant 组合只声明在
 *            `src/kernel/matrix.yml`，声明了却没有用例就是缺陷。数值编号
 *            保持稳定，新标量 dtype 只追加。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_dtype { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                          /**
   * @brief [en] IEEE-754 binary32.
   * @brief [zh] IEEE-754 binary32。
   */
                          INFR_DTYPE_F32 = 1,
                          /**
   * @brief [en] Signed 8-bit integer.
   * @brief [zh] 有符号 8 位整数。
   */
                          INFR_DTYPE_I8 = 2,
                          /**
   * @brief [en] Unsigned 8-bit integer.
   * @brief [zh] 无符号 8 位整数。
   */
                          INFR_DTYPE_U8 = 3,
                          /**
   * @brief [en] Signed 16-bit integer.
   * @brief [zh] 有符号 16 位整数。
   */
                          INFR_DTYPE_I16 = 4,
                          /**
   * @brief [en] Signed 32-bit integer.
   * @brief [zh] 有符号 32 位整数。
   */
                          INFR_DTYPE_I32 = 5,
                          /**
   * @brief [en] IEEE-754 binary16 (half precision).
   * @brief [zh] IEEE-754 binary16（半精度）。
   */
                          INFR_DTYPE_F16 = 6,
                          /**
   * @brief [en] bfloat16 (8-bit exponent, 7-bit significand).
   * @brief [zh] bfloat16（8 位指数、7 位有效数）。
   */
                          INFR_DTYPE_BF16 = 7
} infr_dtype;

/**
 * @brief [en] Read-only facts about one built-in scalar dtype.
 * @brief [zh] 一个内置标量 dtype 的只读事实。
 * @note [en] The fields are generated from `src/spec/vocab.yml`; the table is
 *            static, so the returned record lives as long as the library. Packed
 *            weight formats are not scalar dtypes and have no record here.
 * @note [zh] 字段由 `src/spec/vocab.yml` 生成；表是静态的，所以返回的记录与库同寿。
 *            打包权重格式不是标量 dtype，在这里没有记录。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_dtype_info {
    /**
     * @brief [en] The dtype this record describes.
     * @brief [zh] 本记录描述的 dtype。
     */
    infr_dtype dtype;
    /**
     * @brief [en] Bytes per element (1, 2 or 4).
     * @brief [zh] 每元素字节数（1、2 或 4）。
     */
    uint32_t size;
    /**
     * @brief [en] Stored wire code, or 0 when this dtype is not stored in a blob.
     * @brief [zh] 存储线格式码；该 dtype 不进入 blob 存储时为 0。
     */
    uint32_t wire_code;
    /**
     * @brief [en] Nonzero for an IEEE-style float dtype, zero for an integer dtype.
     * @brief [zh] IEEE 风格浮点 dtype 非零，整数 dtype 为 0。
     */
    uint8_t is_float;
    /**
     * @brief [en] Nonzero for a signed dtype, zero for an unsigned dtype.
     * @brief [zh] 有符号 dtype 非零，无符号 dtype 为 0。
     */
    uint8_t is_signed;
    /**
     * @brief [en] Nonzero when a blob slot may store this dtype.
     * @brief [zh] blob 槽可以存储该 dtype 时非零。
     */
    uint8_t stored;
    /**
     * @brief [en] Stable short name used by diagnostics and the manifest.
     * @brief [zh] 诊断与 manifest 使用的稳定短名。
     */
    const char *name;
    /**
     * @brief [en] NumPy dtype spelling used by the Python binding; bf16 is the
     *        raw `uint16` view.
     * @brief [zh] Python 绑定使用的 NumPy dtype 拼写；bf16 是原始 `uint16` 视图。
     */
    const char *numpy;
    /**
     * @brief [en] ONNX TensorProto spelling for this dtype.
     * @brief [zh] 该 dtype 的 ONNX TensorProto 拼写。
     */
    const char *onnx;
    /**
     * @brief [en] TFLite TensorType spelling for this dtype.
     * @brief [zh] 该 dtype 的 TFLite TensorType 拼写。
     */
    const char *tflite;
    /**
     * @brief [en] First blob wire version that may store this dtype, or 0 when it is not
     *        stored in a blob.
     * @brief [zh] 可以存储该 dtype 的首个 blob 线格式版本；不进入 blob 存储时为 0。
     */
    uint32_t since_version;
    /**
     * @brief [en] Bit mask of supported `infr_quant_kind` values: bit `kind` is set when
     *        `infr_quant_kind_get_info(kind)` is a legal scheme for this dtype.
     * @brief [zh] 支持的 `infr_quant_kind` 位掩码：位 `kind` 置位表示该 dtype 合法支持
     *        `infr_quant_kind_get_info(kind)` 对应的方案。
     */
    uint32_t quant_mask;
    /**
     * @brief [en] Numeric ONNX TensorProto code matching `onnx`.
     * @brief [zh] 与 `onnx` 对应的 ONNX TensorProto 数值码。
     */
    uint32_t onnx_code;
    /**
     * @brief [en] Numeric TFLite TensorType code matching `tflite`.
     * @brief [zh] 与 `tflite` 对应的 TFLite TensorType 数值码。
     */
    uint32_t tflite_code;
} infr_dtype_info;

/**
 * @brief [en] Look up the facts for a built-in dtype; NULL when unknown.
 * @brief [zh] 查找一个内置 dtype 的事实；未知时返回 NULL。
 * @param dtype [en] Dtype value.
 * @param dtype [zh] dtype 值。
 * @return [en] Pointer to the static record, or NULL for an unknown value.
 * @return [zh] 指向静态记录的指针；未知值返回 NULL。
 * @since 0.1.0
 * @exporter
 */
const infr_dtype_info *infr_dtype_get_info(infr_dtype dtype);

/**
 * @brief [en] Quantization scheme a kernel is instantiated for.
 * @brief [zh] 内核被实例化时的量化方案。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_quant_kind { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                               /**
   * @brief [en] Unquantized (float) arithmetic.
   * @brief [zh] 非量化（浮点）运算。
   */
                               INFR_QUANT_NONE = 0,
                               /**
   * @brief [en] One scale/zero point for the whole tensor.
   * @brief [zh] 整张量共用一组 scale/zero point。
   */
                               INFR_QUANT_PER_TENSOR = 1,
                               /**
   * @brief [en] One scale/zero point per channel.
   * @brief [zh] 每个通道各一组 scale/zero point。
   */
                               INFR_QUANT_PER_CHANNEL = 2,
                               /**
                                * @brief [en] One scale per **group** of weights along the dot
                                *            axis; 4-bit weights are what needs it, because one
                                *            scale per output channel is too coarse for four bits.
                                * @brief [zh] 沿点积轴每**一组**权重一个 scale；4 位权重需要它，
                                *            因为四位上每输出通道一个 scale 太粗。
                                * @note [en] `channel_count` carries the group size, the same way
                                *           `dot` carries its row count there.
                                * @note [zh] 组大小由 `channel_count` 携带，与 `dot` 在同一个
                                *           字段里携带行数是同一种做法。
                                */
                               INFR_QUANT_PER_GROUP = 3
} infr_quant_kind;

/**
 * @brief [en] Read-only facts about one quantization scheme.
 * @brief [zh] 一种量化方案的只读事实。
 * @note [en] Fields are generated from `src/spec/vocab.yml`; the returned record lives as
 *            long as the library. Packed weight formats are declared through extension
 *            records, not by adding a new scalar dtype or quant kind.
 * @note [zh] 字段由 `src/spec/vocab.yml` 生成；返回记录与库同寿。打包权重格式通过扩展记录
 *            声明，而不是新增标量 dtype 或 quant kind。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_quant_kind_info {
    /**
     * @brief [en] The quant kind this record describes.
     * @brief [zh] 本记录描述的量化方案。
     */
    infr_quant_kind kind;
    /**
     * @brief [en] Nonzero when the scheme carries a scale.
     * @brief [zh] 该方案携带 scale 时非零。
     */
    uint8_t uses_scale;
    /**
     * @brief [en] Nonzero when the scheme carries a zero point.
     * @brief [zh] 该方案携带 zero point 时非零。
     */
    uint8_t uses_zero_point;
    /**
     * @brief [en] Nonzero when scale/zero point vary per channel.
     * @brief [zh] scale/zero point 逐通道变化时非零。
     */
    uint8_t per_channel;
    /**
     * @brief [en] Nonzero when scale varies per group along the dot axis.
     * @brief [zh] 沿点积轴逐组变化 scale 时非零。
     */
    uint8_t per_group;
    /**
     * @brief [en] Stable short name used by the manifest and diagnostics.
     * @brief [zh] manifest 与诊断使用的稳定短名。
     */
    const char *name;
} infr_quant_kind_info;

/**
 * @brief [en] Look up the facts for a quant kind; NULL when unknown.
 * @brief [zh] 查找一种量化方案的事实；未知时返回 NULL。
 * @param kind [en] Quant kind value.
 * @param kind [zh] 量化方案值。
 * @return [en] Pointer to the static record, or NULL for an unknown value.
 * @return [zh] 指向静态记录的指针；未知值返回 NULL。
 * @since 0.1.0
 * @exporter
 */
const infr_quant_kind_info *infr_quant_kind_get_info(infr_quant_kind kind);

/**
 * @brief [en] Flag on an `infr_op_descriptor`: the operator accepts a fused activation.
 * @brief [zh] `infr_op_descriptor` 上的标志：该算子接受融合激活。
 * @since 0.1.0
 */
#define INFR_OP_DESCRIPTOR_FLAG_ACCEPTS_ACTIVATION 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Flag on an `infr_attr_descriptor`: the attribute has no default and is required.
 * @brief [zh] `infr_attr_descriptor` 上的标志：该属性没有默认值，属于必需属性。
 * @since 0.1.0
 */
#define INFR_ATTR_FLAG_REQUIRED 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Read-only descriptor for one graph operator generated from `src/spec/vocab.yml`.
 * @brief [zh] 从 `src/spec/vocab.yml` 生成的单个图算子只读描述符。
 * @note [en] All string fields point at static generated strings and are comma-joined lists when the
 *            source carries a list (empty string for an empty/null entry). `version` is the
 *            `op_schema_version` of the manifest. This is metadata for validation and dispatch;
 *            execution hooks remain a separate contract.
 * @note [zh] 所有字符串字段都指向静态生成串；源码为列表时用逗号拼接（空/空项为空串）。`version`
 *            是 manifest 的 `op_schema_version`。本记录是校验与分发的元数据；执行钩子仍属另一份契约。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_op_descriptor {
    /** @brief [en] Size of this structure in bytes. @brief [zh] 本结构的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Descriptor schema version from `op_schema_version`. @brief [zh] 来自 `op_schema_version` 的描述符 schema 版本。 */
    uint32_t version;
    /** @brief [en] Stable wire operator code. @brief [zh] 稳定的线格式算子码。 */
    uint32_t code;
    /** @brief [en] Minimum input operand count. @brief [zh] 最少输入操作数个数。 */
    uint32_t arity_min;
    /** @brief [en] Maximum input operand count. @brief [zh] 最多输入操作数个数。 */
    uint32_t arity;
    /** @brief [en] Number of output slots. @brief [zh] 输出槽个数。 */
    uint32_t outputs;
    /** @brief [en] Flags (`INFR_OP_DESCRIPTOR_FLAG_*`). @brief [zh] 标志（`INFR_OP_DESCRIPTOR_FLAG_*`）。 */
    uint32_t flags;
    /** @brief [en] Stable operator name. @brief [zh] 稳定算子名。 */
    const char *name;
    /** @brief [en] Handler key consumed by lowering/dispatch. @brief [zh] lowering/分发消费的处理键。 */
    const char *handler;
    /** @brief [en] Lowering rule (`direct`, `alias:*`, `declaration`, `activated`, `declined`). @brief [zh] lowering 规则（`direct`、`alias:*`、`declaration`、`activated`、`declined`）。 */
    const char *lowering;
    /** @brief [en] Comma-joined operand role names. @brief [zh] 逗号拼接的操作数角色名。 */
    const char *roles;
    /** @brief [en] Comma-joined attribute names declared by this operator. @brief [zh] 本算子声明的属性名（逗号拼接）。 */
    const char *attrs;
    /** @brief [en] Layout key. @brief [zh] 布局键。 */
    const char *layout;
    /** @brief [en] Backend capability key. @brief [zh] 后端能力键。 */
    const char *backend;
    /** @brief [en] Linked `matrix.yml` row name, or empty when none. @brief [zh] 链接的 `matrix.yml` 行名；无则空串。 */
    const char *matrix;
    /** @brief [en] Comma-joined dtype/quant capability pairs from the linked matrix row. @brief [zh] 链接矩阵行的 dtype/quant 能力对（逗号拼接）。 */
    const char *dtype_quant;
    /** @brief [en] Comma-joined ONNX mapping names. @brief [zh] ONNX 映射名（逗号拼接）。 */
    const char *onnx;
    /** @brief [en] Comma-joined TFLite mapping names. @brief [zh] TFLite 映射名（逗号拼接）。 */
    const char *tflite;
    /** @brief [en] Gradient status word from the matrix row. @brief [zh] 矩阵行的梯度状态词。 */
    const char *grad;
    /** @brief [en] Comma-joined test/claim keys from the matrix row. @brief [zh] 矩阵行的测试/主张键（逗号拼接）。 */
    const char *tests;
} infr_op_descriptor;

/**
 * @brief [en] Type of one manifest-declared operator attribute.
 * @brief [zh] manifest 声明的单个算子属性类型。
 * @since 0.1.0
 */
// NOLINTNEXTLINE(performance-enum-size): C ABI enum; header must parse as C99 (no fixed base type)
typedef enum infr_attr_type {
    /** @brief [en] Unsigned 32-bit scalar. @brief [zh] 无符号 32 位标量。 */
    INFR_ATTR_U32 = 1,
    /** @brief [en] Signed 32-bit scalar. @brief [zh] 有符号 32 位标量。 */
    INFR_ATTR_I32 = 2,
    /** @brief [en] 32-bit float scalar. @brief [zh] 32 位浮点标量。 */
    INFR_ATTR_F32 = 3,
    /** @brief [en] Boolean scalar. @brief [zh] 布尔标量。 */
    INFR_ATTR_BOOL = 4,
    /** @brief [en] Two unsigned 32-bit values. @brief [zh] 两个无符号 32 位值。 */
    INFR_ATTR_U32X2 = 5,
    /** @brief [en] Four unsigned 32-bit values. @brief [zh] 四个无符号 32 位值。 */
    INFR_ATTR_U32X4 = 6,
    /** @brief [en] Eight unsigned 32-bit values. @brief [zh] 八个无符号 32 位值。 */
    INFR_ATTR_U32X8 = 7,
    /** @brief [en] Four signed 64-bit values. @brief [zh] 四个有符号 64 位值。 */
    INFR_ATTR_I64X4 = 8,
    /** @brief [en] Activation name from the `activations` table. @brief [zh] 来自 `activations` 表的激活名。 */
    INFR_ATTR_ACTIVATION = 9,
    /** @brief [en] Enumerated string value. @brief [zh] 枚举字符串值。 */
    INFR_ATTR_ENUM = 10
} infr_attr_type;

/**
 * @brief [en] Read-only schema descriptor for one operator attribute from `src/spec/vocab.yml`.
 * @brief [zh] 从 `src/spec/vocab.yml` 生成的单个算子属性 schema 描述符。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_attr_descriptor {
    /** @brief [en] Size of this structure in bytes. @brief [zh] 本结构的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Attribute schema version from `attr_schema_version`. @brief [zh] 来自 `attr_schema_version` 的属性 schema 版本。 */
    uint32_t version;
    /** @brief [en] Attribute name. @brief [zh] 属性名。 */
    const char *name;
    /** @brief [en] Attribute value type. @brief [zh] 属性值类型。 */
    infr_attr_type type;
    /** @brief [en] Flags (`INFR_ATTR_FLAG_REQUIRED`). @brief [zh] 标志（`INFR_ATTR_FLAG_REQUIRED`）。 */
    uint32_t flags;
    /** @brief [en] Canonical default text, or empty when the attribute is required. @brief [zh] 规范默认值文本；必需属性为空串。 */
    const char *default_value;
    /** @brief [en] Comma-joined allowed names for enum/activation types. @brief [zh] 枚举/激活类型允许的名字（逗号拼接）。 */
    const char *values;
} infr_attr_descriptor;

/**
 * @brief [en] Number of generated operator descriptors.
 * @brief [zh] 生成的算子描述符条数。
 * @return [en] The number of wire operators in the manifest.
 * @return [zh] manifest 中线格式算子的个数。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_op_count(void);

/**
 * @brief [en] Look up an operator descriptor by wire code; NULL when unknown.
 * @brief [zh] 按线格式码查找算子描述符；未知时返回 NULL。
 * @param code [en] Wire operator code.
 * @param code [zh] 线格式算子码。
 * @return [en] Pointer to the static descriptor, or NULL when the code is not declared.
 * @return [zh] 指向静态描述符的指针；码未声明时返回 NULL。
 * @note [en] The returned record and its strings live as long as the library; callers must not
 *            free or modify them.
 * @note [zh] 返回记录及其字符串与库同寿；调用方不得释放或修改。
 * @since 0.1.0
 * @exporter
 */
const infr_op_descriptor *infr_op_get_info(uint32_t code);

/**
 * @brief [en] Look up an operator descriptor by exact name; NULL when unknown.
 * @brief [zh] 按精确名字查找算子描述符；未知时返回 NULL。
 * @param name [en] NUL-terminated operator name.
 * @param name [zh] 以 NUL 结尾的算子名。
 * @return [en] Pointer to the static descriptor, or NULL for a null/unknown name.
 * @return [zh] 指向静态描述符的指针；空名或未知名字返回 NULL。
 * @since 0.1.0
 * @exporter
 */
const infr_op_descriptor *infr_op_get_info_by_name(const char *name);

/**
 * @brief [en] Number of generated attribute schema descriptors.
 * @brief [zh] 生成的属性 schema 描述符条数。
 * @return [en] The number of attributes in the manifest schema.
 * @return [zh] manifest schema 中的属性个数。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_attr_count(void);

/**
 * @brief [en] Look up an attribute descriptor by sorted index.
 * @brief [zh] 按排序下标查找属性描述符。
 * @param index [en] Zero-based index; out-of-range returns NULL.
 * @param index [zh] 从 0 开始的下标；越界返回 NULL。
 * @return [en] Pointer to the static descriptor, or NULL when out of range.
 * @return [zh] 指向静态描述符的指针；越界时返回 NULL。
 * @since 0.1.0
 * @exporter
 */
const infr_attr_descriptor *infr_attr_get_info_at(uint32_t index);

/**
 * @brief [en] Look up an attribute descriptor by exact name; NULL when unknown.
 * @brief [zh] 按精确名字查找属性描述符；未知时返回 NULL。
 * @param name [en] NUL-terminated attribute name.
 * @param name [zh] 以 NUL 结尾的属性名。
 * @return [en] Pointer to the static descriptor, or NULL for a null/unknown name.
 * @return [zh] 指向静态描述符的指针；空名或未知名字返回 NULL。
 * @since 0.1.0
 * @exporter
 */
const infr_attr_descriptor *infr_attr_get_info(const char *name);

/**
 * @brief [en] Fixed payload size of one extension descriptor record in bytes.
 * @brief [zh] 一条扩展描述符记录载荷的固定字节数。
 * @since 0.1.0
 */
#define INFR_EXTENSION_DESCRIPTOR_BYTES 24U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] What an out-of-tree extension descriptor declares.
 * @brief [zh] 一个树外扩展描述符声明的内容种类。
 * @note [en] Scalar dtype extensions and packed weight formats are deliberately
 *            separate kinds. A packed weight format must not masquerade as a
 *            scalar dtype, and neither adds a value to `infr_dtype` or
 *            `infr_quant_kind`.
 * @note [zh] 标量 dtype 扩展与打包权重格式刻意分成两种 kind。打包格式不得伪装成
 *            标量 dtype，两者都不向 `infr_dtype` 或 `infr_quant_kind` 增加值。
 * @since 0.1.0
 */
// NOLINTNEXTLINE(performance-enum-size): C ABI enum; header must parse as C99 (no fixed base type)
typedef enum infr_extension_kind {
    /** @brief [en] Out-of-tree scalar element type. @brief [zh] 树外标量元素类型。 */
    INFR_EXTENSION_DTYPE = 1,
    /** @brief [en] Packed weight format (e.g. 4-bit grouped weights). @brief [zh] 打包权重格式（如 4 位分组权重）。 */
    INFR_EXTENSION_WEIGHT_FORMAT = 2
} infr_extension_kind;

/**
 * @brief [en] Semantic bits carried by an extension descriptor.
 * @brief [zh] 扩展描述符携带的语义位。
 * @since 0.1.0
 */
// NOLINTNEXTLINE(performance-enum-size): C ABI enum; header must parse as C99 (no fixed base type)
typedef enum infr_extension_flags {
    /** @brief [en] Payload is packed rather than one element per lane. @brief [zh] 载荷经过打包，而非每通道一个元素。 */
    INFR_EXTENSION_FLAG_PACKED = 1U << 0,
    /** @brief [en] Element is floating point. @brief [zh] 元素为浮点。 */
    INFR_EXTENSION_FLAG_FLOAT = 1U << 1,
    /** @brief [en] Element is signed. @brief [zh] 元素为有符号。 */
    INFR_EXTENSION_FLAG_SIGNED = 1U << 2,
    /** @brief [en] Descriptor requires a scale. @brief [zh] 描述符需要 scale。 */
    INFR_EXTENSION_FLAG_SCALE = 1U << 3,
    /** @brief [en] Descriptor requires a zero point. @brief [zh] 描述符需要 zero point。 */
    INFR_EXTENSION_FLAG_ZERO_POINT = 1U << 4,
    /** @brief [en] Descriptor carries grouped-scale semantics. @brief [zh] 描述符携带逐组 scale 语义。 */
    INFR_EXTENSION_FLAG_GROUP = 1U << 5
} infr_extension_flags;

/**
 * @brief [en] Decoded declaration of an out-of-tree dtype or packed weight format.
 * @brief [zh] 一个树外 dtype 或打包权重格式的解码声明。
 * @note [en] Built-ins live in `infr_dtype_info`; this record is the only door
 *            for a non-builtin element type or packing. `name` and
 *            `capability` are copied and NUL-terminated so the record does not
 *            borrow the container image. `struct_size` is validated by
 *            `infr_extension_query`.
 * @note [zh] 内置类型在 `infr_dtype_info` 中；本记录是获得非内置元素类型或打包的
 *            唯一入口。`name` 与 `capability` 会被复制并以 NUL 结尾，因此记录不
 *            借用容器映像。`struct_size` 由 `infr_extension_query` 校验。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_extension_descriptor {
    /** @brief [en] Size of this record in bytes. @brief [zh] 本记录的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Minimum descriptor version from the extension record. @brief [zh] 扩展记录中的最低描述符版本。 */
    uint32_t version;
    /** @brief [en] Scalar dtype or packed weight format. @brief [zh] 标量 dtype 或打包权重格式。 */
    infr_extension_kind kind;
    /** @brief [en] Semantic flags (`infr_extension_flags`). @brief [zh] 语义标志（`infr_extension_flags`）。 */
    uint32_t flags;
    /** @brief [en] Logical bits per element, 1..64. @brief [zh] 每个元素的逻辑位数，1..64。 */
    uint32_t element_bits;
    /** @brief [en] Physical packing word bits, 0 for unpacked. @brief [zh] 物理打包字位数；未打包时为 0。 */
    uint32_t pack_bits;
    /** @brief [en] Group size for grouped scales, 0 when ungrouped. @brief [zh] 逐组 scale 的组大小；不分组时为 0。 */
    uint32_t group_size;
    /** @brief [en] NUL-terminated extension name copied from the record. @brief [zh] 从记录复制的、以 NUL 结尾的扩展名。 */
    char name[32];
    /** @brief [en] NUL-terminated dequantize/handler capability name. @brief [zh] 以 NUL 结尾的反量化/处理器能力名。 */
    char capability[24];
} infr_extension_descriptor;

/**
 * @brief [en] Result of matching an extension descriptor against target capabilities.
 * @brief [zh] 扩展描述符与目标能力集合匹配的结果。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_extension_decision {
    /** @brief [en] Size of this record in bytes. @brief [zh] 本记录的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Nonzero when an exact capability match was found. @brief [zh] 找到精确能力匹配时非零。 */
    uint32_t supported;
    /** @brief [en] Version the artifact needs. @brief [zh] 产物需要的版本。 */
    uint32_t required_version;
    /** @brief [en] Highest matching capability version found (0 when no candidate). @brief [zh] 找到的最高匹配能力版本（无候选为 0）。 */
    uint32_t supported_version;
    /** @brief [en] Static refusal reason, or NULL when supported. @brief [zh] 静态拒绝理由；受支持时为 NULL。 */
    const char *reason;
} infr_extension_decision;

/**
 * @brief [en] Match one extension descriptor against an explicit target capability set.
 * @brief [zh] 将一条扩展描述符与显式目标能力集合匹配。
 * @param needed [en] Descriptor declared by the artifact; `struct_size` must be
 *               `sizeof(infr_extension_descriptor)`.
 * @param needed [zh] 产物声明的描述符；`struct_size` 必须是
 *               `sizeof(infr_extension_descriptor)`。
 * @param capabilities [en] Target capability descriptors, or NULL when the target
 *                     has no extension support.
 * @param capabilities [zh] 目标能力描述符；目标不支持扩展时传 NULL。
 * @param capability_count [en] Number of entries in `capabilities`; ignored when
 *                         `capabilities` is NULL.
 * @param capability_count [zh] `capabilities` 中的条目数；`capabilities` 为 NULL
 *                        时忽略。
 * @param out [en] Receives the decision; `struct_size` is set on entry.
 * @param out [zh] 接收判定结果；入口处设置 `struct_size`。
 * @return [en] `INFR_OK` for an exact supported match; `INFR_ERR_UNSUPPORTED`
 *         when the descriptor is malformed, a packed format masquerades as a
 *         scalar dtype, or no capability matches (the gap is reported in `out`);
 *         `INFR_ERR_INVALID_ARGUMENT` for a null argument, a bad `struct_size`,
 *         or a bad `out->struct_size`.
 * @return [zh] 精确匹配受支持时返回 `INFR_OK`；描述符畸形、打包格式伪装成标量
 *         dtype 或无能力匹配时返回 `INFR_ERR_UNSUPPORTED`（缺口写在 `out`）；
 *         空参数、`struct_size` 不对或 `out->struct_size` 不对返回
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] A descriptor with no matching target capability reports
 *            `required_version` against `supported_version == 0`; the same
 *            needs-vs-caps shape the container requirement check uses.
 * @note [zh] 没有目标能力匹配时，`required_version` 对 `supported_version == 0`，
 *            与容器需求检查相同的 needs-vs-caps 形状。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_extension_query(const infr_extension_descriptor *needed,
                                 const infr_extension_descriptor *const *capabilities, uint32_t capability_count,
                                 infr_extension_decision *out);

/**
 * @brief [en] Resolved quantization parameters for one kernel invocation.
 * @brief [zh] 一次内核调用的已解析量化参数。
 * @note [en] `scale` and `zero_point` are what the kernel reads; the
 * per-channel arrays are the declarations the graph layer resolves from and are
 *            never indexed by the kernel itself. Splitting a per-channel tensor
 *            into slices is the graph layer's job, which is why no shape
 * appears in any kernel signature.
 * @note [zh] 内核只读 `scale` 与 `zero_point`；`channel_*` 数组是图层解析用的
 *            声明，内核永不索引。把逐通道张量切成片是图层的职责——这也正是
 *            内核签名里没有 shape 的原因。
 * @since 0.1.0
 */
/**
 * @brief [en] How the weight rows handed to a kernel are laid out in memory.
 * @brief [zh] 交给内核的权重行在内存里的布局。
 * @note [en] The historical reading is `ROW_MAJOR`: `channel_count` rows of `element_count`
 * elements, which is what every exporter writes and what every cell answered until
 * 2026-12-10. `K_MAJOR_TILE4` is the packed form: the same rows re-ordered so a pass
 * reads four rows' vectors with one `vld4q_f32` instead of four scalar-vector loads.
 *
 *        Measured on cortex-a55: the fp32 paired body spends 32 of its 104
 * instructions per pass on weight loads, and packing cuts that to 8 -- 0.406 to 0.3125
 * instructions per MAC. The layout is data, not a build option: the importer names it,
 * the decoder reads the field, and a body that does not understand a value answers only
 * `ROW_MAJOR` (the registry and the parity harness keep the two paths equal).
 *
 *        `K_MAJOR_TILE4` addresses one 4-row x 4-element tile at a time:
 * `packed[(row_block * (element_count / 4) + k_block) * 16 + (k * 4 + row_in_block)]`,
 * which is exactly the interleaving `vld4q_f32` de-interleaves.
 * @note [zh] 历史读法是 `ROW_MAJOR`：`channel_count` 行、每行 `element_count` 个元素，导出器都这么
 * 写，2026-12-10 之前的每个格子也只答这一种。`K_MAJOR_TILE4` 是打包形式：同样的行重新排序，
 * 让一轮用**一条** `vld4q_f32` 而不是四次向量装载把四行取回来。
 *
 *        在 cortex-a55 上实测：fp32 成对体的每轮 104 条里有 32 条是权重装载，打包把它
 * 降到 8 条——0.406 → 0.3125 条/MAC。布局是**数据**、不是构建选项：导入器写它、解码器读这个字段，
 * 不认识某个值的体会只答 `ROW_MAJOR`（注册表与 parity 骨架保证两条路相等）。
 *
 *        `K_MAJOR_TILE4` 按 4 行 x 4 元素的小块寻址：
 * `packed[(row_block * (element_count / 4) + k_block) * 16 + (k * 4 + row_in_block)]`，
 * 正是 `vld4q_f32` 反交错的那一种。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_weight_layout { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                                  INFR_WEIGHT_ROW_MAJOR = 0,    /**< `[row][element]`, the historical reading. */
                                  INFR_WEIGHT_K_MAJOR_TILE4 = 1 /**< 4-row x 4-element tiles, `vld4q_f32` order. */
} infr_weight_layout;

typedef struct infr_quant {
    /**
   * @brief [en] Declared scheme.
   * @brief [zh] 声明的量化方案。
   */
    infr_quant_kind kind;
    /**
   * @brief [en] Resolved scale.
   * @brief [zh] 已解析的 scale。
   */
    float scale;
    /**
   * @brief [en] Resolved zero point.
   * @brief [zh] 已解析的 zero point。
   */
    int32_t zero_point;
    /**
   * @brief [en] Resolved requantization multiplier for dot-product kernels:
   *            `(scale_a * scale_b) / scale_out`, or 0 for kernels that do not requantize.
   * @brief [zh] 点积内核的已解析再量化乘子：
   *            `(scale_a * scale_b) / scale_out`；不做再量化的内核为 0。
   * @note [en] Stored as the *resolved ratio* on purpose: a dot-product kernel
   * multiplies its accumulator once and never divides, and a non-positive value
   * is rejected rather than silently zeroing the output. Only dot-product
   * kernels read this field.
   * @note [zh]
   * 刻意存“已解析的比值”：点积内核只把累加器乘一次、永不除法，且非正值会被拒绝，
   *            而不是静默把输出清零。只有点积内核读这个字段。
   * @since 0.1.0
   */
    float requant_multiplier;
    /**
   * @brief [en] The exact form of `requant_multiplier`: a Q0.31 multiplier in
   * `[2^30, 2^31)`, or 0 when no exact form was resolved.
   * @brief [zh] `requant_multiplier` 的精确形式：`[2^30, 2^31)` 内的 Q0.31
   * 乘子；未解析出精确形式时为 0。
   * @note [en] The pair `(requant_multiplier_q31, requant_shift)` is what the
   * reference int8 kernels actually execute:
   * `RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(acc, q31), -shift)`.
   *            `requant_multiplier` is the same number written as a float, kept
   * because a body that cannot use the pair -- a future 16-bit path, or a
   * caller that only knows the portable form -- still has an answer, and
   * because a blob or a test written before the pair existed keeps its
   * meaning.
   * @note [zh] `(requant_multiplier_q31, requant_shift)` 这对数才是参考 int8
   * 内核真正执行的形式；`requant_multiplier` 是同一个数的 float 写法，留着它是
   *            因为用不上这对数的体（将来的 16 位路径、或只认识可移植形式的调用方）
   *            仍然要有答案，也让早于这对数存在的 blob 与测试保持原义。
   * @note [en] Two encodings of one number means exactly one writer:
   * `infr_quant_set_requant()` writes both, and the float is computed *from*
   * the pair, so they cannot drift. Hand-filling this struct (the parity tests
   * do) may leave the pair at 0, which means "portable form only" and is not an
   * error.
   * @note [zh] 一个数两种写法，所以写的人只有一个：`infr_quant_set_requant()`
   * 同时写两处，且 float 是**从这对数算出来**的，两者不可能漂移。手工填这个结构体
   *            （对拍测试就是这么做的）可以留 0，那表示“只有可移植形式”，不是错误。
   * @since 0.1.0
   */
    int32_t requant_multiplier_q31;
    /**
   * @brief [en] Right shift applied after the Q0.31 high multiply; negative
   * means "shift right by this many bits".
   * @brief [zh] Q0.31 高位乘之后的移位量，负值表示右移相应位数。
   * @since 0.1.0
   */
    int32_t requant_shift;
    /**
   * @brief [en] Pre-resolved per-channel multiplier pairs, or NULL to use the
   * scalar pair above for every element.
   * @brief [zh] 已解析的逐通道乘子对；NULL 表示所有元素都用上面那对。
   * @note [en] Two `int32_t` per channel, in channel order: `[2c]` is the Q0.31
   * multiplier and `[2c + 1]` its shift, exactly the pair
   * `(requant_multiplier_q31, requant_shift)` narrowed to one channel. It exists
   * because resolving a ratio costs a division and a Q0.31 conversion -- 528
   * instructions per pixel when a caller did it per pixel -- while a caller that
   * knows all three quantisation records can resolve every channel **once per
   * call** and hand the results over as data.
   * @note [zh] 每通道两个 `int32_t`，按通道顺序：`[2c]` 是 Q0.31 乘子，`[2c + 1]`
   * 是它的移位，正是把 `(requant_multiplier_q31, requant_shift)` 收到单通道上的
   * 那对数。它存在的原因是解析一个比值要做一次除法加一次 Q0.31 转换——调用方逐像素
   * 做时实测 528 条/像素——而知道全部三条量化记录的调用方可以**每次调用**把每个通道
   * 解析一次，再把结果当数据交过来。
   * @note [en] `channel_count` says how many pairs the array holds; a NULL field
   * with a per-channel `kind` is legal and means "the scalar pair applies", which
   * is what a hand-filled record in a test gets.
   * @note [zh] `channel_count` 说明数组里有多少对；`kind` 是逐通道而本字段为 NULL
   * 也是合法的，表示"用那对统量乘子"，测试里手工填的记录就是这个样子。
   * @since 0.1.0
   */
    const int32_t *requant_pairs;
    /**
   * @brief [en] Per-channel scales, or NULL.
   * @brief [zh] 逐通道 scale，可为 NULL。
   */
    const float *channel_scales;
    /**
   * @brief [en] Per-channel zeros, or NULL to reuse `zero_point`.
   * @brief [zh] 逐通道零点；NULL 表示复用 `zero_point`。
   */
    const int32_t *channel_zero_points;
    /**
   * @brief [en] Declared channel count; 1 for per-tensor.
   * @brief [zh] 声明的通道数；逐张量时为 1。
   */
    uint32_t channel_count;
    /**
   * @brief [en] Declared quantized axis; ignored for per-tensor.
   * @brief [zh] 声明的量化轴；逐张量时忽略。
   */
    uint32_t axis;
    /**
   * @brief [en] Activation windows one call covers; 0 and 1 both mean one window.
   * @brief [zh] 一次调用覆盖多少个激活窗口；`0` 与 `1` 都表示一个窗口。
   * @note [en] Added for the cells that can amortise a weight load over several windows
   * (`dot` and `fc`): `inputs[0]` holds `pixel_count` consecutive windows of
   * `element_count` elements each, `inputs[1]` the `channel_count` weight rows, and the
   * outputs are **window-major** -- window `p` writes its `channel_count` values starting at
   * `outputs[0] + p * channel_count`. With `0` or `1` that is exactly the historical layout
   * (`out[r]` is channel `r`), so no existing caller moves. A cell that does not read this
   * field answers one window and is therefore only correct for `0`/`1`; the census cells that
   * do read it say so in their own body.
   *
   *        This is a *count*, not a shape: it says how many independent problems of the same
   * length are being asked in one call, exactly the way `channel_count` says how many rows.
   * @note [zh] 为"一次装载权重能服务多个窗口"的格子（`dot` 与 `fc`）而加：`inputs[0]` 放
   * `pixel_count` 个连续的、各 `element_count` 长的窗口，`inputs[1]` 是 `channel_count` 行权重，
   * 输出**按窗口优先**——第 `p` 个窗口的 `channel_count` 个值从 `outputs[0] + p * channel_count`
   * 开始写。取 `0` 或 `1` 时就是历史布局（`out[r]` 即通道 `r`），所以现存调用者一律不动。不读这个
   * 字段的格子只答一个窗口，因此只对 `0`/`1` 正确；读它的格子会在自己的体里写明。
   *
   *        这是**计数**不是 shape：它说的是"一次问了多少个同样长度的独立问题"，与
   * `channel_count` 说"多少行"是同一个读法。
   * @since 0.1.0
   */
    uint32_t pixel_count;
    /**
   * @brief [en] Weight layout: `INFR_WEIGHT_ROW_MAJOR` (0) or `INFR_WEIGHT_K_MAJOR_TILE4` (1).
   * @brief [zh] 权重布局：`INFR_WEIGHT_ROW_MAJOR`（0）或 `INFR_WEIGHT_K_MAJOR_TILE4`（1）。
   * @note [en] Zero is the historical reading, so a caller that never sets this field keeps the
   * layout it always had. A cell that does not implement packing must answer it as `ROW_MAJOR`;
   * the runtime only asks for packing when the cell it found says it understands it (see
   * `infr_kernel_find_best` and the packed variants in `matrix.yml`).
   * @note [zh] 零就是历史读法，所以从不写这个字段的调用者保持它一直有的布局。没有实现打包的格子
   * 必须按 `ROW_MAJOR` 作答；运行时只在找到的格子声明它认识打包时才请求打包（见
   * `infr_kernel_find_best` 与 `matrix.yml` 里的打包变体）。
   * @since 0.1.0
   */
    uint32_t weight_layout;
} infr_quant;

/**
 * @brief [en] Implementation tier a kernel belongs to (matrix.yml `tiers`
 * keys).
 * @brief [zh] 内核所属的实现档位（对应 matrix.yml 的 `tiers` 键）。
 * @note [en] The `scalar` body is the only definition of correctness; every
 * other tier is proven equivalent by the parity harness, never by review.
 * @note [zh] 只有 `scalar` 是正确性的定义；其它档位一律由 parity
 *            骨架证明等价，不靠人工评审。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_tier { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                         /**
   * @brief [en] Reference implementation.
   * @brief [zh] 参考实现。
   */
                         INFR_TIER_SCALAR = 0,
                         /**
   * @brief [en] Same C, left to the auto-vectorizer.
   * @brief [zh] 同源 C，交给自动向量化。
   */
                         INFR_TIER_AUTOVEC = 1,
                         /**
   * @brief [en] x86 SSE2/AVX2 intrinsics.
   * @brief [zh] x86 SSE2/AVX2 intrinsics。
   */
                         INFR_TIER_X86 = 2,
                         /**
   * @brief [en] AArch32/AArch64 NEON.
   * @brief [zh] AArch32/AArch64 NEON。
   */
                         INFR_TIER_ARM_NEON = 3,
                         /**
   * @brief [en] Cortex-M DSP / MVE.
   * @brief [zh] Cortex-M DSP / MVE。
   */
                         INFR_TIER_ARM_M = 4,
                         /**
   * @brief [en] RISC-V Vector 1.0.
   * @brief [zh] RISC-V Vector 1.0。
   */
                         INFR_TIER_RVV = 5,
                         /**
   * @brief [en] Optional vendor backend (CMSIS-NN and peers).
   * @brief [zh] 可选的厂商后端（CMSIS-NN 等）。
   */
                         INFR_TIER_VENDOR = 6
} infr_tier;

/**
 * @brief [en] Fused-activation codes.
 * @brief [zh] 融合激活码。
 * @note [en] 0..5 mirror TFLite `ActivationFunctionType`; 6 is this project's
 *            extension for the standalone hard-swish op mapped into the fused
 *            domain. The numeric values are contract: the reference defect this
 *            header exists to prevent was a table whose rows had drifted away
 *            from the codes they claimed to name.
 * @note [zh] 0..5 与 TFLite `ActivationFunctionType` 对齐；6 是本工程把独立
 *            hard-swish 算子映射进融合域时的扩展。数值即契约：本头文件要防的
 *            正是"表格行与它声称的码值漂移"这一类缺陷。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_activation { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                               /**
   * @brief [en] Identity.
   * @brief [zh] 恒等。
   */
                               INFR_ACT_NONE = 0,
                               /**
   * @brief [en] max(x, 0).
   * @brief [zh] max(x, 0)。
   */
                               INFR_ACT_RELU = 1,
                               /**
   * @brief [en] Clip to [-1, 1].
   * @brief [zh] 截断到 [-1, 1]。
   */
                               INFR_ACT_RELU_N1_TO_1 = 2,
                               /**
   * @brief [en] Clip to [0, 6].
   * @brief [zh] 截断到 [0, 6]。
   */
                               INFR_ACT_RELU6 = 3,
                               /**
   * @brief [en] Hyperbolic tangent.
   * @brief [zh] 双曲正切。
   */
                               INFR_ACT_TANH = 4,
                               /**
   * @brief [en] Sign bit as float (TFLite sign-bit).
   * @brief [zh] 符号位转浮点（TFLite sign-bit）。
   */
                               INFR_ACT_SIGN_BIT = 5,
                               /**
   * @brief [en] x * relu6(x + 3) / 6.
   * @brief [zh] x * relu6(x + 3) / 6。
   */
                               INFR_ACT_HARD_SWISH = 6,
                               /**
   * @brief [en] relu6(x + 3) / 6.
   * @brief [zh] relu6(x + 3) / 6。
   * @note [en] The gate MobileNetV3's squeeze-and-excite block applies to its
   *            pooled descriptor; it is cheaper than a logistic sigmoid because
   * it needs one clip and one divide, and it is a distinct code rather than
   *            "hard-swish without the multiply" so a backend can fuse either.
   * @note [zh] MobileNetV3 的 squeeze-and-excite
   * 块作用在池化描述子上的门控；它比 逻辑 sigmoid 便宜（一次截断 +
   * 一次除法），而且单独给一个码值，而不是 "去掉乘法的
   * hard-swish"，这样后端可以对两者分别融合。
   */
                               INFR_ACT_HARD_SIGMOID = 7,
                               /**
     * @brief [en] `x * sigmoid(x)`, the gate every YOLOv11 block uses.
     * @brief [zh] `x * sigmoid(x)`，YOLOv11 的每个块都用它。
     * @note [en] A **spelling**, not a new kernel: the body is `sigmoid` followed by `mul`, two cells
     *            that are already registered, and a tier that speeds either of them up speeds this up.
     *            It gets a code because a graph node's activation is an attribute, and a detector that
     *            has to spell `mul` next to every convolution is a detector nobody exports by accident
     *            -- the measured cost is one table row, and the alternative is every importer writing
     *            the same two-node pattern and getting the operand order wrong somewhere.
     * @note [zh] 它是一个**写法**，不是新内核：体内是 `sigmoid` 接 `mul`，两个格都已注册，任何一格
     *           变快它就变快。它单独占一个码，是因为节点上的激活是一个属性——而一个必须在每个卷积旁
     *           边手写 `mul` 的检测器，是没人会无意中导出对的检测器。代价是一行表项，另一条路是每个
     *           导入器都把同一个两节点模式写一遍、并在某处把操作数顺序写反。
     */
                               INFR_ACT_SILU = 8,
                               /**
   * @brief [en] `1 / (1 + exp(-x))`.
   * @brief [zh] `1 / (1 + exp(-x))`。
   * @note [en] The **kernel** `sigmoid` has existed since the LSTM work; what was missing was an
   *            *activation code*, so a graph could say "this node's output is a sigmoid" instead of
   *            naming a second node. A detector is the first model here that needs exactly that: its
   *            class branch is `sigmoid(conv(x))`, and its SiLU is `x * sigmoid(x)` -- one fused
   *            activation applied to a copy, not two nodes.
   * @note [zh] **内核** `sigmoid` 从 LSTM 那批工作起就有；缺的是一个*激活码*，让一张图能说"这个节点
   *            的输出取 sigmoid"而不必再开一个节点。检测器是树里第一个正好需要它的模型：类分支是
   *            `sigmoid(conv(x))`，SiLU 是 `x * sigmoid(x)`——那是对一个拷贝施加的一个融合激活，不是
   *            两个节点。
   * @since 0.1.0
   */
                               INFR_ACT_SIGMOID = 9,
                               /**
   * @brief [en] Number of codes (not an activation).
   * @brief [zh] 码值个数（不是激活）。
   */
                               INFR_ACT_COUNT = 10
} infr_activation;

/* Install-only guard: this header is the ABI, so a C99 consumer must be able to
 * include it even though the library itself is built as C11.
 * the C99 header check holds that property; without the guard the include
 * would not even parse.
 *
 * 装机头专用守卫：本头就是 ABI，因此即使是 C99 消费者也必须能 include
 * 它，尽管库 本身按 C11 构建。该属性由 C99 头文件检查
 * 守住；没有守卫，他们连 include 都过不去。 */
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(INFR_ACT_COUNT == 10, "activation codes are contract; extend the enum and the switch together");
#endif

/**
 * @brief [en] Elementwise float32 activation over n elements (in and out may
 * alias).
 * @brief [zh] 对 n 个元素做逐元素 float32 激活（输入输出可同一缓冲区）。
 * @since 0.1.0
 * @exporter
 */
typedef void (*infr_act_f32_fn)(const float *in, float *out, uint32_t n);

/**
 * @brief [en] Look up the float32 implementation of a fused activation.
 * @brief [zh] 查询某个融合激活的 float32 实现。
 * @param act [en] Activation code.
 * @param act [zh] 激活码。
 * @return [en] A function pointer, or NULL when the tier has no implementation
 * yet.
 * @return [zh] 函数指针；该档位尚无实现时返回 NULL。
 * @note [en] A NULL return is a fact the caller must handle, not an error to
 *            paper over: dispatching a fused activation to the wrong row is the
 *            defect this lookup exists to make testable.
 * @note [zh] 返回 NULL 是调用方必须处理的事实，不是可以掩盖的错误：把融合激活
 *            派发到错误的行，正是本查询要让其可被测试发现的缺陷。
 * @since 0.1.0
 * @exporter
 */
infr_act_f32_fn infr_activation_f32(infr_activation act);

/**
 * @brief [en] Elementwise int8 activation over n elements, in the tensor's own quantisation.
 * @brief [zh] 在张量自身的量化下，对 n 个元素做逐元素 int8 激活。
 * @note [en] Why this takes a `quant` where the fp32 twin does not: a curve from float to float
 *            needs no scale, but int8 to int8 does. `outputs[0]` receives
 *            `clamp(round(f(dequant(in)) / scale) + zero_point)`, i.e. the **same** record in and
 *            out, which is what makes the body safe to run in place. A body that wanted a
 *            different output scale would need a second record, and that is an ABI change rather
 *            than something to smuggle through `channel_scales`.
 * @note [zh] 与 fp32 版不同、这里为什么要 `quant`：浮点到浮点的曲线不需要步长，int8 到 int8 需要。
 *            `outputs[0]` 得到 `clamp(round(f(dequant(in)) / scale) + zero_point)`，即进出**同一份**
 *            记录，这也让本体可以就地运行。想要不同输出步长的本体需要第二份记录，那是 ABI 改动，
 *            不该借 `channel_scales` 塞进去。
 * @note [en] A NULL `quant`, or a scale that is not positive, is `INFR_ERR_UNSUPPORTED` -- not a
 *            silent pass-through, because an activation that ignores its step computes a different
 *            function than the one the model asked for.
 * @note [zh] `quant` 为 NULL 或步长非正是 `INFR_ERR_UNSUPPORTED`——不是静默透传，因为忽略步长的
 *            激活算的是另一个函数。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_act_i8_fn)(const int8_t *in, int8_t *out, uint32_t n, const infr_quant *quant);

/**
 * @brief [en] Look up the int8 implementation of a fused activation, or NULL when there is none.
 * @brief [zh] 查询某个融合激活的 int8 实现；没有时返回 NULL。
 * @note [en] The loader and the blob emitter both need this question answered before they write a
 *            file: an int8 graph whose node carries an activation with no int8 body is a runnable
 *            artefact that computes a different network.
 * @note [zh] 加载器与 blob 发射器都必须**先**把这个问题问清楚：节点带了一个没有 int8 本体的激活，
 *            那个产物能跑，但算的是另一张网络。
 * @since 0.1.0
 * @exporter
 */
infr_act_i8_fn infr_activation_i8(infr_activation act);

/**
 * @brief [en] The int8 elementwise multiply, with one quantisation record per operand and one
 *            for the output.
 * @brief [zh] int8 逐元素乘法，两个操作数与输出各一份量化记录。
 * @note [en] Three records is why this is not a `matrix.yml` row: `infr_kernel_fn` carries one
 *            `infr_quant`, and a quantised product needs the two operands' steps as well as the
 *            output's. Its rounding is the library's existing requantisation tail, so it cannot
 *            agree with convolutions on every value except the ones where it matters.
 * @note [zh] 三份记录正是它不进 `matrix.yml` 的原因：`infr_kernel_fn` 只带一份 `infr_quant`，
 *            而量化乘积既需要两个操作数的步长、也需要输出的步长。它的舍入用的是库已有的再量化
 *            尾部，所以它与卷积不可能"除关键值以外处处一致"。
 * @note [en] The `infr_kernel_register_scalar()` table cannot hold this signature, so the symbol
 *            is exported here and callers reach it directly -- the same arrangement
 *            `infr_activation_i8()` uses.
 * @note [zh] `infr_kernel_register_scalar()` 的表装不下这个签名，所以符号在这里导出、调用方
 *            直接调用——与 `infr_activation_i8()` 是同一种安排。
 * @param a [en] First operand; must not be NULL. Aliasing `b` or `y` is supported.
 * @param a [zh] 第一个操作数；不得为 NULL。与 `b` 或 `y` 同区是支持的。
 * @param b [en] Second operand; must not be NULL.
 * @param b [zh] 第二个操作数；不得为 NULL。
 * @param y [en] Output; must not be NULL.
 * @param y [zh] 输出；不得为 NULL。
 * @param element_count [en] Elements in each buffer.
 * @param element_count [zh] 每个缓冲的元素数。
 * @param a_quant [en] First operand's record; per-tensor only.
 * @param a_quant [zh] 第一个操作数的记录；只支持逐张量。
 * @param b_quant [en] Second operand's record; per-tensor only.
 * @param b_quant [zh] 第二个操作数的记录；只支持逐张量。
 * @param y_quant [en] Output's record; per-tensor only.
 * @param y_quant [zh] 输出的记录；只支持逐张量。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null buffer; INFR_ERR_UNSUPPORTED for an
 *         absent or per-channel record, or a requantisation ratio the fixed-point pair cannot
 *         hold.
 * @return INFR_OK；缓冲为空时返回 INFR_ERR_INVALID_ARGUMENT；记录缺失或逐通道、或再量化比率
 *         定点对装不下时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_mul_i8_requant(const int8_t *a, const int8_t *b, int8_t *y, uint32_t element_count,
                                const infr_quant *a_quant, const infr_quant *b_quant, const infr_quant *y_quant);

/**
 * @brief [en] The requantising int8 scalar multiply: `y[i] = requant((a[i] - za) * (factor - zf))`.
 * @brief [zh] 需要再量化的 int8 标量乘法：`y[i] = requant((a[i] - za) * (factor - zf))`。
 * @note [en] Same three-record shape and rationale as `infr_mul_i8_requant()`; the scalar factor
 *            is one byte, read once before the loop.
 * @note [zh] 与 `infr_mul_i8_requant()` 同一种三记录形状与理由；标量因子是一个字节，循环前读
 *            一次。
 * @param a [en] Input vector; must not be NULL.
 * @param a [zh] 输入向量；不得为 NULL。
 * @param factor [en] Quantised scalar factor byte.
 * @param factor [zh] 量化标量因子字节。
 * @param y [en] Output; must not be NULL and may alias `a`.
 * @param y [zh] 输出；不得为 NULL，可与 `a` 同区。
 * @param element_count [en] Elements in `a` and `y`.
 * @param element_count [zh] `a` 与 `y` 的元素数。
 * @param a_quant [en] Input's per-tensor record; must not be NULL.
 * @param a_quant [zh] 输入的逐张量记录；不得为 NULL。
 * @param factor_quant [en] Factor's per-tensor record; must not be NULL.
 * @param factor_quant [zh] 因子的逐张量记录；不得为 NULL。
 * @param y_quant [en] Output's per-tensor record; its zero point is added back.
 * @param y_quant [zh] 输出的逐张量记录；其零点被加回。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null buffer; INFR_ERR_UNSUPPORTED for absent or
 *         per-channel records, or a requantisation ratio the fixed-point pair cannot hold.
 * @return INFR_OK；缓冲为空时 INFR_ERR_INVALID_ARGUMENT；记录缺失或逐通道、或再量化比率定点对
 *         装不下时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_scale_i8_requant(const int8_t *a, int8_t factor, int8_t *y, uint32_t element_count,
                                  const infr_quant *a_quant, const infr_quant *factor_quant, const infr_quant *y_quant);

/**
 * @brief [en] The requantising int8 add: `y = scale(a - za) + scale(b - zb) + zy`.
 * @brief [zh] 需要再量化的 int8 加法：`y = scale(a - za) + scale(b - zb) + zy`。
 * @note [en] Same three-record shape and same rationale as `infr_mul_i8_requant()`: the row's body
 *            requires the three tensors to share one record, and a model quantised by someone
 *            else's converter does not.
 * @note [zh] 与 `infr_mul_i8_requant()` 同一种三记录形状、同一个理由：那一行的本体要求三个张量
 *            共用一份记录，而别人的转换器量化出来的模型不共用。
 * @param a [en] First operand; must not be NULL.
 * @param a [zh] 第一个操作数；不得为 NULL。
 * @param b [en] Second operand; must not be NULL.
 * @param b [zh] 第二个操作数；不得为 NULL。
 * @param y [en] Output; must not be NULL.
 * @param y [zh] 输出；不得为 NULL。
 * @param element_count [en] Elements in each buffer.
 * @param element_count [zh] 每个缓冲的元素数。
 * @param a_quant [en] First operand's per-tensor record.
 * @param a_quant [zh] 第一个操作数的逐张量记录。
 * @param b_quant [en] Second operand's per-tensor record.
 * @param b_quant [zh] 第二个操作数的逐张量记录。
 * @param y_quant [en] Output's per-tensor record.
 * @param y_quant [zh] 输出的逐张量记录。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null buffer; INFR_ERR_UNSUPPORTED for an
 *         absent or per-channel record, or a ratio the fixed-point pair cannot hold.
 * @return INFR_OK；缓冲为空时返回 INFR_ERR_INVALID_ARGUMENT；记录缺失或逐通道、或比率定点对
 *         装不下时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_add_i8_requant(const int8_t *a, const int8_t *b, int8_t *y, uint32_t element_count,
                                const infr_quant *a_quant, const infr_quant *b_quant, const infr_quant *y_quant);

/**
 * @brief [en] The requantising int8 subtract: `y = scale(a - za) - scale(b - zb) + zy`.
 * @brief [zh] 需要再量化的 int8 减法：`y = scale(a - za) - scale(b - zb) + zy`。
 * @note [en] `infr_add_i8_requant()` with the second term negated, for the same measured reason.
 * @note [zh] 第二项取负的 `infr_add_i8_requant()`，理由相同且同样是量出来的。
 * @param a [en] First operand; must not be NULL.
 * @param a [zh] 第一个操作数；不得为 NULL。
 * @param b [en] Second operand; must not be NULL.
 * @param b [zh] 第二个操作数；不得为 NULL。
 * @param y [en] Output; must not be NULL.
 * @param y [zh] 输出；不得为 NULL。
 * @param element_count [en] Elements in each buffer.
 * @param element_count [zh] 每个缓冲的元素数。
 * @param a_quant [en] First operand's per-tensor record.
 * @param a_quant [zh] 第一个操作数的逐张量记录。
 * @param b_quant [en] Second operand's per-tensor record.
 * @param b_quant [zh] 第二个操作数的逐张量记录。
 * @param y_quant [en] Output's per-tensor record.
 * @param y_quant [zh] 输出的逐张量记录。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null buffer; INFR_ERR_UNSUPPORTED for an
 *         absent or per-channel record, or a ratio the fixed-point pair cannot hold.
 * @return INFR_OK；缓冲为空时返回 INFR_ERR_INVALID_ARGUMENT；记录缺失或逐通道、或比率定点对
 *         装不下时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_sub_i8_requant(const int8_t *a, const int8_t *b, int8_t *y, uint32_t element_count,
                                const infr_quant *a_quant, const infr_quant *b_quant, const infr_quant *y_quant);

/**
 * @brief [en] The int8 softmax computed the way the reference implementation computes it.
 * @brief [zh] 按参考实现的方式计算的 int8 softmax。
 * @note [en] The library already has an int8 softmax built on its own integer `exp`; on the
 *            detection head's own records it agrees with the conversion toolchain on 210 of 232
 *            bytes and is one step off on the other 22. One step is enough to matter here: the DFL
 *            softmax feeds every box coordinate, and the 294 of 1,024 box bytes that part company
 *            are downstream of it. This entry point reproduces the reference's fixed-point
 *            arithmetic instead -- Q19.12 accumulation, a reciprocal built by Newton-Raphson from
 *            the row sum -- so the answers are the reference's answers, not near them.
 * @note [zh] 库里的 int8 softmax 建在自己的整数 `exp` 上；在检测头自己的记录上，232 个字节里它
 *            与转换工具链一致 210 个、另外 22 个差一步。这里一步就够要命：DFL 的 softmax 喂给每个
 *            框坐标，而分道扬镳的那 294 / 1,024 个框字节就在它下游。本入口改为复现参考
 *            实现的定点算术——Q19.12 累加、由行和经 Newton-Raphson 求倒数——所以给出来的就是
 *            参考实现的答案，而不是"接近"它。
 * @note [en] The output convention is the reference's own precondition: `scale == 1/256` and
 *            `zero_point == -128`. Any other convention is `INFR_ERR_UNSUPPORTED`, and so is a row
 *            wide enough that the reference's own final shift falls outside `[0, 31]` -- a range the
 *            reference merely asserts, and one a library has to name instead of aborting on. The
 *            curve's sharpness (`beta`) is 1: this library's softmax has no `beta`, and the importer
 *            refuses a `SoftmaxOptions.beta` other than 1 by name rather than silently ignoring it.
 * @note [zh] 输出约定是参考实现自己的前提：`scale == 1/256`、`zero_point == -128`。别的约定一律
 *            `INFR_ERR_UNSUPPORTED`；同样被拒绝的还有"太宽的行"——宽到参考自己的收尾移位落在
 *            `[0, 31]` 之外，那是它只做断言的范围，而在库里必须具名拒绝而不是 abort。曲线陡度
 *            (`beta`) 取 1：本库的 softmax 没有 `beta`，导入器对不等于 1 的 `SoftmaxOptions.beta`
 *            按名拒绝，而不是默默忽略。
 * @param in [en] Input bytes, `rows * depth` of them; must not be NULL.
 * @param in [zh] 输入字节，共 `rows * depth` 个；不得为 NULL。
 * @param out [en] Output bytes, same count; may alias `in`.
 * @param out [zh] 输出字节，个数相同；可与 `in` 同区。
 * @param rows [en] Number of distributions to normalise.
 * @param rows [zh] 要归一化的分布的个数。
 * @param depth [en] Classes per distribution; the axis length.
 * @param depth [zh] 每个分布的类别数，即该轴的长度。
 * @param in_quant [en] Input's per-tensor record; must not be NULL.
 * @param in_quant [zh] 输入的逐张量记录；不得为 NULL。
 * @param out_quant [en] Output's per-tensor record; must not be NULL.
 * @param out_quant [zh] 输出的逐张量记录；不得为 NULL。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null buffer, a zero row or a zero depth;
 *         INFR_ERR_UNSUPPORTED for an absent or per-channel record, a non-positive scale, or an
 *         output convention this arithmetic cannot express.
 * @return INFR_OK；缓冲为空、行数为 0 或类别数为 0 时返回 INFR_ERR_INVALID_ARGUMENT；记录缺失或
 *         逐通道、步长非正、或输出约定这套算术表达不了时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_softmax_i8(const int8_t *in, int8_t *out, uint32_t rows, uint32_t depth, const infr_quant *in_quant,
                            const infr_quant *out_quant);

/**
 * @brief [en] Validate and convert a raw activation code to the enum.
 * @brief [zh] 校验原始激活码并转换为枚举值。
 * @param code [en] Raw code from a model blob.
 * @param code [zh] 模型 blob 中的原始码。
 * @param out [en] Receives the enum value on success; untouched on failure.
 * @param out [zh] 成功时接收枚举值；失败时不改动。
 * @return INFR_OK, INFR_ERR_INVALID_ARGUMENT for a NULL `out`, or
 *         INFR_ERR_UNSUPPORTED for a code outside `infr_activation`.
 * @since 0.1.0
 * @exporter
 */
infr_status infr_activation_from_code(uint32_t code, infr_activation *out);

/**
 * @brief [en] Split a requantisation ratio into the fixed-point pair the
 *            reference int8 kernels execute.
 * @brief [zh] 把再量化比率解成参考 int8 内核实际执行的定点对。
 * @param ratio [en] `(scale_a * scale_b) / scale_out`, computed in `double`
 * from the fp32 scales -- the same expression in the same precision that the
 *              reference kernels use. Zero, negative and NaN all resolve to
 *              `(0, 0)`.
 * @param ratio [zh] `(scale_a * scale_b) / scale_out`，由 fp32 scale 在
 * `double` 里算出——与参考内核同一个表达式、同一个精度。零、负与 NaN 都解成
 *              `(0, 0)`。
 * @param multiplier [en] Receives a Q0.31 multiplier in `[2^30, 2^31)`; must not
 * be NULL.
 * @param multiplier [zh] 接收 `[2^30, 2^31)` 内的 Q0.31 乘子；不得为 NULL。
 * @param shift [en] Receives the shift applied after the high multiply; must
 * not be NULL.
 * @param shift [zh] 接收高位乘之后的移位量；不得为 NULL。
 * @note [en] The algorithm is the reference `QuantizeMultiplier` transcribed,
 * **including its two clamps** (`shift < -31` zeroes the pair, `shift > 30`
 * pins it to `(2^31 - 1, 30)`). "Same arithmetic as the reference kernels" is
 * the whole point: a multiplier one LSB off shifts an int8 output by one LSB,
 * and a model whose outputs drift one LSB per layer cannot be compared with the
 * reference at all.
 * @note [zh] 算法是参考实现 `QuantizeMultiplier` 的转写，**连同它的两处夹取**
 * （`shift < -31` 归零、`shift > 30` 钉成 `(2^31 - 1, 30)`）。“与参考内核同一套算
 * 术”正是此处的全部意义：乘子差一个 LSB，int8 输出就差一个 LSB，而层层漂一个
 * LSB 的模型根本无法与参考比较。
 * @note [en] Declared beside `infr_quant` rather than in a graph header because a
 * kernel-tier caller has to be able to fill a `infr_quant` without pulling in
 *            the runtime; resolving the pair is parameter arithmetic, not data
 *            arithmetic, which is why no kernel body calls it.
 * @note [zh] 声明放在 `infr_quant` 旁边而不是某个图层头里：内核层的调用方必须能在
 * 不引入运行期的情况下填满一个 `infr_quant`。解这对数是**参数**算术、不是数据算术
 *            ——这也正是没有任何内核体调用它的原因。
 * @since 0.1.0
 * @exporter
 */
void infr_quantize_multiplier(double ratio, int32_t *multiplier, int32_t *shift);

/**
 * @brief [en] Write a requantisation ratio into `quant`, filling both the exact
 * pair and the portable float.
 * @brief [zh] 把再量化比率写进 `quant`，精确定点对与可移植 float 一次填好。
 * @param quant [en] Parameters to fill; NULL is a no-op.
 * @param quant [zh] 待填写的参数；NULL 为空操作。
 * @param ratio [en] `(scale_a * scale_b) / scale_out` in `double`.
 * @param ratio [zh] `double` 域内的 `(scale_a * scale_b) / scale_out`。
 * @note [en] The only writer of the two encodings, so they cannot disagree: the
 * float is the pair projected back to `q31 * 2^shift / 2^31`, which is
 *            within the pair's own rounding error -- below float resolution.
 *            A ratio that resolves to `(0, 0)` (below `2^-31`, or
 *            non-positive) also writes a zero float, which every int8 body
 *            already rejects as "does not requantise".
 * @note [zh] 两种写法的唯一写入点，因此它们不可能不一致：float 是把定点对投影回
 * `q31 * 2^shift / 2^31` 的结果，误差是定点对自身的舍入误差——低于 float 的分辨
 *            率。解成 `(0, 0)` 的比率（小于 `2^-31`，或非正）同时写 0 的 float，
 *            而每个 int8 体本来就把这种情况当作“不做再量化”拒绝掉。
 * @since 0.1.0
 * @exporter
 */
void infr_quant_set_requant(infr_quant *quant, double ratio);

/**
 * @brief [en] Quantize n floats to int8 using resolved parameters.
 * @brief [zh] 用已解析参数把 n 个 float 量化为 int8。
 * @param in [en] Source floats.
 * @param in [zh] 源 float 数据。
 * @param out [en] Destination int8 buffer.
 * @param out [zh] 目标 int8 缓冲区。
 * @param n [en] Element count.
 * @param n [zh] 元素个数。
 * @param quant [en] Resolved parameters; `kind` must not be INFR_QUANT_NONE.
 * @param quant [zh] 已解析的参数；`kind` 不得为 INFR_QUANT_NONE。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer, `kind` equal to
 *         `INFR_QUANT_NONE`, or a scale that is not positive.
 * @return [zh] INFR_OK；空指针、`kind` 为 `INFR_QUANT_NONE` 或 scale 非正时返回
 *         INFR_ERR_INVALID_ARGUMENT。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_quantize_i8(const float *in, int8_t *out, uint32_t n, const infr_quant *quant);

/**
 * @brief [en] Dequantize n int8 values back to float using resolved parameters.
 * @brief [zh] 用已解析参数把 n 个 int8 反量化为 float。
 * @param in [en] Source int8 values.
 * @param in [zh] 源 int8 数据。
 * @param out [en] Destination floats.
 * @param out [zh] 目标 float 数据。
 * @param n [en] Element count.
 * @param n [zh] 元素个数。
 * @param quant [en] Resolved parameters; `kind` must not be INFR_QUANT_NONE.
 * @param quant [zh] 已解析的参数；`kind` 不得为 INFR_QUANT_NONE。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer, `kind` equal to
 *         `INFR_QUANT_NONE`, or a scale that is not positive.
 * @return [zh] INFR_OK；空指针、`kind` 为 `INFR_QUANT_NONE` 或 scale 非正时返回
 *         INFR_ERR_INVALID_ARGUMENT。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_dequantize_i8(const int8_t *in, float *out, uint32_t n, const infr_quant *quant);

/**
 * @brief [en] Explicit group-size parameter for the four-bit kernel cells.
 * @brief [zh] 四位内核格的显式组大小参数。
 * @note [en] The legacy `infr_quant::channel_count` carries the same number; a
 *            kernel-v2 call hands it through this record instead, so the count
 *            stops being overloaded with the per-channel scale count.
 * @note [zh] 旧 `infr_quant::channel_count` 携带同一个数；kernel-v2 调用改从本
 *            记录传入，使这个计数不再与逐通道 scale 数混用。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_group_size_params {
    /** @brief [en] Values covered by one scale entry. @brief [zh] 一个 scale 项覆盖的值的个数。 */
    uint32_t group_size;
} infr_group_size_params;

/**
 * @brief [en] Decode packed 4-bit weights into floats, one scale per group.
 * @brief [zh] 把打包的 4 位权重解码成 float，每组一个 scale。
 * @param in [en] Packed nibbles; element `i` is the low nibble of byte `i / 2` when `i` is
 *               even and the high nibble when it is odd, minus the 8 that makes the range
 *               symmetric.
 * @param in [zh] 打包的半字节；元素 `i` 在 `i` 为偶数时是字节 `i / 2` 的低半字节、为奇数时是
 *               高半字节，再减掉使之对称的 8。
 * @param out [en] `n` floats.
 * @param out [zh] `n` 个 float。
 * @param n [en] Number of **decoded** values, i.e. twice the byte count of `in`.
 * @param n [zh] **解码后**的元素个数，即 `in` 字节数的两倍。
 * @param quant [en] `kind` must be `INFR_QUANT_PER_GROUP`; `channel_count` is the group size
 *               and `channel_scales` holds `ceil(n / group_size)` entries.
 * @param quant [zh] `kind` 必须是 `INFR_QUANT_PER_GROUP`；`channel_count` 是组大小，
 *               `channel_scales` 有 `ceil(n / group_size)` 项。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL pointer, a `kind` other than
 *         `INFR_QUANT_PER_GROUP`, a zero group size, or a missing scale table.
 * @return [zh] INFR_OK；空指针、`kind` 不是 `INFR_QUANT_PER_GROUP`、组大小为 0 或缺少
 *         scale 表时返回 INFR_ERR_INVALID_ARGUMENT。
 * @note [en] The legacy call reads the group size from `quant->channel_count`; the
 *            kernel-v2 path carries it in `infr_group_size_params` instead.
 * @note [zh] 旧调用从 `quant->channel_count` 读取组大小；kernel-v2 路径改由
 *            `infr_group_size_params` 携带。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_dequantize_i4(const uint8_t *in, float *out, uint32_t n, const infr_quant *quant);

/**
 * @brief [en] **Fused** four-bit dot: `y = sum_k x[k] * ((code[k] - 8) * scale[k / group])`, with the
 *        nibbles unpacked inside the loop.
 * @brief [zh] **融合**的四比特点积：`y = sum_k x[k] * ((code[k] - 8) * scale[k / group])`，半字节在
 *        循环内部解包。
 * @param x [en] `k` fp32 activation values.
 * @param x [zh] `k` 个 fp32 激活值。
 * @param packed [en] `k / 2` bytes, two unsigned nibbles each, low half first.
 * @param packed [zh] `k / 2` 个字节，每字节两个无符号半字节，低半字节在前。
 * @param scales [en] `k / group` group scales.
 * @param scales [zh] `k / group` 个组 scale。
 * @param k [en] Number of terms; must be even and a multiple of `group`.
 * @param k [zh] 项数；必须是偶数且能被 `group` 整除。
 * @param group [en] Values per group scale.
 * @param group [zh] 每个组 scale 覆盖的值的个数。
 * @param y [en] Receives the dot product.
 * @param y [zh] 接收点积结果。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument, a zero `k` or `group`, or
 *         a `k` that `group` does not divide.
 * @return [zh] `INFR_OK`；空参数、`k` 或 `group` 为零、或 `k` 不能被 `group` 整除时返回
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Why this exists beside `infr_dequantize_i4`: decoding into a float matrix first costs
 *        `14/B + 1.52` instructions per MAC, whose floor is the fp32 dot itself and therefore never
 *        beats the int8 row. Unpacking inside the dot is the shape measured at +24.5% over int8, and
 *        this is that shape. The price of choosing it is that the weights must be re-unpacked for
 *        every activation row -- which is why the materialised form is kept rather than removed.
 * @note [zh] 为什么它与 `infr_dequantize_i4` 并列：先解成 float 矩阵的代价是 `14/B + 1.52` 条/MAC，
 *        下确界就是 fp32 点积本身，于是永远赢不了 int8 行。把解包放进点积里，才是量到"比 int8 多
 *        24.5%"的那个形状，也就是这个例程。选它的代价是每行激活都要重新解一遍权重——这也是物化那条
 *        路被保留而不是删掉的原因。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_fc_i4group_f32(const float *x, const uint8_t *packed, const float *scales, uint32_t k, uint32_t group,
                                float *y);

/**
 * @brief [en] A kernel body: arrays of input/output pointers plus an element
 * count.
 * @brief [zh] 内核主体：输入/输出指针数组加元素个数。
 * @note [en] No shape, no stride, no batch: layout is the graph layer's
 *            responsibility. A kernel that needs a channel index gets it
 *            by being called once per channel slice.
 * @note [zh] 没有 shape、没有 stride、没有 batch：布局是图层的职责。
 *            需要通道下标的内核由图层按通道切片多次调用。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_kernel_fn)(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

/**
 * @brief [en] One row of the kernel registry: name x dtype x quant x tier ->
 * body.
 * @brief [zh] 内核注册表的一行：名字 x dtype x quant x tier -> 实现。
 * @note [en] `name` must match a kernel key in `src/kernel/matrix.yml`; the two
 *            lists are cross-checked, so an orphan on either side is a defect.
 * @note [zh] `name` 必须与 `src/kernel/matrix.yml` 的 kernel 键一致；两份清单
 *            双向核对，任一侧出现孤儿行都是缺陷。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_kernel_desc {
    /**
   * @brief [en] Matrix kernel key, e.g. "conv2d".
   * @brief [zh] 矩阵中的 kernel 键，如 "conv2d"。
   */
    const char *name;
    /**
   * @brief [en] Element type.
   * @brief [zh] 元素类型。
   */
    infr_dtype dtype;
    /**
   * @brief [en] Quantization scheme.
   * @brief [zh] 量化方案。
   */
    infr_quant_kind quant;
    /**
   * @brief [en] Implementation tier.
   * @brief [zh] 实现档位。
   */
    infr_tier tier;
    /**
   * @brief [en] Kernel body; must not be NULL.
   * @brief [zh] 内核主体，不得为 NULL。
   */
    infr_kernel_fn fn;
} infr_kernel_desc;

/**
 * @brief [en] Optional explicit parameter channel for a kernel-v2 body.
 * @brief [zh] kernel-v2 主体的可选显式参数通道。
 * @note [en] `bytes` points at an operation-specific, versioned parameter record
 *            (`abi_version`) and never carries shape or stride; geometry stays
 *            with the graph layer and is not restated in kernel parameters. The
 *            caller owns the bytes for the duration of the call.
 * @note [zh] `bytes` 指向算子特定、带 `abi_version` 的参数记录，绝不含 shape 或
 *            stride；几何仍由图层的 `shape` 拥有，不在内核参数里重复声明。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_kernel_params {
    /** @brief [en] Parameter record bytes. @brief [zh] 参数记录字节。 */
    const void *bytes;
    /** @brief [en] Size of the parameter record in bytes. @brief [zh] 参数记录字节数。 */
    uint32_t size;
    /** @brief [en] Parameter ABI version; see `INFR_KERNEL_PARAMS_ABI_VERSION`. @brief [zh] 参数 ABI 版本；见 `INFR_KERNEL_PARAMS_ABI_VERSION`。 */
    uint32_t abi_version;
} infr_kernel_params;

#define INFR_KERNEL_PARAMS_ABI_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Kernel-v2 body: the legacy arguments plus an explicit parameter channel.
 * @brief [zh] kernel-v2 主体：旧实参加显式参数通道。
 * @note [en] The legacy `infr_kernel_fn` remains callable; the adapter chooses this
 *            hook when a caller supplies `infr_kernel_params`.
 * @note [zh] 旧 `infr_kernel_fn` 仍可调用；调用方给出 `infr_kernel_params` 时
 *            适配层选择这个钩子。
 * @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_kernel_v2_fn)(const infr_kernel_params *params, const void *const *inputs,
                                         void *const *outputs, uint32_t element_count, const infr_quant *quant);

/**
 * @brief [en] Versioned registration record for a kernel with an explicit parameter hook.
 * @brief [zh] 带显式参数钩子的内核版本化登记记录。
 * @note [en] `fn` must remain non-NULL so legacy callers can still invoke the row;
 *            `fn_v2` is the explicit-parameter companion. `struct_size` and
 *            `version` make the record additive across ABI versions.
 * @note [zh] `fn` 必须保持非空，旧调用方仍可调用该行；`fn_v2` 是显式参数同伴。
 *            `struct_size` 与 `version` 让记录在 ABI 版本间可追加。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_kernel_desc_v2 {
    /** @brief [en] Size of this record in bytes. @brief [zh] 本记录的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Registration record version. @brief [zh] 登记记录版本。 */
    uint32_t version;
    /** @brief [en] Matrix kernel key. @brief [zh] 矩阵 kernel 键。 */
    const char *name;
    /** @brief [en] Element type. @brief [zh] 元素类型。 */
    infr_dtype dtype;
    /** @brief [en] Quantization scheme. @brief [zh] 量化方案。 */
    infr_quant_kind quant;
    /** @brief [en] Implementation tier. @brief [zh] 实现档位。 */
    infr_tier tier;
    /** @brief [en] Legacy body, non-NULL. @brief [zh] 旧主体，非空。 */
    infr_kernel_fn fn;
    /** @brief [en] Explicit-parameter body, non-NULL. @brief [zh] 显式参数主体，非空。 */
    infr_kernel_v2_fn fn_v2;
} infr_kernel_desc_v2;

#define INFR_KERNEL_DESC_V2_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Declared tolerance class for one kernel cell.
 * @brief [zh] 单个内核格的声明容差类。
 * @note [en] The NOLINT below is an ABI decision, not a style waiver: this is a C99/C11 header and C
 *            has no fixed-underlying-type enum syntax, so narrowing the base type to `uint8_t`
 *            would change the public ABI while this enum stays callable from C99 and C11.
 * @note [zh] 下面的 NOLINT 是 ABI 决定而非风格豁免：本头文件必须能被 C99/C11 包含，而 C 没有
 *            固定底层类型的枚举语法，把底层类型收窄到 `uint8_t` 会改变公开 ABI。
 * @since 0.1.0
 */
/* NOLINTNEXTLINE(performance-enum-size) */
typedef enum infr_kernel_tolerance {
    /** @brief [en] No tolerance declared. @brief [zh] 未声明容差。 */
    INFR_KERNEL_TOLERANCE_UNSPECIFIED = 0,
    /** @brief [en] Results are expected bit-exact. @brief [zh] 结果应逐位一致。 */
    INFR_KERNEL_TOLERANCE_BIT_EXACT = 1,
    /** @brief [en] Results are compared within an ULP window. @brief [zh] 结果在 ULP 窗口内比较。 */
    INFR_KERNEL_TOLERANCE_ULP_WINDOW = 2,
    /** @brief [en] Results are compared within a relative window. @brief [zh] 结果在相对窗口内比较。 */
    INFR_KERNEL_TOLERANCE_REL_WINDOW = 3
} infr_kernel_tolerance;

#define INFR_KERNEL_CAP_DECLARED 1U          /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KERNEL_CAP_IMPLEMENTED 2U       /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KERNEL_CAP_SUPPORTS_GRAD 4U     /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KERNEL_CAP_SUPPORTS_FUSION 8U   /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KERNEL_CAP_PREPACK_REQUIRED 16U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Read-only capability answer for one matrix kernel cell.
 * @brief [zh] 单个矩阵内核格的只读能力答复。
 * @note [en] `flags` combines `INFR_KERNEL_CAP_*`; `implemented` is answered by
 *            the live registry, while its declared dtype/quant pairs and parameter
 *            metadata come from the generated matrix table.
 * @note [zh] `flags` 组合 `INFR_KERNEL_CAP_*`；是否实现由实时注册表回答，声明的
 *            dtype/quant 对与参数元数据来自生成的矩阵表。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_kernel_capability_info {
    /** @brief [en] Size of this record in bytes. @brief [zh] 本记录的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Capability record version. @brief [zh] 能力记录版本。 */
    uint32_t version;
    /** @brief [en] `INFR_KERNEL_CAP_*` flags. @brief [zh] `INFR_KERNEL_CAP_*` 标志。 */
    uint32_t flags;
    /** @brief [en] Explicit parameter record size; zero when none. @brief [zh] 显式参数记录大小；无则为零。 */
    uint32_t param_bytes;
    /** @brief [en] Explicit parameter ABI version; zero when none. @brief [zh] 显式参数 ABI 版本；无则为零。 */
    uint32_t param_abi_version;
    /** @brief [en] Required scratch alignment in bytes. @brief [zh] 所需临时缓冲对齐字节数。 */
    uint32_t scratch_alignment;
    /** @brief [en] `infr_kernel_tolerance` class. @brief [zh] `infr_kernel_tolerance` 容差类。 */
    uint32_t tolerance;
} infr_kernel_capability_info;

#define INFR_KERNEL_CAPABILITY_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Register one kernel row.
 * @brief [zh] 注册一行内核。
 * @param kernel [en] Descriptor; the registry copies it, the caller keeps
 * ownership of `name`.
 * @param kernel [zh] 描述符；注册表复制它，`name` 的所有权仍属调用方。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL/empty descriptor, a
 * NULL body, or a conflicting duplicate (same name x dtype x quant x tier,
 * different body); INFR_ERR_BUFFER_TOO_SMALL when the fixed-capacity table is
 * full. Re-registering the identical row is a no-op that returns INFR_OK.
 * @note [en] Call at init time, single-threaded: the table is fixed-capacity
 * static storage (no dynamic allocation, MCU-friendly) and is not synchronised.
 * @note [zh] 在初始化阶段单线程调用：表是定容量静态存储（不动态分配，适配
 * MCU）， 不做并发同步。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register(const infr_kernel_desc *kernel);

/**
 * @brief [en] Register one kernel row with an explicit-parameter v2 body.
 * @brief [zh] 登记一行带显式参数 v2 主体的内核。
 * @param kernel [en] Versioned descriptor; `struct_size` and `version` must be current.
 * @param kernel [zh] 版本化描述符；`struct_size` 与 `version` 必须为当前值。
 * @return [en] INFR_OK; INFR_ERR_INVALID_ARGUMENT for a malformed or conflicting
 *         record; INFR_ERR_BUFFER_TOO_SMALL when the fixed registry table is full.
 * @return [zh] INFR_OK；记录畸形或冲突返回 INFR_ERR_INVALID_ARGUMENT；固定注册表满
 *         返回 INFR_ERR_BUFFER_TOO_SMALL。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_v2(const infr_kernel_desc_v2 *kernel);

/**
 * @brief [en] Execute one registered kernel row, using its v2 hook when explicit
 * parameters are supplied.
 * @brief [zh] 执行一行已登记内核；提供显式参数时使用其 v2 钩子。
 * @param kernel [en] Row returned by a registry lookup.
 * @param kernel [zh] 由注册表查到的行。
 * @param params [en] Explicit parameters, or NULL for the legacy body.
 * @param params [zh] 显式参数；NULL 表示走旧主体。
 * @param inputs [en] Input pointer array passed through to the body.
 * @param inputs [zh] 传给主体的输入指针数组。
 * @param outputs [en] Output pointer array passed through to the body.
 * @param outputs [zh] 传给主体的输出指针数组。
 * @param element_count [en] Element count passed through to the body.
 * @param element_count [zh] 传给主体的元素个数。
 * @param quant [en] Quantisation record passed through to the body.
 * @param quant [zh] 传给主体的量化记录。
 * @return [en] The body's status; INFR_ERR_INVALID_ARGUMENT for NULL arguments; 
 *         INFR_ERR_UNSUPPORTED when `params` is supplied but the row has no v2 hook.
 * @return [zh] 主体状态；空参数返回 INFR_ERR_INVALID_ARGUMENT；提供 `params` 但该行
 *         没有 v2 钩子时返回 INFR_ERR_UNSUPPORTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_execute(const infr_kernel_desc *kernel, const infr_kernel_params *params,
                                const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Query the matrix-derived capability record for one kernel cell.
 * @brief [zh] 查询单个内核格由矩阵派生的能力记录。
 * @param name [en] Matrix kernel name.
 * @param name [zh] 矩阵 kernel 名。
 * @param dtype [en] Element type.
 * @param dtype [zh] 元素类型。
 * @param quant [en] Quantisation scheme.
 * @param quant [zh] 量化方案。
 * @param tier [en] Requested implementation tier.
 * @param tier [zh] 请求的实现档位。
 * @param out [en] Destination; `struct_size` may be zero or at least `sizeof(*out)`.
 * @param out [zh] 输出；`struct_size` 可为 0 或至少为 `sizeof(*out)`。
 * @return [en] INFR_OK for a declared cell (with or without a registered body in
 *         this build); INFR_ERR_UNSUPPORTED for an undeclared cell; 
 *         INFR_ERR_INVALID_ARGUMENT for malformed arguments.
 * @return [zh] 已声明格返回 INFR_OK（无论本次构建是否登记主体）；未声明格返回
 *         INFR_ERR_UNSUPPORTED；参数畸形返回 INFR_ERR_INVALID_ARGUMENT。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_capability(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier,
                                   infr_kernel_capability_info *out);

/**
 * @brief [en] Find a registered kernel row.
 * @brief [zh] 查找已注册的内核行。
 * @param name [en] Matrix kernel key.
 * @param name [zh] 矩阵表里的内核键名。
 * @param dtype [en] Element type.
 * @param dtype [zh] 元素类型。
 * @param quant [en] Quantization scheme.
 * @param quant [zh] 量化方案。
 * @param tier [en] Implementation tier.
 * @param tier [zh] 实现档位。
 * @return [en] The row, or NULL when absent; a NULL body is never registered.
 * @return [zh] 命中行；不存在时为 NULL（NULL 实现永不入库）。
 * @since 0.1.0
 * @exporter
 */
const infr_kernel_desc *infr_kernel_find(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier);

/**
 * @brief [en] Register every kernel tier this build compiled, and point the
 * default tier at the best of them.
 * @brief [zh] 注册本构建编译进来的全部档位，并把默认档指向其中最好的那一档。
 * @return [en] INFR_OK, or the first registration error: `INFR_ERR_BUFFER_TOO_SMALL` when the
 *         fixed registry table is full, or `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or
 *         a NULL body.
 * @return [zh] INFR_OK，或第一次登记错误：固定注册表满时为 `INFR_ERR_BUFFER_TOO_SMALL`，
 *         行冲突或实现体为空时为 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Idempotent, and it also **resets the tier policy** to this build's
 * default, which is why a test can call it in `TearDown` to undo an
 * `infr_kernel_set_tier`.
 * @note [en] The default is decided by the same preprocessor guard each tier
 * body uses
 *            (`__SSE2__`, `__ARM_NEON`, `__ARM_FEATURE_DSP`, `__riscv_vector`),
 * so a tier is the default exactly when its bodies were compiled. It is **not**
 * a CPU probe: every tier in this library is covered by the baseline that built
 * it, and a build that disables the ISA (`-march=armv8-a+nosimd`) registers no
 * row for it and falls back per cell.
 * @note [zh] 幂等；它还会把档位策略**重置**为本构建的默认值，所以测试可以在
 * `TearDown` 里调它来撤销 `infr_kernel_set_tier`。
 * @note [zh]
 * 默认档用的是各档内核体自己的那套预处理守卫（`__SSE2__`、`__ARM_NEON`、
 *            `__ARM_FEATURE_DSP`、`__riscv_vector`），所以「某档是默认」等价于「它的体被
 *            编进来了」。这**不是** CPU
 * 探测：本库的每一档都被构建它的基线覆盖，而关掉该 ISA
 * 的构建（`-march=armv8-a+nosimd`）根本登记不了那一行，于是按格退到 scalar。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_init(void);

/**
 * @brief [en] Set the tier the composed operators ask for.
 * @brief [zh] 设置组合算子要用的档位。
 * @param tier [en] Tier to prefer.
 * @param tier [zh] 优先使用的档位。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT when `tier` is not one of the enum
 * values.
 * @note [en] This is a **policy, not a promise**: `infr_kernel_find_best` still
 * falls back to the scalar reference for any cell the requested tier does not
 * have, so asking for a tier this build cannot provide degrades per cell
 * instead of failing the graph. Setting a tier to measure it is the intended
 * use; a consumer sets it once at init.
 * @note [zh]
 * 这是**策略而不是承诺**：请求的档位没有某格时，`infr_kernel_find_best`
 * 仍会退到 scalar
 * 参考实现，所以「要一个本构建给不出的档」是按格降级，而不是让整张图失败。
 *            它的正当用途是选档测量；消费者在初始化时设置一次即可。
 * @note [en] Single-threaded, at init time, like the registry itself.
 * @note [zh] 与注册表一样，初始化阶段单线程调用。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_set_tier(infr_tier tier);

/**
 * @brief [en] Report the tier policy in force.
 * @brief [zh] 报告当前生效的档位策略。
 * @return [en] The tier the composed operators will ask for first.
 * @return [zh] 组合算子会优先请求的档位。
 * @note [en] `INFR_TIER_SCALAR` until something calls `infr_kernel_init`; after
 * an explicit `infr_kernel_set_tier` it keeps returning that choice, because an
 * explicit decision outranks the platform default.
 * @note [zh] 在有人调 `infr_kernel_init` 之前是 `INFR_TIER_SCALAR`；显式调用过
 *            `infr_kernel_set_tier`
 * 之后一直返回那个选择，因为显式决定优先于平台默认。
 * @since 0.1.0
 * @exporter
 */
infr_tier infr_kernel_tier(void);

/**
 * @brief [en] Find the row for the current tier policy, falling back to the
 * scalar reference.
 * @brief [zh] 按当前档位策略查行，取不到时退到 scalar 参考实现。
 * @param name [en] Matrix kernel key.
 * @param name [zh] 矩阵表里的内核键名。
 * @param dtype [en] Element type.
 * @param dtype [zh] 元素类型。
 * @param quant [en] Quantization scheme.
 * @param quant [zh] 量化方案。
 * @return [en] The policy's row, else the scalar row, else NULL; a NULL body is
 * never registered.
 * @return [zh] 策略档的行，否则 scalar 行，再否则 NULL（NULL 实现永不入库）。
 * @note [en] This is the only place the composed operators ask the registry:
 * the tier is a property of the platform, so it is decided here instead of at
 * seven call sites. The chain is **vendor, then the policy's tier, then the
 * scalar reference**; the one exception is an explicit
 * `infr_kernel_set_tier(INFR_TIER_SCALAR)`, which is the reference pin and
 * therefore the whole chain. The pin is the *call*, not the value: a platform
 * whose default tier is scalar still reaches the vendor rows. Asking for a
 * specific tier is still `infr_kernel_find`, which is what the parity tests use
 * to compare two bodies on one target.
 * @note [zh]
 * 组合算子只在这里向注册表提问：档位是平台的属性，所以在这一处决定，而不是散在
 *            七个调用点上。链条是**厂商档、策略档、scalar 参考实现**；唯一的例外
 * 是**显式**调用 `infr_kernel_set_tier(INFR_TIER_SCALAR)`——那是参考钉，因此整条
 * 链到此为止。看的是**调用**而不是值：默认档就是 scalar 的平台照样能走到厂商行。
 * 要指定某一档仍用 `infr_kernel_find`，parity 测试正是用它把两个体放在同一目标上
 * 对比。
 * @since 0.1.0
 * @exporter
 */
const infr_kernel_desc *infr_kernel_find_best(const char *name, infr_dtype dtype, infr_quant_kind quant);

/**
 * @brief [en] Ask whether this build carries one cell at one tier.
 * @brief [zh] 查询本构建在某一档上是否承载某一格。
 * @param name [en] Matrix kernel key.
 * @param name [zh] 矩阵表里的内核键名。
 * @param dtype [en] Element type.
 * @param dtype [zh] 元素类型。
 * @param quant [en] Quantization scheme.
 * @param quant [zh] 量化方案。
 * @param tier [en] Tier to ask about.
 * @param tier [zh] 要查询的档位。
 * @return [en] 1 when the row exists, else 0. A NULL or unknown name is 0 as
 * well, because the caller's next step is the same for all three.
 * @return [zh] 行存在返回 1，否则返回 0。名字为 NULL 或未知也是 0，因为三种情况
 * 下调用方的下一步相同。
 * @note [en] This is the read-only twin of `infr_kernel_find`: a coverage report
 * has to say "this cell has no vendor body **in this build**" without holding a
 * body pointer, and `matrix.yml` states intent while this states the binary's
 * fact. Neither is allowed to be inferred from the other.
 * @note [zh] 这是 `infr_kernel_find` 的只读孪生：覆盖率报告要说「这一格**在本
 * 构建里**没有厂商实现」，而不需要实现体指针；`matrix.yml` 说的是意图，这里说的
 * 是二进制的事实。两者都不许从对方推出来。
 * @note [en] Single-threaded, like the registry itself.
 * @note [zh] 与注册表一样，单线程调用。
 * @since 0.1.0
 * @exporter
 */
int infr_kernel_has(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier);

/**
 * @brief [en] Whether one dot call should cover a pair of activation windows on this build.
 * @brief [zh] 本构建里，一次点积调用是否应当覆盖一对激活窗口。
 * @return [en] 1 to pair, 0 to answer one window per call.
 * @return [zh] 返回 1 表示成对，0 表示一调用一个窗口。
 * @note [en] This is the capability rule behind `infr_quant.pixel_count`: the *runtime* owns the
 *            gather, so it is the runtime that has to know whether asking for two windows at once
 *            is the better of the two implementations this library carries. Both stay compiled --
 *            the kernel honours `pixel_count` either way -- and only this rule decides which one a
 *            convolution uses.
 *
 *            Measured on 2026-12-10 by swapping one object at a time (operator, 3x3, C=64):
 *            pairing is worth -4.5% on `cortex-a55` (0.3902 -> 0.3726 instructions per MAC) and
 *            costs +3.9% on `cortex-a53` (0.7143 -> 0.7425), whose cores have no dot product
 *            extension, so there the pair degenerates into two serial windows plus bookkeeping.
 *            The earlier -18.2% / -32.7% figures are retracted: they came from a dot object that
 *            ignored `pixel_count` and therefore computed one window of each pair, so the number
 *            described half the convolution. The rule therefore answers the fact
 *            that decides it -- whether the extension is there -- and not how wide the register
 *            file is. It is a pure function of the build and of the core, not of the data, so it
 *            is safe to call per frame and needs no timing, no table and no I/O.
 *
 *            Per the resource-policy shape this project uses: the decision only chooses between
 *            two implementations of the **same** matrix row -- it never changes which row or tier
 *            runs -- and both implementations produce bit-identical output, so a device that
 *            decides differently cannot change the numbers.
 * @note [zh] 这是 `infr_quant.pixel_count` 背后的能力规则：gather 属于**运行时**，所以只有运行时
 *            知道"一次要两个窗口"是不是本库携带的两种实现里更好的那一种。两种实现都留在构建里
 *            ——内核无论如何都认 `pixel_count`——只有这条规则决定卷积用哪一种。
 *
 *            2026-12-10 逐对象替换实测（操作符，3×3，C=64）：成对在 `cortex-a55` 上值
 *            **−4.5%**（0.3902 → 0.3726 指令/MAC），在 `cortex-a53` 上**倒赔 +3.9%**
 *            （0.7143 → 0.7425）——那颗核没有点积扩展，成对退化成两个串行窗口再加簿记。
 *            早先的 −18.2% / −32.7% 已作废：它们来自一个不认 `pixel_count` 的旧点积对象，
 *            每次只算一对里的一个窗口，量到的是一半的卷积。所以规则改为回答真正
 *            决定它的那个事实——扩展在不在——而不是寄存器文件有多宽。它是构建与核的纯函数、
 *            与数据无关，所以每帧调用都安全，不需要计时、不需要表、不碰 I/O。
 *
 *            按本项目已有的资源决策形状：这条规则只在**同一**矩阵行的两种实现之间选，**永远不改**
 *            选哪一行/哪一档；而两种实现的输出逐位相同，所以"设备选了不同实现"改不动数值。
 * @note [en] Single-threaded, like the registry itself.
 * @note [zh] 与注册表一样，单线程调用。
 * @since 0.1.0
 * @exporter
 */
int infr_kernel_pairs_windows(void);

/**
 * @brief [en] Register every scalar kernel compiled into this library
 * (idempotent).
 * @brief [zh] 注册本库内已编译的全部 scalar 内核（幂等）。
 * @return [en] INFR_OK, or the first registration error: `INFR_ERR_BUFFER_TOO_SMALL` when the
 *         fixed registry table is full, or `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or
 *         a NULL body.
 * @return [zh] INFR_OK，或第一次登记错误：固定注册表满时为 `INFR_ERR_BUFFER_TOO_SMALL`，
 *         行冲突或实现体为空时为 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Exposed so a consumer (and the parity harness) can obtain the
 * reference implementations without knowing internal symbol names. A build that
 *            trims a scalar kernel also trims its row here.
 * @note [zh] 供消费者（与 parity 骨架）拿到参考实现，无需知道内部符号名；裁剪掉
 *            某个 scalar 内核时，这一行也一并消失。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_scalar(void);

/**
 * @brief [en] Register the reverse (gradient) bodies this build contains;
 * idempotent.
 * @brief [zh] 注册本次构建包含的反向（梯度）体；幂等。
 * @return [en] INFR_OK, or the first registration error: `INFR_ERR_BUFFER_TOO_SMALL` when the
 *         fixed registry table is full, or `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or
 *         a NULL body.
 * @return [zh] INFR_OK，或第一次登记错误：固定注册表满时为 `INFR_ERR_BUFFER_TOO_SMALL`，
 *         行冲突或实现体为空时为 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Deliberately **not** part of `infr_kernel_init`. A row that holds
 * the address of a body is a reference the linker cannot drop, so registering
 * the reverses at init would put every gradient body into an inference-only
 * binary and make link-time trimming nominal. `infr_graph_backward` calls this
 * on its first pass; a consumer that reaches for a reverse body by name -- a
 * parity harness, a test -- calls it too.
 * @note [zh] 刻意**不**放进
 * `infr_kernel_init`：一行持有某个体的地址就是链接器丢不掉的引用， 在 init
 * 里登记反向体会把每一份梯度代码都塞进纯推理二进制，"链接期裁剪"于是名存实亡。
 *            `infr_graph_backward`
 * 在第一次反向趟调用它；按名字直接取反向体的消费者（parity 骨架、
 *            测试）也调它。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_grad(void);

/**
 * @brief [en] Register the Cortex-M DSP tier rows this build actually contains.
 * @brief [zh] 注册本次构建真正包含的 Cortex-M DSP 档位行。
 * @return [en] INFR_OK when every row registered (including the empty case);
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the registry table is full, or
 *         `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or a NULL body.
 * @return [zh] 全部登记成功时返回 INFR_OK（空集也算成功）；注册表满时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`，行冲突或实现体为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] On a target without `__ARM_FEATURE_DSP` this registers nothing and
 * returns INFR_OK: the tier is a capability of the build, not of the API, so a
 * caller does not have to know which core it runs on before asking.
 * `infr_kernel_find` then reports the absence, which is the fact a graph
 * resolves against.
 * @note [zh] 目标不带 `__ARM_FEATURE_DSP` 时它什么都不登记并返回
 * INFR_OK：档位是构建的 能力而不是 API
 * 的能力，因此调用方不必先知道自己跑在哪个核上。缺席由 `infr_kernel_find`
 * 如实报出，那正是图层据以解析的事实。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_arm_m(void);

/**
 * @brief [en] Register the AArch32/AArch64 NEON tier rows this build actually
 * contains.
 * @brief [zh] 注册本次构建真正包含的 AArch32/AArch64 NEON 档位行。
 * @return [en] INFR_OK when every row registered (including the empty case);
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the registry table is full, or
 *         `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or a NULL body.
 * @return [zh] 全部登记成功时返回 INFR_OK（空集也算成功）；注册表满时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`，行冲突或实现体为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Same posture as the DSP tier: the tier is a capability of the
 * build. AArch64 always advertises `__ARM_NEON`, AArch32 only when the selected
 * FPU has it, so a build that cannot run the code cannot register the row
 * either, and `infr_kernel_find` reports the absence instead of the caller
 * guessing.
 * @note [zh] 与 DSP 档位同一姿态：档位是构建能力。AArch64 总是声称
 * `__ARM_NEON`，AArch32 只在所选 FPU
 * 带它时才是，因此跑不了这段代码的构建也登记不了这一行；缺席由
 * `infr_kernel_find` 如实报出，而不是让调用方去猜。
 * @note [en] Unlike the integer tiers, an fp32 NEON row is **not**
 * bit-identical to the reference: four lanes change the grouping of the partial
 * sums. Judge it with a ULP/relative window, which is what the parity harness
 * does for floating point.
 * @note [zh] 与整数档位不同，fp32 的 NEON
 * 行**不是**逐位相同：四车道改变了部分和的合并顺序。判定要用
 *            ULP/相对窗口——parity 骨架对浮点本来就是这么判的。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_arm_neon(void);

/**
 * @brief [en] Register the RISC-V Vector tier rows this build actually
 * contains.
 * @brief [zh] 注册本次构建真正包含的 RISC-V Vector 档位行。
 * @return [en] INFR_OK when every row registered (including the empty case);
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the registry table is full, or
 *         `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or a NULL body.
 * @return [zh] 全部登记成功时返回 INFR_OK（空集也算成功）；注册表满时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`，行冲突或实现体为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Same posture as the DSP and NEON tiers: the tier is a capability
 * of the build. GCC defines `__riscv_vector` only for `-march=...v...`, so a
 * build without the extension registers nothing and `infr_kernel_find` reports
 * the absence.
 * @note [zh] 与 DSP、NEON 档位同一姿态：档位是构建能力。GCC 只在
 * `-march=...v...` 时定义
 *            `__riscv_vector`，没有该扩展的构建什么都不登记，缺席由
 * `infr_kernel_find` 如实报出。
 * @note [en] As on NEON, the two fp32 reductions (dot product and sum) are
 * **not** bit-identical to the reference: one running float became one partial
 * sum per lane. The four elementwise kernels are. The parity harness draws that
 * line.
 * @note [zh] 与 NEON 一样，两个 fp32
 * 归约（点积与求和）**不是**逐位相同：一条流水 float 变成了
 *            每个车道一条部分和。四个逐元素内核则是。这条界线由 parity
 * 骨架画出。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_rvv(void);

/**
 * @brief [en] Register the x86 (SSE2) tier rows this build actually contains.
 * @brief [zh] 注册本次构建真正包含的 x86（SSE2）档位行。
 * @return [en] INFR_OK when every row registered (including the empty case);
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the registry table is full, or
 *         `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or a NULL body.
 * @return [zh] 全部登记成功时返回 INFR_OK（空集也算成功）；注册表满时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`，行冲突或实现体为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Same posture again, with one difference worth stating: SSE2 is
 * baseline on x86-64 but not on 32-bit x86, so the guard is the compiler's
 * answer and not an assumption about the machine the library happens to be
 * built on.
 * @note [zh] 又是同一姿态，但有一点值得写清：SSE2 在 x86-64 上是基线、在 32 位
 * x86 上不是，因此 守卫由编译器回答，而不是对本库恰好被构建于哪台机器作假设。
 * @note [en] This is the only vector tier a host test run can actually execute,
 * which makes it the tier whose parity assertions run in `conan create` instead
 * of in a probe elsewhere.
 * @note [zh] 这是宿主测试唯一能真正执行的向量档位，因此它的 parity 断言跑在
 * `conan create` 里， 而不是跑在别处的探针上。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_x86(void);

/**
 * @brief [en] Register the vendor rows; a no-op returning INFR_OK when no
 * vendor library is on.
 * @brief [zh] 注册厂商行；没有启用任何厂商库时是返回 INFR_OK 的空操作。
 * @return [en] INFR_OK when no vendor library is configured or every row registered;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the registry table is full, or
 *         `INFR_ERR_INVALID_ARGUMENT` on a conflicting row or a NULL body.
 * @return [zh] 未配置厂商库或全部登记成功时返回 INFR_OK；注册表满时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`，行冲突或实现体为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] The tier exists in `infr_tier` whether or not a vendor library was
 * configured, so the call is unconditional like the other five: the registry,
 * not the caller, decides which rows exist.
 * @note [zh] 无论是否配置了厂商库，`infr_tier`
 * 里都有这一档，所以这次调用与另外五次一样无条件
 *            写出：哪些行存在由注册表决定，而不是由调用方。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kernel_register_vendor(void);

/**
 * @brief [en] Convert an IEEE-754 binary32 value to the nearest binary16 bit
 * pattern.
 * @brief [zh] 把 IEEE-754 binary32 值转换为最近的 binary16 位模式。
 * @param value [en] Value to convert.
 * @param value [zh] 要转换的值。
 * @return [en] The binary16 bit pattern, round-to-nearest-even, subnormals
 * preserved; NaN stays NaN.
 * @return [zh] binary16 位模式，就近偶数舍入并保留次正规数；NaN 仍为 NaN。
 * @since 0.1.0
 * @exporter
 */
uint16_t infr_f16_from_f32(float value);

/**
 * @brief [en] Convert a binary16 bit pattern to its exact binary32 value.
 * @brief [zh] 把 binary16 位模式转换为精确的 binary32 值。
 * @param bits [en] Binary16 bit pattern.
 * @param bits [zh] binary16 位模式。
 * @return [en] The exact binary32 value.
 * @return [zh] 精确的 binary32 值。
 * @since 0.1.0
 * @exporter
 */
float infr_f16_to_f32(uint16_t bits);

/**
 * @brief [en] Convert an IEEE-754 binary32 value to the nearest bfloat16 bit
 * pattern.
 * @brief [zh] 把 IEEE-754 binary32 值转换为最近的 bfloat16 位模式。
 * @param value [en] Value to convert.
 * @param value [zh] 要转换的值。
 * @return [en] The bfloat16 bit pattern, round-to-nearest-even; NaN stays
 * NaN.
 * @return [zh] bfloat16 位模式，就近偶数舍入；NaN 仍为 NaN。
 * @since 0.1.0
 * @exporter
 */
uint16_t infr_bf16_from_f32(float value);

/**
 * @brief [en] Convert a bfloat16 bit pattern to its exact binary32 value.
 * @brief [zh] 把 bfloat16 位模式转换为精确的 binary32 值。
 * @param bits [en] bfloat16 bit pattern.
 * @param bits [zh] bfloat16 位模式。
 * @return [en] The exact binary32 value.
 * @return [zh] 精确的 binary32 值。
 * @since 0.1.0
 * @exporter
 */
float infr_bf16_to_f32(uint16_t bits);

/**
 * @brief [en] Stable, non-NULL name of a status code (safe in log format
 * strings).
 * @brief [zh] 状态码的稳定非空名称（可安全用于日志格式串）。
 * @param status [en] Status code.
 * @param status [zh] 状态码。
 * @return [en] A static string; unknown values map to "INFR_STATUS_UNKNOWN".
 * @return [zh] 静态字符串；未知值映射为 "INFR_STATUS_UNKNOWN"。
 * @since 0.1.0
 * @exporter
 */
const char *infr_status_str(infr_status status);

#ifdef __cplusplus
}
#endif
