// Conan::ImportStart
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/* Generated operator and attribute facts from `src/spec/vocab.yml`; the C ABI
 * queries below expose them without a second hand-written table.
 *
 * 从 `src/spec/vocab.yml` 生成的算子与属性事实；下面的 C ABI 查询直接暴露
 * 它们，不再维护第二张手写表。 */
#if defined(KAT_OP_FACTS_INCLUDE)
/* The KAT build passes the trimmed facts file as an unquoted path; the two-step
 * stringify produces the `"...inc"` spelling `#include` wants. Spelling it
 * through a macro also keeps cppcheck from reading the directive as an empty
 * `#include` ("No header in #include"): a checker cannot expand a macro that is
 * itself the whole header name.
 *
 * KAT 构建传入的是不带引号的路径，两级字符串化给出 `#include` 需要的 `"...inc"`
 * 拼法。经由宏拼写还让 cppcheck 不会把这条指令读成空的 `#include`
 * （"No header in #include"）：检查器展开不了直接充当整个头文件名的宏。 */
#define INFR_KAT_STR_(text) #text              /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KAT_STR(text) INFR_KAT_STR_(text) /* NOLINT(cppcoreguidelines-macro-usage) */
#include INFR_KAT_STR(KAT_OP_FACTS_INCLUDE)
#else
#include "op_generated.inc"
#endif

/*!
 * @ingroup group_contract
 * @file
 * @brief [en] Contract glue that is not a kernel body: activation-code validation, the registry, status naming.
 * @brief [zh] 不是内核体的契约粘合：激活码校验、注册表、状态名。
 * @since 0.1.0
 */

/* Activation, quantize and workspace bodies live in src/kernel/scalar and
 * src/runtime respectively; a body that is not implemented must report
 * INFR_ERR_NOT_IMPLEMENTED, never INFR_OK.
 *
 * 激活、量化与工作区的实体分别在 src/kernel/scalar 与 src/runtime；未实现的体
 * 一律返回 INFR_ERR_NOT_IMPLEMENTED，不返回 INFR_OK。 */

/**
 * @brief [en] Validate a fused-activation code and convert it to the enum.
 * @brief [zh] 校验融合激活码并转换为枚举值。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_activation_from_code(uint32_t code, infr_activation *out) {
    if (out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (code >= (uint32_t)INFR_ACT_COUNT) {
        return INFR_ERR_UNSUPPORTED;
    }
    *out = (infr_activation)code;
    return INFR_OK;
}

/*
 * Fixed-capacity registry. Static storage only (no dynamic allocation, MCU
 * friendly), linear search over a table small enough that the cost is noise.
 * Registration happens at init time, single-threaded; see kernel.h.
 *
 * The capacity is generated from the matrix's per-tier row counts, so adding a
 * matrix row grows the table instead of silently consuming the last spare slot.
 * `INFR_KERNEL_REGISTRY_EXTRA_ROWS` is the only optional headroom knob; a build
 * profile may define it without touching this translation unit.
 *
 * 定容量注册表：只用静态存储（不动态分配，适配 MCU），线性查找。
 * 注册在初始化阶段单线程进行；见 kernel.h。
 *
 * 容量由矩阵各档位的行数生成，于是矩阵加一行会扩大表，而不是悄悄吃掉最后一个空位。
 * `INFR_KERNEL_REGISTRY_EXTRA_ROWS` 是唯一的可选余量旋钮；构建 profile 定义它即可，
 * 不需要改这个编译单元。
 */

#include "registry_capacity_generated.inc"

#if !defined(KAT_OP_FACTS_INCLUDE)
typedef struct infr_kernel_cap_row {
    const char *name;
    uint32_t dq_mask;
    uint32_t tier_mask;
    uint32_t param_bytes;
    uint32_t param_abi_version;
    uint32_t flags;
    uint32_t tolerance_override;
    uint32_t scratch_alignment;
} infr_kernel_cap_row;

#include "kernel_capability_generated.inc"
#endif

static infr_kernel_desc g_kernel_table[INFR_KERNEL_TABLE_CAPACITY];
static infr_kernel_v2_fn g_kernel_v2_table[INFR_KERNEL_TABLE_CAPACITY];
/* No initializer on purpose: `= 0U` would put this in `.data`, and on a bare-metal
 * image `.data` only holds its values if a startup routine copies it out of FLASH.
 * A counter that happens to be garbage before registration then reads past the
 * table and takes the whole image down (found by the k0 KAT on mps2-an505: the
 * fault landed on `&g_kernel_table[0]`, i.e. "called through a garbage row").
 * `.bss` is the right home: it is the section startup zeroes, and this file keeps
 * *no* mutable initialised globals at all.
 *
 * 刻意不写初始化器：`= 0U` 会把它放进 `.data`，而裸机镜像里的 `.data` 只有在
 * 启动代码把它从 FLASH 搬过去之后才有值。注册前计数是垃圾值 → 越过表尾读 → 整个
 * 镜像挂掉（k0 KAT 在 mps2-an505 上发现的：故障 PC 落在 `&g_kernel_table[0]`，
 * 即“从一个垃圾行里取函数指针调用”）。它的家在 `.bss`：那是启动代码清零的段，
 * 本文件也从此**不**持有任何可变且带初值的全局对象。 */
static uint32_t g_kernel_count;

/* Name comparison without the C library. The registry sits on the boot path of a
 * bare-metal image, so it must not pull a library routine in: the multilib that
 * matches this toolchain emits instructions a given target model may refuse, and
 * a registry that only exists to look a kernel up has no business deciding
 * whether the image boots. Measured on the M-profile QEMU target, where the
 * fault landed inside the library's string compare, not in any kernel.
 *
 * 不借 C 库比较名字。注册表在裸机镜像的启动路径上，不该把库函数拉进来：与该工
 * 具链匹配的多库会生成个别目标模型拒绝执行的指令，而注册表的职责只是查内核，
 * 不该决定镜像能不能起来。在 M-profile 的 QEMU 目标上实测：故障落在库的字符串
 * 比较里，而不是任何内核里。 */
static int name_equal(const char *left, const char *right) {
    while (*left == *right) {
        if (*left == '\0') {
            return 1;
        }
        ++left;
        ++right;
    }
    return 0;
}

/**
 * @brief [en] Number of generated operator descriptors.
 * @brief [zh] 生成的算子描述符条数。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_op_count(void) { return kOpFactCount; }

/**
 * @brief [en] Look up an operator descriptor by wire code.
 * @brief [zh] 按线格式码查找算子描述符。
 * @since 0.1.0
 * @attacher
 */
const infr_op_descriptor *infr_op_get_info(uint32_t code) {
    uint32_t i;
    for (i = 0U; i < kOpFactCount; ++i) {
        if (kOpFacts[i].code == code) {
            return &kOpFacts[i];
        }
    }
    return NULL;
}

/**
 * @brief [en] Look up an operator descriptor by exact name.
 * @brief [zh] 按精确名字查找算子描述符。
 * @since 0.1.0
 * @attacher
 */
const infr_op_descriptor *infr_op_get_info_by_name(const char *name) {
    uint32_t i;
    if (name == NULL) {
        return NULL;
    }
    for (i = 0U; i < kOpFactCount; ++i) {
        if (name_equal(kOpFacts[i].name, name)) {
            return &kOpFacts[i];
        }
    }
    return NULL;
}

/**
 * @brief [en] Number of generated attribute schema descriptors.
 * @brief [zh] 生成的属性 schema 描述符条数。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_attr_count(void) { return kAttrFactCount; }

/**
 * @brief [en] Look up an attribute descriptor by sorted index.
 * @brief [zh] 按排序下标查找属性描述符。
 * @since 0.1.0
 * @attacher
 */
const infr_attr_descriptor *infr_attr_get_info_at(uint32_t index) {
    if (index >= kAttrFactCount) {
        return NULL;
    }
    return &kAttrFacts[index];
}

/**
 * @brief [en] Look up an attribute descriptor by exact name.
 * @brief [zh] 按精确名字查找属性描述符。
 * @since 0.1.0
 * @attacher
 */
const infr_attr_descriptor *infr_attr_get_info(const char *name) {
    uint32_t i;
    if (name == NULL) {
        return NULL;
    }
    for (i = 0U; i < kAttrFactCount; ++i) {
        if (name_equal(kAttrFacts[i].name, name)) {
            return &kAttrFacts[i];
        }
    }
    return NULL;
}

/**
 * @brief [en] Register one kernel row; idempotent for an identical body, rejects a conflicting one.
 * @brief [zh] 注册一行内核；同一个体重复注册幂等，冲突的体一律拒绝。
 * @since 0.1.0
 */
static infr_status register_kernel_row(const infr_kernel_desc *kernel, infr_kernel_v2_fn fn_v2) {
    uint32_t i;

    if (kernel == NULL || kernel->name == NULL || kernel->fn == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (i = 0U; i < g_kernel_count; ++i) {
        const infr_kernel_desc *row = &g_kernel_table[i];
        if (row->dtype == kernel->dtype && row->quant == kernel->quant && row->tier == kernel->tier &&
            name_equal(row->name, kernel->name)) {
            /* Idempotent re-registration is fine; a conflicting body is not. A legacy
             * re-registration must not erase an already attached v2 hook. */
            if (row->fn != kernel->fn) {
                return INFR_ERR_INVALID_ARGUMENT;
            }
            if (fn_v2 == NULL) {
                return INFR_OK;
            }
            if (g_kernel_v2_table[i] == NULL) {
                g_kernel_v2_table[i] = fn_v2;
                return INFR_OK;
            }
            return g_kernel_v2_table[i] == fn_v2 ? INFR_OK : INFR_ERR_INVALID_ARGUMENT;
        }
    }
    if (g_kernel_count >= INFR_KERNEL_TABLE_CAPACITY) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    g_kernel_table[g_kernel_count] = *kernel;
    g_kernel_v2_table[g_kernel_count] = fn_v2;
    ++g_kernel_count;
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_kernel_register` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kernel_register` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_register(const infr_kernel_desc *kernel) { return register_kernel_row(kernel, NULL); }

/**
 * @brief [en] Register one row with the optional explicit-parameter v2 body.
 * @brief [zh] 登记一行并附带可选的显式参数 v2 主体。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_register_v2(const infr_kernel_desc_v2 *kernel) {
    infr_kernel_desc base = {0};

    if (kernel == NULL || kernel->struct_size < (uint32_t)sizeof(infr_kernel_desc_v2) ||
        kernel->version != INFR_KERNEL_DESC_V2_VERSION || kernel->name == NULL || kernel->fn == NULL ||
        kernel->fn_v2 == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    base.name = kernel->name;
    base.dtype = kernel->dtype;
    base.quant = kernel->quant;
    base.tier = kernel->tier;
    base.fn = kernel->fn;
    return register_kernel_row(&base, kernel->fn_v2);
}

/**
 * @brief [en] Execute one registered row, using its v2 hook when params are supplied.
 * @brief [zh] 执行一行已登记内核；提供参数时使用其 v2 钩子。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_execute(const infr_kernel_desc *kernel, const infr_kernel_params *params,
                                const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant) {
    uint32_t i;

    if (kernel == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (params == NULL) {
        return kernel->fn == NULL ? INFR_ERR_INVALID_ARGUMENT : kernel->fn(inputs, outputs, element_count, quant);
    }
    if (params->bytes == NULL || params->size == 0U || params->abi_version != INFR_KERNEL_PARAMS_ABI_VERSION) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (i = 0U; i < g_kernel_count; ++i) {
        const infr_kernel_desc *row = &g_kernel_table[i];
        const int same_slot = (row == kernel) || (row->dtype == kernel->dtype && row->quant == kernel->quant &&
                                                  row->tier == kernel->tier && row->fn == kernel->fn &&
                                                  name_equal(row->name, kernel->name));
        if (same_slot) {
            if (g_kernel_v2_table[i] == NULL) {
                return INFR_ERR_UNSUPPORTED;
            }
            return g_kernel_v2_table[i](params, inputs, outputs, element_count, quant);
        }
    }
    return INFR_ERR_UNSUPPORTED;
}

/**
 * @brief [en] Report the matrix-derived capability record for one kernel cell.
 * @brief [zh] 报告单个内核格由矩阵派生的能力记录。
 * @since 0.1.0
 */
#if defined(KAT_OP_FACTS_INCLUDE)
/**
 * @brief [en] Implements the public `infr_kernel_capability` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kernel_capability` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_capability(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier,
                                   infr_kernel_capability_info *out) {
    (void)name;
    (void)dtype;
    (void)quant;
    (void)tier;
    (void)out;
    return INFR_ERR_NOT_IMPLEMENTED;
}
#else
/**
 * @brief [en] Implements the public `infr_kernel_capability` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kernel_capability` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_capability(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier,
                                   infr_kernel_capability_info *out) {
    uint32_t i;
    uint32_t bit;

    if (name == NULL || out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (out->struct_size != 0U && out->struct_size < (uint32_t)sizeof(infr_kernel_capability_info)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((uint32_t)dtype < (uint32_t)INFR_DTYPE_F32 || (uint32_t)dtype > (uint32_t)INFR_DTYPE_BF16 ||
        (uint32_t)quant > (uint32_t)INFR_QUANT_PER_GROUP || (uint32_t)tier > (uint32_t)INFR_TIER_VENDOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    for (i = 0U; i < kKernelCapabilityRowCount; ++i) {
        if (name_equal(kKernelCapabilityRows[i].name, name)) {
            break;
        }
    }
    if (i == kKernelCapabilityRowCount) {
        return INFR_ERR_UNSUPPORTED;
    }
    bit = 1U << (((uint32_t)dtype - 1U) * 4U + (uint32_t)quant);
    if ((kKernelCapabilityRows[i].dq_mask & bit) == 0U ||
        (kKernelCapabilityRows[i].tier_mask & (1U << (uint32_t)tier)) == 0U) {
        return INFR_ERR_UNSUPPORTED;
    }
    infr_kernel_capability_info caps = {0};
    caps.struct_size = (uint32_t)sizeof(caps);
    caps.version = INFR_KERNEL_CAPABILITY_VERSION;
    caps.flags = INFR_KERNEL_CAP_DECLARED | kKernelCapabilityRows[i].flags;
    if (infr_kernel_find(name, dtype, quant, tier) != NULL) {
        caps.flags |= INFR_KERNEL_CAP_IMPLEMENTED;
    }
    caps.param_bytes = kKernelCapabilityRows[i].param_bytes;
    caps.param_abi_version = kKernelCapabilityRows[i].param_abi_version;
    caps.scratch_alignment = kKernelCapabilityRows[i].scratch_alignment;
    if (kKernelCapabilityRows[i].tolerance_override != INFR_KERNEL_TOLERANCE_UNSPECIFIED) {
        caps.tolerance = kKernelCapabilityRows[i].tolerance_override;
    } else if (dtype == INFR_DTYPE_F32 || dtype == INFR_DTYPE_F16 || dtype == INFR_DTYPE_BF16) {
        caps.tolerance = kKernelToleranceFloating;
    } else {
        caps.tolerance = kKernelToleranceInteger;
    }
    *out = caps;
    return INFR_OK;
}
#endif

/**
 * @brief [en] Find a registered row by (name, dtype, quant, tier); NULL means absent, not an error.
 * @brief [zh] 按（名字、dtype、quant、tier）查找已注册的行；NULL 表示没有，不是错误。
 * @since 0.1.0
 * @attacher
 */
const infr_kernel_desc *infr_kernel_find(const char *name, infr_dtype dtype, infr_quant_kind quant, infr_tier tier) {
    uint32_t i;

    if (name == NULL) {
        return NULL;
    }
    for (i = 0U; i < g_kernel_count; ++i) {
        const infr_kernel_desc *row = &g_kernel_table[i];
        if (row->dtype == dtype && row->quant == quant && row->tier == tier && name_equal(row->name, name)) {
            return row;
        }
    }
    return NULL; /* Absent is a fact the caller must handle, never an error to paper over. */
}

/**
 * @brief [en] Stable textual name of a status code, for logs and test failure messages.
 * @brief [zh] 状态码的稳定文本名，供日志与测试失败信息使用。
 * @since 0.1.0
 * @attacher
 */
const char *infr_status_str(infr_status status) {
    switch (status) {
    case INFR_OK:
        return "INFR_OK";
    case INFR_ERR_INVALID_ARGUMENT:
        return "INFR_ERR_INVALID_ARGUMENT";
    case INFR_ERR_UNSUPPORTED:
        return "INFR_ERR_UNSUPPORTED";
    case INFR_ERR_BUFFER_TOO_SMALL:
        return "INFR_ERR_BUFFER_TOO_SMALL";
    case INFR_ERR_NOT_IMPLEMENTED:
        return "INFR_ERR_NOT_IMPLEMENTED";
    default:
        return "INFR_STATUS_UNKNOWN";
    }
}
