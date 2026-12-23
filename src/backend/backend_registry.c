// Conan::ImportStart
#include <stddef.h>
#include <string.h>

#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Static backend/tier descriptor table and capability query.
 * @brief [zh] 静态后端/档位描述符表与能力查询。
 * @note [en] H-05 freezes one query surface for both tiers and vendor
 * backends. Tier descriptors answer from the kernel registry; vendor
 * descriptors answer from the matrix-generated capability table plus the
 * compile-time build switches. An uncompiled vendor is still discoverable by
 * name, but its query says `INFR_ERR_NOT_IMPLEMENTED` instead of pretending to
 * support a cell.
 * @note [zh] H-05 为档位与厂商后端冻结同一套查询面。档位描述符由内核注册表回答；
 * 厂商描述符由矩阵生成的能力表加上编译期构建开关回答。未编入的厂商仍可按名发现，
 * 但查询答 `INFR_ERR_NOT_IMPLEMENTED`，而不是假装支持某个格子。
 * @since 0.1.0
 */

enum { INFR_BACKEND_CAP_CMSIS_NN = 0, INFR_BACKEND_CAP_XNNPACK = 1 };

enum { INFR_BACKEND_COND_NONE = 0, INFR_BACKEND_COND_CMSIS_F32 = 1 };

typedef struct infr_backend_cap_row {
    uint8_t backend;
    const char *op;
    infr_dtype dtype;
    infr_quant_kind quant;
    uint8_t rank;
    infr_backend_layout layout;
    uint8_t condition;
} infr_backend_cap_row;

#include "backend_capability_generated.inc"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define INFR_BACKEND_TARGET_X86 INFR_BACKEND_PLATFORM_X86
#else
#define INFR_BACKEND_TARGET_X86 0U
#endif
#if defined(__arm__) || defined(__aarch64__) || defined(_M_ARM) || defined(_M_ARM64)
#define INFR_BACKEND_TARGET_ARM INFR_BACKEND_PLATFORM_ARM
#else
#define INFR_BACKEND_TARGET_ARM 0U
#endif
#if defined(__riscv)
#define INFR_BACKEND_TARGET_RISCV INFR_BACKEND_PLATFORM_RISCV
#else
#define INFR_BACKEND_TARGET_RISCV 0U
#endif
#define INFR_BACKEND_TARGET_PLATFORM (INFR_BACKEND_TARGET_X86 | INFR_BACKEND_TARGET_ARM | INFR_BACKEND_TARGET_RISCV)

#if defined(__ARM_FEATURE_DSP) || defined(__ARM_FEATURE_SIMD32)
#define INFR_BACKEND_HOST_DSP INFR_BACKEND_FEATURE_DSP
#else
#define INFR_BACKEND_HOST_DSP 0U
#endif
#if defined(__ARM_NEON)
#define INFR_BACKEND_HOST_NEON INFR_BACKEND_FEATURE_NEON
#else
#define INFR_BACKEND_HOST_NEON 0U
#endif
#if defined(__riscv_vector)
#define INFR_BACKEND_HOST_RVV INFR_BACKEND_FEATURE_RVV
#else
#define INFR_BACKEND_HOST_RVV 0U
#endif
#if defined(__SSE2__) || defined(_M_X64)
#define INFR_BACKEND_HOST_X86_SIMD INFR_BACKEND_FEATURE_X86_SIMD
#else
#define INFR_BACKEND_HOST_X86_SIMD 0U
#endif

#ifndef INFR_BACKEND_RVV_VLEN_BITS
#if defined(__riscv_vector) && defined(__riscv_v_min_vlen)
#define INFR_BACKEND_RVV_VLEN_BITS ((uint32_t)__riscv_v_min_vlen)
#else
#define INFR_BACKEND_RVV_VLEN_BITS 0U
#endif
#endif

/* The runtime VLEN can be wider than the compiler's minimum (`__riscv_v_min_vlen`), and the
 * platform query promises the VLEN of the machine that answers, not the compile-time floor.
 * `vsetvli` with an e8/m1 configuration reports VLMAX = VLEN/8; on non-RVV builds the branch is
 * compiled out and the 0 macro is returned. On a vector build without GNU-style inline asm the
 * compile-time minimum remains the fallback.
 *
 * 运行时 VLEN 可以宽于编译器最小值（`__riscv_v_min_vlen`），而平台查询承诺的是回答者的
 * 机器 VLEN，不是编译期下限。e8/m1 的 `vsetvli` 报 VLMAX = VLEN/8；非 RVV 构建整段编掉并
 * 返回 0 宏，矢量构建若没有 GNU 风格内联汇编则退回编译期最小值。 */
static uint32_t rvv_runtime_vlen_bits(void) {
#if defined(__riscv_vector) && (defined(__GNUC__) || defined(__clang__))
    unsigned long vlmax = 0UL;
    __asm__ volatile("vsetvli %0, zero, e8, m1, ta, ma" : "=r"(vlmax));
    if (vlmax > 0UL) {
        return (uint32_t)(vlmax * 8UL);
    }
#endif
    return (uint32_t)INFR_BACKEND_RVV_VLEN_BITS;
}

static int backend_condition_met(uint8_t condition) {
    switch (condition) {
    case INFR_BACKEND_COND_NONE:
        return 1;
    case INFR_BACKEND_COND_CMSIS_F32:
#if defined(INFR_WITH_CMSIS_NN) && defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32
        return 1;
#else
        return 0;
#endif
    default:
        return 0;
    }
}

static infr_status tier_query(const infr_backend_descriptor *backend, const infr_backend_query *query) {
    if (backend == NULL || query == NULL || query->op == NULL || query->op[0] == '\0') {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_status initialized = infr_kernel_init();
    if (initialized != INFR_OK) {
        return initialized;
    }
    return infr_kernel_has(query->op, query->dtype, query->quant, backend->tier) != 0 ? INFR_OK : INFR_ERR_UNSUPPORTED;
}

static infr_status vendor_query(uint8_t backend_id, const infr_backend_query *query) {
    if (query == NULL || query->op == NULL || query->op[0] == '\0') {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    int compiled = 0;
    if (backend_id == INFR_BACKEND_CAP_CMSIS_NN) {
#if defined(INFR_WITH_CMSIS_NN)
        compiled = 1;
#endif
    } else if (backend_id == INFR_BACKEND_CAP_XNNPACK) {
#if defined(INFR_WITH_XNNPACK)
        compiled = 1;
#endif
    }
    if (compiled == 0) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    for (uint32_t i = 0U; i < kBackendCapabilityCount; ++i) {
        const infr_backend_cap_row *row = &kBackendCapabilities[i];
        if (row->backend != backend_id || strcmp(row->op, query->op) != 0 || row->dtype != query->dtype ||
            row->quant != query->quant) {
            continue;
        }
        if (query->shape != NULL && row->rank != 0U && query->shape->rank != row->rank) {
            continue;
        }
        if (query->layout != INFR_BACKEND_LAYOUT_ANY && row->layout != INFR_BACKEND_LAYOUT_ANY &&
            query->layout != row->layout) {
            continue;
        }
        return backend_condition_met(row->condition) != 0 ? INFR_OK : INFR_ERR_NOT_IMPLEMENTED;
    }
    return INFR_ERR_UNSUPPORTED;
}

static infr_status cmsis_query(const infr_backend_descriptor *backend, const infr_backend_query *query) {
    (void)backend;
    return vendor_query(INFR_BACKEND_CAP_CMSIS_NN, query);
}

static infr_status xnnpack_query(const infr_backend_descriptor *backend, const infr_backend_query *query) {
    (void)backend;
    return vendor_query(INFR_BACKEND_CAP_XNNPACK, query);
}

#if defined(INFR_WITH_CMSIS_NN) && defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32
#define INFR_BACKEND_CMSIS_F32_FEATURE INFR_BACKEND_FEATURE_F32
#else
#define INFR_BACKEND_CMSIS_F32_FEATURE 0U
#endif
#if defined(INFR_WITH_CMSIS_NN)
#define INFR_BACKEND_CMSIS_FEATURES                                                                                    \
    (INFR_BACKEND_FEATURE_INT8 | INFR_BACKEND_FEATURE_DETERMINISTIC | INFR_BACKEND_CMSIS_F32_FEATURE)
#else
#define INFR_BACKEND_CMSIS_FEATURES 0U
#endif
#if defined(INFR_WITH_CMSIS_NN)
#define INFR_BACKEND_CMSIS_PLATFORM INFR_BACKEND_PLATFORM_ARM
#else
#define INFR_BACKEND_CMSIS_PLATFORM 0U
#endif
#if defined(INFR_WITH_XNNPACK)
#define INFR_BACKEND_XNNPACK_FEATURES                                                                                  \
    (INFR_BACKEND_FEATURE_F32 | INFR_BACKEND_FEATURE_INT8 | INFR_BACKEND_FEATURE_THREADS)
#define INFR_BACKEND_XNNPACK_PLATFORM INFR_BACKEND_TARGET_PLATFORM
#else
#define INFR_BACKEND_XNNPACK_FEATURES 0U
#define INFR_BACKEND_XNNPACK_PLATFORM 0U
#endif

static const infr_backend_descriptor kDescriptors[] = {
    {.struct_size = (uint32_t)sizeof(infr_backend_descriptor),
     .version = INFR_BACKEND_DESCRIPTOR_VERSION,
     .name = "scalar",
     .tier = INFR_TIER_SCALAR,
     .platform_mask = INFR_BACKEND_TARGET_PLATFORM,
     .feature_flags = INFR_BACKEND_FEATURE_DETERMINISTIC,
     .handle_bytes = 0U,
     .handle_alignment = 1U,
     .scratch_alignment = 1U,
     .deterministic = 1U,
     .uses_threads = 0U,
     .baremetal_ok = 1U,
     .reserved = 0U,
     .query = tier_query,
     .prepare = NULL,
     .run = NULL,
     .release = NULL},
#if defined(__SSE2__) || defined(_M_X64)
    {.struct_size = (uint32_t)sizeof(infr_backend_descriptor),
     .version = INFR_BACKEND_DESCRIPTOR_VERSION,
     .name = "x86",
     .tier = INFR_TIER_X86,
     .platform_mask = INFR_BACKEND_PLATFORM_X86,
     .feature_flags = INFR_BACKEND_FEATURE_X86_SIMD | INFR_BACKEND_FEATURE_DETERMINISTIC,
     .handle_bytes = 0U,
     .handle_alignment = 1U,
     .scratch_alignment = 1U,
     .deterministic = 1U,
     .uses_threads = 0U,
     .baremetal_ok = 1U,
     .reserved = 0U,
     .query = tier_query,
     .prepare = NULL,
     .run = NULL,
     .release = NULL},
#endif
#if defined(__ARM_NEON)
    {.struct_size = (uint32_t)sizeof(infr_backend_descriptor),
     .version = INFR_BACKEND_DESCRIPTOR_VERSION,
     .name = "arm_neon",
     .tier = INFR_TIER_ARM_NEON,
     .platform_mask = INFR_BACKEND_PLATFORM_ARM,
     .feature_flags = INFR_BACKEND_FEATURE_NEON | INFR_BACKEND_FEATURE_DETERMINISTIC,
     .handle_bytes = 0U,
     .handle_alignment = 1U,
     .scratch_alignment = 1U,
     .deterministic = 1U,
     .uses_threads = 0U,
     .baremetal_ok = 1U,
     .reserved = 0U,
     .query = tier_query,
     .prepare = NULL,
     .run = NULL,
     .release = NULL},
#endif
#if defined(__ARM_FEATURE_DSP) || defined(__ARM_FEATURE_SIMD32)
    {.struct_size = (uint32_t)sizeof(infr_backend_descriptor),
     .version = INFR_BACKEND_DESCRIPTOR_VERSION,
     .name = "arm_m",
     .tier = INFR_TIER_ARM_M,
     .platform_mask = INFR_BACKEND_PLATFORM_ARM,
     .feature_flags = INFR_BACKEND_FEATURE_DSP | INFR_BACKEND_FEATURE_DETERMINISTIC,
     .handle_bytes = 0U,
     .handle_alignment = 1U,
     .scratch_alignment = 1U,
     .deterministic = 1U,
     .uses_threads = 0U,
     .baremetal_ok = 1U,
     .reserved = 0U,
     .query = tier_query,
     .prepare = NULL,
     .run = NULL,
     .release = NULL},
#endif
#if defined(__riscv_vector)
    {.struct_size = (uint32_t)sizeof(infr_backend_descriptor),
     .version = INFR_BACKEND_DESCRIPTOR_VERSION,
     .name = "rvv",
     .tier = INFR_TIER_RVV,
     .platform_mask = INFR_BACKEND_PLATFORM_RISCV,
     .feature_flags = INFR_BACKEND_FEATURE_RVV | INFR_BACKEND_FEATURE_DETERMINISTIC,
     .handle_bytes = 0U,
     .handle_alignment = 1U,
     .scratch_alignment = 1U,
     .deterministic = 1U,
     .uses_threads = 0U,
     .baremetal_ok = 1U,
     .reserved = 0U,
     .query = tier_query,
     .prepare = NULL,
     .run = NULL,
     .release = NULL},
#endif
    {.struct_size = (uint32_t)sizeof(infr_backend_descriptor),
     .version = INFR_BACKEND_DESCRIPTOR_VERSION,
     .name = "cmsis_nn",
     .tier = INFR_TIER_VENDOR,
     .platform_mask = INFR_BACKEND_CMSIS_PLATFORM,
     .feature_flags = INFR_BACKEND_CMSIS_FEATURES,
     .handle_bytes = 0U,
     .handle_alignment = 1U,
     .scratch_alignment = 8U,
     .deterministic = 1U,
     .uses_threads = 0U,
     .baremetal_ok = 1U,
     .reserved = 0U,
     .query = cmsis_query,
     .prepare = NULL,
     .run = NULL,
     .release = NULL},
    {.struct_size = (uint32_t)sizeof(infr_backend_descriptor),
     .version = INFR_BACKEND_DESCRIPTOR_VERSION,
     .name = "xnnpack",
     .tier = INFR_TIER_VENDOR,
     .platform_mask = INFR_BACKEND_XNNPACK_PLATFORM,
     .feature_flags = INFR_BACKEND_XNNPACK_FEATURES,
     .handle_bytes = 0U,
     .handle_alignment = 1U,
     .scratch_alignment = 8U,
     .deterministic = 0U,
     .uses_threads = 1U,
     .baremetal_ok = 0U,
     .reserved = 0U,
     .query = xnnpack_query,
     .prepare = NULL,
     .run = NULL,
     .release = NULL},
};

#define INFR_BACKEND_DESCRIPTOR_COUNT (sizeof(kDescriptors) / sizeof(kDescriptors[0]))

uint32_t infr_backend_descriptor_count(void) { return (uint32_t)INFR_BACKEND_DESCRIPTOR_COUNT; }

const infr_backend_descriptor *infr_backend_descriptor_at(uint32_t index) {
    if (index >= (uint32_t)INFR_BACKEND_DESCRIPTOR_COUNT) {
        return NULL;
    }
    return &kDescriptors[index];
}

const infr_backend_descriptor *infr_backend_descriptor_find(const char *name) {
    if (name == NULL) {
        return NULL;
    }
    for (uint32_t i = 0U; i < (uint32_t)INFR_BACKEND_DESCRIPTOR_COUNT; ++i) {
        if (strcmp(kDescriptors[i].name, name) == 0) {
            return &kDescriptors[i];
        }
    }
    return NULL;
}

infr_status infr_backend_descriptor_query(const infr_backend_descriptor *backend, const infr_backend_query *query) {
    if (backend == NULL || query == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (backend->struct_size < (uint32_t)sizeof(infr_backend_descriptor) ||
        backend->version != INFR_BACKEND_DESCRIPTOR_VERSION || backend->query == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (query->struct_size != 0U && query->struct_size < (uint32_t)sizeof(infr_backend_query)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (query->op == NULL || query->op[0] == '\0') {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (query->shape != NULL && query->shape->rank > INFR_TENSOR_MAX_RANK) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (query->layout != INFR_BACKEND_LAYOUT_ANY && query->layout != INFR_BACKEND_LAYOUT_NHWC &&
        query->layout != INFR_BACKEND_LAYOUT_ROW_MAJOR) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return backend->query(backend, query);
}

infr_status infr_backend_platform_query(infr_backend_platform_info *out) {
    if (out == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (out->struct_size != 0U && out->struct_size < (uint32_t)sizeof(infr_backend_platform_info)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out->struct_size = (uint32_t)sizeof(infr_backend_platform_info);
    out->version = INFR_BACKEND_DESCRIPTOR_VERSION;
    out->platform_mask = INFR_BACKEND_TARGET_PLATFORM;
    out->feature_flags =
        INFR_BACKEND_HOST_DSP | INFR_BACKEND_HOST_NEON | INFR_BACKEND_HOST_RVV | INFR_BACKEND_HOST_X86_SIMD;
    out->vlen_bits = rvv_runtime_vlen_bits();
    out->backend_count = (uint32_t)INFR_BACKEND_DESCRIPTOR_COUNT;
    return INFR_OK;
}
