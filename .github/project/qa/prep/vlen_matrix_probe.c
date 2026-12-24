/* C-04 VLEN matrix probe: run every RVV done cell against its scalar reference at the
 * QEMU VLEN selected on the command line, and read the runtime platform VLEN query.
 *
 * Usage: vlen_matrix_probe <expected-vlen-bits>
 * Prints `VLEN_MATRIX_OK vlen=<bits> platform_vlen=<bits> cells=32` on success.
 *
 * C-04 VLEN 矩阵探针：在命令行选定的 QEMU VLEN 下，把 RVV 档每个 done 格与 scalar
 * 参考对拍，并读取运行期平台 VLEN 查询；成功打印 VLEN_MATRIX_OK。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <infinfer/infinfer.h>
#include <infinfer/runtime/backend.h>

#define N 257U

static float f_a[N];
static float f_b[N];
static float f_pos[N];
static float f_want[N];
static float f_got[N];
static int8_t i_a[N * 2U];
static int8_t i_b[N * 2U];
static int8_t i_want[N];
static int8_t i_got[N];
static int16_t s_a[N];
static int16_t s_b[N];
static int32_t i32_want[4];
static int32_t i32_got[4];
static uint16_t h_a[N];
static uint16_t h_b[N];
static uint16_t h_want[N];
static uint16_t h_got[N];
static uint16_t h_alpha;

static infr_quant per_tensor(float scale, int32_t zero_point) {
    infr_quant quant;
    memset(&quant, 0, sizeof(quant));
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = scale;
    quant.zero_point = zero_point;
    quant.channel_count = 1U;
    return quant;
}

static void fill_arrays(void) {
    for (uint32_t i = 0U; i < N; ++i) {
        f_a[i] = (float)((int)((i * 37U) % 2001U) - 1000) / 160.0F;
        f_b[i] = (float)((int)((i * 53U) % 1801U) - 900) / 170.0F;
        if (f_b[i] == 0.0F) {
            f_b[i] = 0.25F;
        }
        f_pos[i] = fabsf(f_a[i]) + 0.125F;
        i_a[i] = (int8_t)((int)((i * 37U) % 251U) - 125);
        i_b[i] = (int8_t)((int)((i * 53U) % 251U) - 125);
        s_a[i] = (int16_t)((int)((i * 37U) % 2001U) - 1000);
        s_b[i] = (int16_t)((int)((i * 53U) % 1999U) - 999);
    }
    i_a[0] = INT8_MIN;
    i_a[1] = -1;
    i_a[2] = 0;
    i_a[3] = INT8_MAX;
    for (uint32_t i = 0U; i < N; ++i) {
        h_a[i] = infr_f16_from_f32(f_a[i]);
        h_b[i] = infr_f16_from_f32(f_b[i]);
    }
    h_alpha = infr_f16_from_f32(0.125F);
}

static int pair(const char *name, infr_dtype dtype, infr_quant_kind quant,
                const infr_kernel_desc **scalar, const infr_kernel_desc **rvv) {
    *scalar = infr_kernel_find(name, dtype, quant, INFR_TIER_SCALAR);
    *rvv = infr_kernel_find(name, dtype, quant, INFR_TIER_RVV);
    if (*scalar == NULL || *rvv == NULL) {
        printf("VLEN_MATRIX_FAIL missing %s dtype=%d quant=%d scalar=%d rvv=%d\n", name, (int)dtype,
               (int)quant, *scalar != NULL, *rvv != NULL);
        return 1;
    }
    return 0;
}

static int compare_f32(const char *label, const float *want, const float *got, uint32_t count, int exact,
                       float rel, float abs) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (exact) {
            uint32_t a = 0U, b = 0U;
            memcpy(&a, &want[i], sizeof(a));
            memcpy(&b, &got[i], sizeof(b));
            if (a != b) {
                printf("VLEN_MATRIX_FAIL %s element=%u want=0x%08x got=0x%08x\n", label, i, a, b);
                return 1;
            }
        } else {
            const double diff = fabs((double)got[i] - (double)want[i]);
            const double limit = (double)abs + (double)rel * fabs((double)want[i]);
            if (!(diff <= limit)) {
                printf("VLEN_MATRIX_FAIL %s element=%u want=%.9g got=%.9g diff=%.9g\n", label, i,
                       (double)want[i], (double)got[i], diff);
                return 1;
            }
        }
    }
    return 0;
}

static int unary_f32(const char *name, const float *src, int exact, float rel, float abs) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_F32, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    memset(f_want, 0, sizeof(f_want));
    memset(f_got, 0, sizeof(f_got));
    const void *inputs[1] = {src};
    void *want_out[1] = {f_want};
    void *got_out[1] = {f_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s\n", name);
        return 1;
    }
    return compare_f32(name, f_want, f_got, N, exact, rel, abs);
}

static int binary_f32(const char *name, int exact, float rel, float abs) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_F32, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    memset(f_want, 0, sizeof(f_want));
    memset(f_got, 0, sizeof(f_got));
    const void *inputs[2] = {f_a, f_b};
    void *want_out[1] = {f_want};
    void *got_out[1] = {f_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s\n", name);
        return 1;
    }
    return compare_f32(name, f_want, f_got, N, exact, rel, abs);
}

static int scalar_arg_f32(const char *name, float arg) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_F32, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    memset(f_want, 0, sizeof(f_want));
    memset(f_got, 0, sizeof(f_got));
    const void *inputs[2] = {f_a, &arg};
    void *want_out[1] = {f_want};
    void *got_out[1] = {f_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s\n", name);
        return 1;
    }
    return compare_f32(name, f_want, f_got, N, 1, 0.0F, 0.0F);
}

static int compare_f16(const char *label, const uint16_t *want, const uint16_t *got, uint32_t count, int exact) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (exact) {
            if (want[i] != got[i]) {
                printf("VLEN_MATRIX_FAIL %s element=%u want=0x%04x got=0x%04x\n", label, i, want[i], got[i]);
                return 1;
            }
        } else {
            const double w = (double)infr_f16_to_f32(want[i]);
            const double g = (double)infr_f16_to_f32(got[i]);
            const double diff = fabs(g - w);
            if (!(diff <= 0.02 + 0.02 * fabs(w))) {
                printf("VLEN_MATRIX_FAIL %s element=%u want=%.9g got=%.9g\n", label, i, w, g);
                return 1;
            }
        }
    }
    return 0;
}

static int f16_unary(const char *name, int exact) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_F16, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    const void *inputs[1] = {h_a};
    void *want_out[1] = {h_want};
    void *got_out[1] = {h_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s/f16\n", name);
        return 1;
    }
    return compare_f16(name, h_want, h_got, N, exact);
}

static int f16_binary(const char *name, int exact) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_F16, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    const void *inputs[2] = {h_a, h_b};
    void *want_out[1] = {h_want};
    void *got_out[1] = {h_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s/f16\n", name);
        return 1;
    }
    return compare_f16(name, h_want, h_got, N, exact);
}

static int f16_param(const char *name, int exact) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_F16, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    const void *inputs[2] = {h_a, &h_alpha};
    void *want_out[1] = {h_want};
    void *got_out[1] = {h_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s/f16\n", name);
        return 1;
    }
    return compare_f16(name, h_want, h_got, N, exact);
}

static int f16_reduce(const char *name, int exact) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_F16, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    const void *inputs[1] = {h_a};
    void *want_out[1] = {h_want};
    void *got_out[1] = {h_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s/f16\n", name);
        return 1;
    }
    return compare_f16(name, h_want, h_got, 1U, exact);
}

static int f16_fc(void) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair("fc", INFR_DTYPE_F16, INFR_QUANT_NONE, &s, &r) != 0) {
        return 1;
    }
    const void *inputs[2] = {h_a, h_b};
    void *want_out[1] = {h_want};
    void *got_out[1] = {h_got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call fc/f16\n");
        return 1;
    }
    return compare_f16("fc/f16", h_want, h_got, 1U, 0);
}

static int int8_binary_quant(const char *name) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &s, &r) != 0) {
        return 1;
    }
    infr_quant quant = per_tensor(1.0F, 5);
    const void *inputs[2] = {i_a, i_b};
    void *want_out[1] = {i_want};
    void *got_out[1] = {i_got};
    if (s->fn(inputs, want_out, N, &quant) != INFR_OK || r->fn(inputs, got_out, N, &quant) != INFR_OK ||
        memcmp(i_want, i_got, N) != 0) {
        printf("VLEN_MATRIX_FAIL %s/i8\n", name);
        return 1;
    }
    return 0;
}

static int reduction(const char *name, infr_dtype dtype, infr_quant_kind quant, int is_f32, int exact, float rel,
                     float abs) {
    const infr_kernel_desc *s;
    const infr_kernel_desc *r;
    if (pair(name, dtype, quant, &s, &r) != 0) {
        return 1;
    }
    if (is_f32) {
        float want = 0.0F, got = 0.0F;
        const void *inputs[1] = {f_a};
        void *want_out[1] = {&want};
        void *got_out[1] = {&got};
        if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
            printf("VLEN_MATRIX_FAIL call %s\n", name);
            return 1;
        }
        return compare_f32(name, &want, &got, 1U, exact, rel, abs);
    }
    int8_t want = 0, got = 0;
    const void *inputs[1] = {i_a};
    void *want_out[1] = {&want};
    void *got_out[1] = {&got};
    if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL call %s\n", name);
        return 1;
    }
    if (want != got) {
        printf("VLEN_MATRIX_FAIL %s want=%d got=%d\n", name, (int)want, (int)got);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <expected-vlen-bits>\n", argv[0]);
        return 2;
    }
    const uint32_t expected_vlen = (uint32_t)strtoul(argv[1], NULL, 10);
    infr_backend_platform_info info;
    memset(&info, 0, sizeof(info));
    if (infr_backend_platform_query(&info) != INFR_OK) {
        printf("VLEN_MATRIX_FAIL platform query\n");
        return 1;
    }
    if (info.vlen_bits != expected_vlen) {
        printf("VLEN_MATRIX_FAIL platform vlen=%u expected=%u\n", info.vlen_bits, expected_vlen);
        return 1;
    }
    if (infr_kernel_init() != INFR_OK) {
        printf("VLEN_MATRIX_FAIL kernel init\n");
        return 1;
    }
    fill_arrays();

    /* Four elementwise fp32 rows must be bitwise; exp/tanh carry the declared float window. */
    if (binary_f32("add", 1, 0.0F, 0.0F) || binary_f32("sub", 1, 0.0F, 0.0F) ||
        binary_f32("mul", 1, 0.0F, 0.0F) || binary_f32("div", 1, 0.0F, 0.0F) ||
        binary_f32("maximum", 1, 0.0F, 0.0F) || binary_f32("minimum", 1, 0.0F, 0.0F) ||
        unary_f32("relu", f_a, 1, 0.0F, 0.0F) || unary_f32("exp", f_a, 0, 1e-6F, 1e-7F) ||
        unary_f32("tanh", f_a, 0, 0.0F, 2e-7F) || unary_f32("rsqrt", f_pos, 1, 0.0F, 0.0F)) {
        return 1;
    }
    if (scalar_arg_f32("scale", -1.25F) || scalar_arg_f32("shift", 0.75F) ||
        scalar_arg_f32("leaky_relu", 0.125F)) {
        return 1;
    }
    if (reduction("sum", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 0, 1e-5F, 1e-3F) ||
        reduction("max", INFR_DTYPE_F32, INFR_QUANT_NONE, 1, 1, 0.0F, 0.0F)) {
        return 1;
    }
    /* fc fp32 compares one reduction output within the parity window. */
    {
        const infr_kernel_desc *s;
        const infr_kernel_desc *r;
        if (pair("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, &s, &r) != 0) {
            return 1;
        }
        float want = 0.0F, got = 0.0F;
        const void *inputs[2] = {f_a, f_b};
        void *want_out[1] = {&want};
        void *got_out[1] = {&got};
        if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
            printf("VLEN_MATRIX_FAIL call fc/fp32\n");
            return 1;
        }
        if (compare_f32("fc/fp32", &want, &got, 1U, 0, 1e-5F, 1e-3F) != 0) {
            return 1;
        }
    }
    if (reduction("max", INFR_DTYPE_I8, INFR_QUANT_NONE, 0, 1, 0.0F, 0.0F)) {
        return 1;
    }
    /* int8 relu is exact. */
    {
        const infr_kernel_desc *s;
        const infr_kernel_desc *r;
        if (pair("relu", INFR_DTYPE_I8, INFR_QUANT_NONE, &s, &r) != 0) {
            return 1;
        }
        memset(i_want, 0, sizeof(i_want));
        memset(i_got, 0, sizeof(i_got));
        const void *inputs[1] = {i_a};
        void *want_out[1] = {i_want};
        void *got_out[1] = {i_got};
        if (s->fn(inputs, want_out, N, NULL) != INFR_OK || r->fn(inputs, got_out, N, NULL) != INFR_OK) {
            printf("VLEN_MATRIX_FAIL call relu/i8\n");
            return 1;
        }
        if (memcmp(i_want, i_got, N) != 0) {
            printf("VLEN_MATRIX_FAIL relu/i8\n");
            return 1;
        }
    }
    /* dot int8 and fc int8/int16 exact. */
    {
        const infr_kernel_desc *s;
        const infr_kernel_desc *r;
        infr_quant quant = per_tensor(1.0F, 0);
        quant.requant_multiplier = 1.0F;
        if (pair("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &s, &r) != 0) {
            return 1;
        }
        int32_t want = 0, got = 0;
        const void *inputs[2] = {i_a, i_b};
        void *want_out[1] = {&want};
        void *got_out[1] = {&got};
        if (s->fn(inputs, want_out, N, &quant) != INFR_OK || r->fn(inputs, got_out, N, &quant) != INFR_OK ||
            want != got) {
            printf("VLEN_MATRIX_FAIL dot/i8\n");
            return 1;
        }
        if (pair("fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &s, &r) != 0) {
            return 1;
        }
        int8_t w8 = 0, g8 = 0;
        void *w8_out[1] = {&w8};
        void *g8_out[1] = {&g8};
        if (s->fn(inputs, w8_out, N, &quant) != INFR_OK || r->fn(inputs, g8_out, N, &quant) != INFR_OK || w8 != g8) {
            printf("VLEN_MATRIX_FAIL fc/i8\n");
            return 1;
        }
        if (pair("fc", INFR_DTYPE_I16, INFR_QUANT_PER_TENSOR, &s, &r) != 0) {
            return 1;
        }
        int16_t w16 = 0, g16 = 0;
        const void *inputs16[2] = {s_a, s_b};
        void *w16_out[1] = {&w16};
        void *g16_out[1] = {&g16};
        if (s->fn(inputs16, w16_out, N, &quant) != INFR_OK || r->fn(inputs16, g16_out, N, &quant) != INFR_OK ||
            w16 != g16) {
            printf("VLEN_MATRIX_FAIL fc/i16\n");
            return 1;
        }
    }
    /* quantize/dequantize exact. */
    {
        const infr_kernel_desc *s;
        const infr_kernel_desc *r;
        const infr_quant quant = per_tensor(0.5F, -128);
        if (pair("quantize", INFR_DTYPE_F32, INFR_QUANT_PER_TENSOR, &s, &r) != 0) {
            return 1;
        }
        memset(i_want, 0, sizeof(i_want));
        memset(i_got, 0, sizeof(i_got));
        const void *q_in[1] = {f_a};
        void *q_want[1] = {i_want};
        void *q_got[1] = {i_got};
        if (s->fn(q_in, q_want, N, &quant) != INFR_OK || r->fn(q_in, q_got, N, &quant) != INFR_OK ||
            memcmp(i_want, i_got, N) != 0) {
            printf("VLEN_MATRIX_FAIL quantize\n");
            return 1;
        }
        if (pair("dequantize", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &s, &r) != 0) {
            return 1;
        }
        const void *d_in[1] = {i_a};
        void *d_want[1] = {f_want};
        void *d_got[1] = {f_got};
        if (s->fn(d_in, d_want, N, &quant) != INFR_OK || r->fn(d_in, d_got, N, &quant) != INFR_OK ||
            compare_f32("dequantize", f_want, f_got, N, 1, 0.0F, 0.0F) != 0) {
            return 1;
        }
    }
    if (f16_unary("relu", 1) || f16_binary("add", 1) || f16_binary("mul", 1) ||
        f16_param("scale", 1) || f16_reduce("max", 1) || f16_reduce("sum", 0) || f16_fc() ||
        int8_binary_quant("add") || int8_binary_quant("sub")) {
        return 1;
    }
    printf("VLEN_MATRIX_OK vlen=%u platform_vlen=%u cells=32\n", expected_vlen, info.vlen_bits);
    return 0;
}
