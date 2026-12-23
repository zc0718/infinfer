// A2.5 / C-05 experiment: runtime-dtype branch vs `if constexpr` template vs split per-dtype bodies.
//
// This is a heavy measurement harness, not a product path. It prints a deterministic checksum and
// an optional host wall time; the Python driver turns the same binary into ARM/QEMU instruction
// counts (net of startup), code size and compile-time rows. No number from this file is an L4/L5
// performance claim: QEMU counts and host seconds are engineering notes.
//
// A2.5 / C-05 实验：运行期 dtype 分支 vs `if constexpr` 模板 vs 手写按 dtype 拆分的函数体。
// 这是重测量夹具，不是产品路径。它打印确定性校验和与可选宿主墙钟；Python 驱动用同一源
// 生成 ARM/QEMU 净指令数、代码尺寸与编译时间行。这里没有任何数字是 L4/L5 性能声明。

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef VARIANT
#define VARIANT 1
#endif

enum { DTYPE_F32 = 0, DTYPE_I8 = 1 };
enum { WORK_ADD = 0, WORK_FC = 1, WORK_CONV = 2 };

enum {
    ADD_N = 4096,
    FC_ROWS = 16,
    FC_TERMS = 64,
    CONV_H = 4,
    CONV_W = 4,
    CONV_IN_C = 4,
    CONV_OUT_C = 4,
    CONV_K = 3
};

static float g_add_a[ADD_N];
static float g_add_b[ADD_N];
static float g_add_out[ADD_N];
static int8_t g_add_i8_a[ADD_N];
static int8_t g_add_i8_b[ADD_N];
static int8_t g_add_i8_out[ADD_N];

static float g_fc_x[FC_TERMS];
static float g_fc_w[FC_ROWS * FC_TERMS];
static float g_fc_y[FC_ROWS];
static int8_t g_fc_i8_x[FC_TERMS];
static int8_t g_fc_i8_w[FC_ROWS * FC_TERMS];
static int32_t g_fc_i8_y[FC_ROWS];

static float g_conv_x[CONV_H * CONV_W * CONV_IN_C];
static float g_conv_w[CONV_OUT_C * CONV_K * CONV_K * CONV_IN_C];
static float g_conv_y[CONV_H * CONV_W * CONV_OUT_C];
static int8_t g_conv_i8_x[CONV_H * CONV_W * CONV_IN_C];
static int8_t g_conv_i8_w[CONV_OUT_C * CONV_K * CONV_K * CONV_IN_C];
static int32_t g_conv_i8_y[CONV_H * CONV_W * CONV_OUT_C];

static uint32_t float_bits(float value) {
    uint32_t bits = 0U;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static void initialize(void) {
    for (unsigned i = 0; i < ADD_N; ++i) {
        g_add_a[i] = (float)((int)(i % 17U) - 8) * 0.25F;
        g_add_b[i] = (float)((int)(i % 11U) - 5) * 0.5F;
        g_add_i8_a[i] = (int8_t)((int)(i % 31U) - 15);
        g_add_i8_b[i] = (int8_t)((int)(i % 23U) - 11);
    }
    for (unsigned i = 0; i < FC_TERMS; ++i) {
        g_fc_x[i] = (float)((int)(i % 13U) - 6) * 0.125F;
        g_fc_i8_x[i] = (int8_t)((int)(i % 19U) - 9);
    }
    for (unsigned i = 0; i < FC_ROWS * FC_TERMS; ++i) {
        g_fc_w[i] = (float)((int)(i % 7U) - 3) * 0.25F;
        g_fc_i8_w[i] = (int8_t)((int)(i % 11U) - 5);
    }
    for (unsigned i = 0; i < CONV_H * CONV_W * CONV_IN_C; ++i) {
        g_conv_x[i] = (float)((int)(i % 9U) - 4) * 0.125F;
        g_conv_i8_x[i] = (int8_t)((int)(i % 13U) - 6);
    }
    for (unsigned i = 0; i < CONV_OUT_C * CONV_K * CONV_K * CONV_IN_C; ++i) {
        g_conv_w[i] = (float)((int)(i % 5U) - 2) * 0.25F;
        g_conv_i8_w[i] = (int8_t)((int)(i % 7U) - 3);
    }
}

template <int D>
__attribute__((noinline)) static uint32_t add_typed(int reps) {
    uint64_t checksum = 0U;
    for (int r = 0; r < reps; ++r) {
        for (unsigned i = 0; i < ADD_N; ++i) {
            if constexpr (D == DTYPE_F32) {
                g_add_out[i] = g_add_a[i] + g_add_b[i];
            } else {
                g_add_i8_out[i] = (int8_t)(g_add_i8_a[i] + g_add_i8_b[i]);
            }
        }
        if constexpr (D == DTYPE_F32) {
            checksum += float_bits(g_add_out[r % ADD_N]);
        } else {
            checksum += (uint8_t)g_add_i8_out[r % ADD_N];
        }
    }
    return (uint32_t)checksum;
}

template <int D>
__attribute__((noinline)) static uint32_t fc_typed(int reps) {
    uint64_t checksum = 0U;
    for (int r = 0; r < reps; ++r) {
        for (unsigned row = 0; row < FC_ROWS; ++row) {
            if constexpr (D == DTYPE_F32) {
                float sum = 0.0F;
                for (unsigned k = 0; k < FC_TERMS; ++k) {
                    sum += g_fc_x[k] * g_fc_w[row * FC_TERMS + k];
                }
                g_fc_y[row] = sum;
            } else {
                int32_t sum = 0;
                for (unsigned k = 0; k < FC_TERMS; ++k) {
                    sum += (int32_t)g_fc_i8_x[k] * (int32_t)g_fc_i8_w[row * FC_TERMS + k];
                }
                g_fc_i8_y[row] = sum;
            }
        }
        if constexpr (D == DTYPE_F32) {
            checksum += float_bits(g_fc_y[r % FC_ROWS]);
        } else {
            checksum += (uint32_t)g_fc_i8_y[r % FC_ROWS];
        }
    }
    return (uint32_t)checksum;
}

template <int D>
__attribute__((noinline)) static uint32_t conv_typed(int reps) {
    uint64_t checksum = 0U;
    for (int r = 0; r < reps; ++r) {
        for (unsigned oh = 0; oh < CONV_H; ++oh) {
            for (unsigned ow = 0; ow < CONV_W; ++ow) {
                for (unsigned oc = 0; oc < CONV_OUT_C; ++oc) {
                    if constexpr (D == DTYPE_F32) {
                        float sum = 0.0F;
                        for (unsigned ic = 0; ic < CONV_IN_C; ++ic) {
                            for (unsigned kh = 0; kh < CONV_K; ++kh) {
                                for (unsigned kw = 0; kw < CONV_K; ++kw) {
                                    const unsigned ih = oh + kh - 1U;
                                    const unsigned iw = ow + kw - 1U;
                                    if (ih < CONV_H && iw < CONV_W) {
                                        const unsigned wi =
                                            (((oc * CONV_K + kh) * CONV_K + kw) * CONV_IN_C) + ic;
                                        const unsigned xi = (ih * CONV_W + iw) * CONV_IN_C + ic;
                                        sum += g_conv_x[xi] * g_conv_w[wi];
                                    }
                                }
                            }
                        }
                        g_conv_y[(oh * CONV_W + ow) * CONV_OUT_C + oc] = sum;
                    } else {
                        int32_t sum = 0;
                        for (unsigned ic = 0; ic < CONV_IN_C; ++ic) {
                            for (unsigned kh = 0; kh < CONV_K; ++kh) {
                                for (unsigned kw = 0; kw < CONV_K; ++kw) {
                                    const unsigned ih = oh + kh - 1U;
                                    const unsigned iw = ow + kw - 1U;
                                    if (ih < CONV_H && iw < CONV_W) {
                                        const unsigned wi =
                                            (((oc * CONV_K + kh) * CONV_K + kw) * CONV_IN_C) + ic;
                                        const unsigned xi = (ih * CONV_W + iw) * CONV_IN_C + ic;
                                        sum += (int32_t)g_conv_i8_x[xi] * (int32_t)g_conv_i8_w[wi];
                                    }
                                }
                            }
                        }
                        g_conv_i8_y[(oh * CONV_W + ow) * CONV_OUT_C + oc] = sum;
                    }
                }
            }
        }
        if constexpr (D == DTYPE_F32) {
            checksum += float_bits(g_conv_y[r % (CONV_H * CONV_W * CONV_OUT_C)]);
        } else {
            checksum += (uint32_t)g_conv_i8_y[r % (CONV_H * CONV_W * CONV_OUT_C)];
        }
    }
    return (uint32_t)checksum;
}

#if VARIANT == 1
/* Generic runtime branch: one body handles both dtypes and tests `dtype` inside the hot loop. */
static uint32_t run_workload(int work, int dtype, int reps) {
    uint64_t checksum = 0U;
    for (int r = 0; r < reps; ++r) {
        if (work == WORK_ADD) {
            for (unsigned i = 0; i < ADD_N; ++i) {
                if (dtype == DTYPE_F32) {
                    g_add_out[i] = g_add_a[i] + g_add_b[i];
                } else {
                    g_add_i8_out[i] = (int8_t)(g_add_i8_a[i] + g_add_i8_b[i]);
                }
            }
            checksum += dtype == DTYPE_F32 ? float_bits(g_add_out[r % ADD_N])
                                           : (uint32_t)(uint8_t)g_add_i8_out[r % ADD_N];
        } else if (work == WORK_FC) {
            for (unsigned row = 0; row < FC_ROWS; ++row) {
                if (dtype == DTYPE_F32) {
                    float sum = 0.0F;
                    for (unsigned k = 0; k < FC_TERMS; ++k) {
                        sum += g_fc_x[k] * g_fc_w[row * FC_TERMS + k];
                    }
                    g_fc_y[row] = sum;
                } else {
                    int32_t sum = 0;
                    for (unsigned k = 0; k < FC_TERMS; ++k) {
                        sum += (int32_t)g_fc_i8_x[k] * (int32_t)g_fc_i8_w[row * FC_TERMS + k];
                    }
                    g_fc_i8_y[row] = sum;
                }
            }
            checksum += dtype == DTYPE_F32 ? float_bits(g_fc_y[r % FC_ROWS])
                                           : (uint32_t)g_fc_i8_y[r % FC_ROWS];
        } else {
            for (unsigned oh = 0; oh < CONV_H; ++oh) {
                for (unsigned ow = 0; ow < CONV_W; ++ow) {
                    for (unsigned oc = 0; oc < CONV_OUT_C; ++oc) {
                        if (dtype == DTYPE_F32) {
                            float sum = 0.0F;
                            for (unsigned ic = 0; ic < CONV_IN_C; ++ic) {
                                for (unsigned kh = 0; kh < CONV_K; ++kh) {
                                    for (unsigned kw = 0; kw < CONV_K; ++kw) {
                                        const unsigned ih = oh + kh - 1U;
                                        const unsigned iw = ow + kw - 1U;
                                        if (ih < CONV_H && iw < CONV_W) {
                                            const unsigned wi =
                                                (((oc * CONV_K + kh) * CONV_K + kw) * CONV_IN_C) + ic;
                                            const unsigned xi = (ih * CONV_W + iw) * CONV_IN_C + ic;
                                            sum += g_conv_x[xi] * g_conv_w[wi];
                                        }
                                    }
                                }
                            }
                            g_conv_y[(oh * CONV_W + ow) * CONV_OUT_C + oc] = sum;
                        } else {
                            int32_t sum = 0;
                            for (unsigned ic = 0; ic < CONV_IN_C; ++ic) {
                                for (unsigned kh = 0; kh < CONV_K; ++kh) {
                                    for (unsigned kw = 0; kw < CONV_K; ++kw) {
                                        const unsigned ih = oh + kh - 1U;
                                        const unsigned iw = ow + kw - 1U;
                                        if (ih < CONV_H && iw < CONV_W) {
                                            const unsigned wi =
                                                (((oc * CONV_K + kh) * CONV_K + kw) * CONV_IN_C) + ic;
                                            const unsigned xi = (ih * CONV_W + iw) * CONV_IN_C + ic;
                                            sum += (int32_t)g_conv_i8_x[xi] * (int32_t)g_conv_i8_w[wi];
                                        }
                                    }
                                }
                            }
                            g_conv_i8_y[(oh * CONV_W + ow) * CONV_OUT_C + oc] = sum;
                        }
                    }
                }
            }
            checksum += dtype == DTYPE_F32
                            ? float_bits(g_conv_y[r % (CONV_H * CONV_W * CONV_OUT_C)])
                            : (uint32_t)g_conv_i8_y[r % (CONV_H * CONV_W * CONV_OUT_C)];
        }
    }
    return (uint32_t)checksum;
}
#elif VARIANT == 2
/* if constexpr: outer switch selects a template instance, loop body has no runtime dtype branch. */
static uint32_t run_workload(int work, int dtype, int reps) {
    if (dtype == DTYPE_F32) {
        if (work == WORK_ADD) {
            return add_typed<DTYPE_F32>(reps);
        }
        if (work == WORK_FC) {
            return fc_typed<DTYPE_F32>(reps);
        }
        return conv_typed<DTYPE_F32>(reps);
    }
    if (work == WORK_ADD) {
        return add_typed<DTYPE_I8>(reps);
    }
    if (work == WORK_FC) {
        return fc_typed<DTYPE_I8>(reps);
    }
    return conv_typed<DTYPE_I8>(reps);
}
#else
/* Split: the shipped architecture, two hand-separated bodies selected once outside the loop. */
static uint32_t add_f32(int reps) {
    return add_typed<DTYPE_F32>(reps);
}
static uint32_t add_i8(int reps) {
    return add_typed<DTYPE_I8>(reps);
}
static uint32_t fc_f32(int reps) {
    return fc_typed<DTYPE_F32>(reps);
}
static uint32_t fc_i8(int reps) {
    return fc_typed<DTYPE_I8>(reps);
}
static uint32_t conv_f32(int reps) {
    return conv_typed<DTYPE_F32>(reps);
}
static uint32_t conv_i8(int reps) {
    return conv_typed<DTYPE_I8>(reps);
}
static uint32_t run_workload(int work, int dtype, int reps) {
    if (work == WORK_ADD) {
        return dtype == DTYPE_F32 ? add_f32(reps) : add_i8(reps);
    }
    if (work == WORK_FC) {
        return dtype == DTYPE_F32 ? fc_f32(reps) : fc_i8(reps);
    }
    return dtype == DTYPE_F32 ? conv_f32(reps) : conv_i8(reps);
}
#endif

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: %s <work:add|fc|conv> <dtype:f32|i8> <reps> [time]\n", argv[0]);
        return 2;
    }
    const int work = strcmp(argv[1], "add") == 0 ? WORK_ADD : (strcmp(argv[1], "fc") == 0 ? WORK_FC : WORK_CONV);
    const int dtype = strcmp(argv[2], "f32") == 0 ? DTYPE_F32 : DTYPE_I8;
    const int reps = atoi(argv[3]);
    const int timed = argc == 5 && strcmp(argv[4], "time") == 0;
    initialize();
    double start = timed ? now_ns() : 0.0;
    const uint32_t checksum = run_workload(work, dtype, reps);
    double elapsed = timed ? now_ns() - start : 0.0;
    if (timed) {
        printf("NS=%.0f CHECKSUM=%08x\n", elapsed, checksum);
    } else {
        printf("CHECKSUM=%08x\n", checksum);
    }
    return 0;
}
