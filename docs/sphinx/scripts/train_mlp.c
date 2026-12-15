/*
 * train_mlp.c -- train a 4 -> 6 -> 6 -> 2 MLP for 40 SGD steps in place.
 *
 * Usage:
 *   train_mlp <fixture-dir> <train_loss.csv>
 *
 * The graph (15 slots, 9 nodes) is the one `k7_adapt` pins; the fixture gives
 * the initial weights, one input/target pair, the learning rate (0.05) and the
 * 40-step expectation. The scalar tier is selected so the arithmetic matches
 * the independent float32 reference bit for bit. The CSV has one row per step:
 * step 0 is before the first update, step 40 is after the last one.
 *
 * This is EX-3 of the documentation plan.
 */
#include <infinfer/infinfer.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    S_X = 0,
    S_W1 = 1,
    S_Z1 = 2,
    S_A1 = 3,
    S_W2 = 4,
    S_Z2 = 5,
    S_A2 = 6,
    S_W3 = 7,
    S_Y = 8,
    S_T = 9,
    S_NEGT = 10,
    S_M1 = 11,
    S_DIFF = 12,
    S_SQ = 13,
    S_LOSS = 14,
    S_COUNT = 15
};

static const infr_graph_slot kSlots[S_COUNT] = {
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 24, .rows = 6, .cols = 4, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 36, .rows = 6, .cols = 6, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 12, .rows = 2, .cols = 6, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
};

static const uint32_t kFc1In[2] = {S_X, S_W1};
static const uint32_t kZ1Out[1] = {S_Z1};
static const uint32_t kRelu1In[1] = {S_Z1};
static const uint32_t kA1Out[1] = {S_A1};
static const uint32_t kFc2In[2] = {S_A1, S_W2};
static const uint32_t kZ2Out[1] = {S_Z2};
static const uint32_t kRelu2In[1] = {S_Z2};
static const uint32_t kA2Out[1] = {S_A2};
static const uint32_t kFc3In[2] = {S_A2, S_W3};
static const uint32_t kYOut[1] = {S_Y};
static const uint32_t kScaleIn[2] = {S_T, S_M1};
static const uint32_t kNegtOut[1] = {S_NEGT};
static const uint32_t kAddIn[2] = {S_Y, S_NEGT};
static const uint32_t kDiffOut[1] = {S_DIFF};
static const uint32_t kSquareIn[2] = {S_DIFF, S_DIFF};
static const uint32_t kSqOut[1] = {S_SQ};
static const uint32_t kSumIn[1] = {S_SQ};
static const uint32_t kLossOut[1] = {S_LOSS};

static const infr_graph_node kNodes[9] = {
    {.op = "fc", .inputs = kFc1In, .input_count = 2, .outputs = kZ1Out, .output_count = 1},
    {.op = "relu", .inputs = kRelu1In, .input_count = 1, .outputs = kA1Out, .output_count = 1},
    {.op = "fc", .inputs = kFc2In, .input_count = 2, .outputs = kZ2Out, .output_count = 1},
    {.op = "relu", .inputs = kRelu2In, .input_count = 1, .outputs = kA2Out, .output_count = 1},
    {.op = "fc", .inputs = kFc3In, .input_count = 2, .outputs = kYOut, .output_count = 1},
    {.op = "scale", .inputs = kScaleIn, .input_count = 2, .outputs = kNegtOut, .output_count = 1},
    {.op = "add", .inputs = kAddIn, .input_count = 2, .outputs = kDiffOut, .output_count = 1},
    {.op = "mul", .inputs = kSquareIn, .input_count = 2, .outputs = kSqOut, .output_count = 1},
    {.op = "sum", .inputs = kSumIn, .input_count = 1, .outputs = kLossOut, .output_count = 1},
};

#define PERSIST_BYTES (72U * sizeof(float)) /* 288 B, per the fixture manifest */
#define RETAIN_BYTES 752U                   /* 40 values + 40 grads + 72 param grads + scratch */
static const uint32_t kSteps = 40U;
static const float kLearningRate = 0.05F;

static int read_floats(const char *path, float *out, size_t count)
{
    FILE *stream = fopen(path, "rb");
    if (stream == NULL) {
        return 1;
    }
    const size_t got = fread(out, sizeof(float), count, stream);
    int extra = 0;
    if (got == count) {
        unsigned char tail = 0U;
        extra = fread(&tail, 1U, 1U, stream) != 0U;
    }
    fclose(stream);
    return got == count && !extra ? 0 : 1;
}

static int same_bits(float a, float b)
{
    uint32_t x = 0U;
    uint32_t y = 0U;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    return x == y;
}

static int fail(const char *what, int status)
{
    fprintf(stderr, "train_mlp: %s failed: %d\n", what, status);
    return 1;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s <fixture-dir> <train_loss.csv>\n", argv[0]);
        return 2;
    }

    float weights[72];
    float input[4];
    float target[2];
    float expect[75];
    char path[1024];
    snprintf(path, sizeof path, "%s/weights0.bin", argv[1]);
    if (read_floats(path, weights, 72U) != 0) {
        fprintf(stderr, "train_mlp: cannot read %s\n", path);
        return 1;
    }
    snprintf(path, sizeof path, "%s/input.bin", argv[1]);
    if (read_floats(path, input, 4U) != 0) {
        fprintf(stderr, "train_mlp: cannot read %s\n", path);
        return 1;
    }
    snprintf(path, sizeof path, "%s/target.bin", argv[1]);
    if (read_floats(path, target, 2U) != 0) {
        fprintf(stderr, "train_mlp: cannot read %s\n", path);
        return 1;
    }
    snprintf(path, sizeof path, "%s/expect.bin", argv[1]);
    if (read_floats(path, expect, 75U) != 0) {
        fprintf(stderr, "train_mlp: cannot read %s\n", path);
        return 1;
    }

    infr_status status = infr_kernel_init();
    if (status != INFR_OK) {
        return fail("infr_kernel_init", (int)status);
    }
    status = infr_kernel_set_tier(INFR_TIER_SCALAR);
    if (status != INFR_OK) {
        return fail("infr_kernel_set_tier", (int)status);
    }

    _Alignas(8) uint8_t persist[PERSIST_BYTES] = {0};
    _Alignas(8) uint8_t retain[RETAIN_BYTES] = {0};
    infr_state_region state;
    infr_activation_region activation;
    memset(&state, 0, sizeof state);
    memset(&activation, 0, sizeof activation);
    status = infr_state_init(&state, persist, sizeof persist);
    if (status != INFR_OK) {
        return fail("infr_state_init", (int)status);
    }
    status = infr_activation_init(&activation, retain, sizeof retain);
    if (status != INFR_OK) {
        return fail("infr_activation_init", (int)status);
    }

    infr_graph graph;
    memset(&graph, 0, sizeof graph);
    status = infr_graph_init(&graph, INFR_GRAPH_STEP, kSlots, S_COUNT, kNodes, 9U, NULL,
                             &activation, &state);
    if (status != INFR_OK) {
        return fail("infr_graph_init", (int)status);
    }
    status = infr_state_seal(&state);
    if (status != INFR_OK) {
        return fail("infr_state_seal", (int)status);
    }

    memcpy(infr_graph_slot_data(&graph, S_W1), weights, 24U * sizeof(float));
    memcpy(infr_graph_slot_data(&graph, S_W2), weights + 24, 36U * sizeof(float));
    memcpy(infr_graph_slot_data(&graph, S_W3), weights + 60, 12U * sizeof(float));
    memcpy(infr_graph_slot_data(&graph, S_X), input, 4U * sizeof(float));
    memcpy(infr_graph_slot_data(&graph, S_T), target, 2U * sizeof(float));
    *(float *)infr_graph_slot_data(&graph, S_M1) = -1.0F;

    FILE *csv = fopen(argv[2], "wb");
    if (csv == NULL) {
        fprintf(stderr, "train_mlp: cannot write %s\n", argv[2]);
        return 1;
    }
    fputs("step,loss\n", csv);

    float losses[kSteps + 1U];
    int matches = 1;
    for (uint32_t step = 0U; step <= kSteps; ++step) {
        status = infr_graph_forward(&graph);
        if (status != INFR_OK) {
            fclose(csv);
            return fail("infr_graph_forward", (int)status);
        }
        losses[step] = *(const float *)infr_graph_slot_data(&graph, S_LOSS);
        fprintf(csv, "%u,%.7g\n", step, (double)losses[step]);
        if (step == kSteps) {
            break;
        }
        *(float *)infr_graph_grad_data(&graph, S_LOSS) = 1.0F;
        status = infr_graph_backward(&graph);
        if (status != INFR_OK) {
            fclose(csv);
            return fail("infr_graph_backward", (int)status);
        }
        status = infr_graph_step(&graph, kLearningRate);
        if (status != INFR_OK) {
            fclose(csv);
            return fail("infr_graph_step", (int)status);
        }
        if (step == 0U) {
            const float *w1 = (const float *)infr_graph_slot_data(&graph, S_W1);
            const float *w2 = (const float *)infr_graph_slot_data(&graph, S_W2);
            const float *w3 = (const float *)infr_graph_slot_data(&graph, S_W3);
            for (uint32_t i = 0U; i < 24U; ++i) {
                matches &= same_bits(w1[i], expect[3U + i]);
            }
            for (uint32_t i = 0U; i < 36U; ++i) {
                matches &= same_bits(w2[i], expect[27U + i]);
            }
            for (uint32_t i = 0U; i < 12U; ++i) {
                matches &= same_bits(w3[i], expect[63U + i]);
            }
        }
    }
    fclose(csv);

    matches &= same_bits(losses[0], expect[0]);
    matches &= same_bits(losses[1], expect[1]);
    matches &= same_bits(losses[kSteps], expect[2]);
    const size_t persist_used = infr_state_used(&state);
    const size_t retain_used = infr_activation_used(&activation);
    if (persist_used != PERSIST_BYTES || retain_used != RETAIN_BYTES) {
        matches = 0;
    }

    printf("k7_adapt: 4->6->6->2, 72 parameters, %u steps, lr=%.2f\n", kSteps,
           (double)kLearningRate);
    printf("loss(0)=%.7g loss(1)=%.7g loss(%u)=%.7g\n", (double)losses[0],
           (double)losses[1], kSteps, (double)losses[kSteps]);
    printf("persist=%zu B retain=%zu B; matches expect.bin: %s\n", persist_used, retain_used,
           matches ? "yes" : "no");
    return matches ? 0 : 1;
}
