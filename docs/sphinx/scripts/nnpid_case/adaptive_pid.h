/*
 * adaptive_pid.h -- the 6 -> 6 -> 3 gain-adaptation MLP shared by APP-1/APP-2.
 *
 * The graph has 63 parameters and runs in INFR_GRAPH_STEP mode: the forward
 * pass proposes three gain deltas, a teacher rule supplies the desired deltas,
 * and one GRAD + STEP updates the weights. The plant is application code and
 * is never differentiated through.
 */
#ifndef INFR_DOC_ADAPTIVE_PID_H
#define INFR_DOC_ADAPTIVE_PID_H

#include <infinfer/infinfer.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

enum {
    AP_X = 0,
    AP_W1 = 1,
    AP_Z1 = 2,
    AP_H = 3,
    AP_W2 = 4,
    AP_Y0 = 5,
    AP_B2 = 6,
    AP_Y = 7,
    AP_T = 8,
    AP_NEGT = 9,
    AP_M1 = 10,
    AP_DIFF = 11,
    AP_SQ = 12,
    AP_LOSS = 13,
    AP_SLOT_COUNT = 14
};

static const infr_graph_slot kApSlots[AP_SLOT_COUNT] = {
    {.elem_count = 7, .rows = 1, .cols = 7, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 42, .rows = 6, .cols = 7, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 18, .rows = 3, .cols = 6, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
};

static const uint32_t kApFc1In[2] = {AP_X, AP_W1};
static const uint32_t kApZ1Out[1] = {AP_Z1};
static const uint32_t kApTanhIn[1] = {AP_Z1};
static const uint32_t kApHOut[1] = {AP_H};
static const uint32_t kApFc2In[2] = {AP_H, AP_W2};
static const uint32_t kApY0Out[1] = {AP_Y0};
static const uint32_t kApBiasIn[2] = {AP_Y0, AP_B2};
static const uint32_t kApYOut[1] = {AP_Y};
static const uint32_t kApNegTIn[2] = {AP_T, AP_M1};
static const uint32_t kApNegTOut[1] = {AP_NEGT};
static const uint32_t kApDiffIn[2] = {AP_Y, AP_NEGT};
static const uint32_t kApDiffOut[1] = {AP_DIFF};
static const uint32_t kApSqIn[2] = {AP_DIFF, AP_DIFF};
static const uint32_t kApSqOut[1] = {AP_SQ};
static const uint32_t kApLossIn[1] = {AP_SQ};
static const uint32_t kApLossOut[1] = {AP_LOSS};

static const infr_graph_node kApNodes[8] = {
    {.op = "fc", .inputs = kApFc1In, .input_count = 2, .outputs = kApZ1Out, .output_count = 1},
    {.op = "tanh", .inputs = kApTanhIn, .input_count = 1, .outputs = kApHOut, .output_count = 1},
    {.op = "fc", .inputs = kApFc2In, .input_count = 2, .outputs = kApY0Out, .output_count = 1},
    {.op = "add", .inputs = kApBiasIn, .input_count = 2, .outputs = kApYOut, .output_count = 1},
    {.op = "scale", .inputs = kApNegTIn, .input_count = 2, .outputs = kApNegTOut, .output_count = 1},
    {.op = "add", .inputs = kApDiffIn, .input_count = 2, .outputs = kApDiffOut, .output_count = 1},
    {.op = "mul", .inputs = kApSqIn, .input_count = 2, .outputs = kApSqOut, .output_count = 1},
    {.op = "sum", .inputs = kApLossIn, .input_count = 1, .outputs = kApLossOut, .output_count = 1},
};

typedef struct ap_mlp {
    double state_storage[36];  /* 288 B, 8-byte aligned */
    double act_storage[128];   /* 1024 B, 8-byte aligned */
    infr_state_region state;
    infr_activation_region activation;
    infr_graph graph;
} ap_mlp;

static int ap_init(ap_mlp *mlp, uint32_t seed)
{
    memset(mlp, 0, sizeof *mlp);
    infr_status status = infr_state_init(&mlp->state, mlp->state_storage, sizeof mlp->state_storage);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_activation_init(&mlp->activation, mlp->act_storage, sizeof mlp->act_storage);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_graph_init(&mlp->graph, INFR_GRAPH_STEP, kApSlots, AP_SLOT_COUNT, kApNodes, 8U,
                             NULL, &mlp->activation, &mlp->state);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_state_seal(&mlp->state);
    if (status != INFR_OK) {
        return (int)status;
    }
    uint32_t lcg = seed;
    const uint32_t params[3] = {AP_W1, AP_W2, AP_B2};
    for (uint32_t k = 0U; k < 3U; ++k) {
        const uint32_t slot = params[k];
        float *w = (float *)infr_graph_slot_data(&mlp->graph, slot);
        for (uint32_t i = 0U; i < kApSlots[slot].elem_count; ++i) {
            lcg = lcg * 1664525U + 1013904223U;
            w[i] = ((float)((lcg >> 16) & 0x3FFU) / 1024.0F - 0.5F) * 0.02F;
        }
    }
    ((float *)infr_graph_slot_data(&mlp->graph, AP_M1))[0] = -1.0F;
    return 0;
}

static void ap_teacher(const float features[6], float delta[3])
{
    const float e = features[0];
    const float de = features[1];
    const float ie = features[2];
    float d0 = 0.004F * tanhf(e) + 0.002F * tanhf(de);
    float d1 = 0.002F * tanhf(e) + 0.0005F * tanhf(ie);
    float d2 = 0.001F * tanhf(de);
    if (d0 > 0.01F) {
        d0 = 0.01F;
    }
    if (d0 < -0.01F) {
        d0 = -0.01F;
    }
    if (d1 > 0.01F) {
        d1 = 0.01F;
    }
    if (d1 < -0.01F) {
        d1 = -0.01F;
    }
    if (d2 > 0.01F) {
        d2 = 0.01F;
    }
    if (d2 < -0.01F) {
        d2 = -0.01F;
    }
    delta[0] = d0;
    delta[1] = d1;
    delta[2] = d2;
}

static int ap_step(ap_mlp *mlp, const float features[6], const float teacher[3], float delta[3],
                   float learning_rate)
{
    float *x = (float *)infr_graph_slot_data(&mlp->graph, AP_X);
    if (x == NULL) {
        return -1;
    }
    memcpy(x, features, 6U * sizeof(float));
    x[6] = 1.0F;
    infr_status status = infr_graph_forward(&mlp->graph);
    if (status != INFR_OK) {
        return (int)status;
    }
    const float *y = (const float *)infr_graph_slot_data(&mlp->graph, AP_Y);
    memcpy(delta, y, 3U * sizeof(float));
    float *target = (float *)infr_graph_slot_data(&mlp->graph, AP_T);
    memcpy(target, teacher, 3U * sizeof(float));
    float *seed = (float *)infr_graph_grad_data(&mlp->graph, AP_LOSS);
    if (seed == NULL) {
        return -1;
    }
    seed[0] = 1.0F;
    status = infr_graph_backward(&mlp->graph);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_graph_step(&mlp->graph, learning_rate);
    if (status != INFR_OK) {
        return (int)status;
    }
    return 0;
}

static float ap_clampf(float value, float low, float high)
{
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

#endif
