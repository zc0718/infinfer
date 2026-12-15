// motor_aging.cxx -- simulated motor aging with an on-device trainable
// inverse-dynamics head.
//
// The plant is a reduced-order DC motor: a commanded voltage drives a speed
// through winding resistance, back-EMF, viscous friction and Coulomb friction.
// Over one simulated hour its resistance rises, its torque/back-EMF constant
// falls and its friction grows; at the half-way point a wear event adds another
// friction step. The controller is a proportional outer loop whose inner law is
// a small 4 -> 6 -> 1 inverse-dynamics head. The head is pretrained on the
// healthy plant and then fine-tuned in place with INFR_GRAPH_STEP: the target
// is the voltage that was actually applied, and the features come from the
// encoder speed and its finite difference. No external labels or plant model
// enter the update.
//
// Usage: motor_aging <output-dir>
// Writes motor_aging_cycles.csv and prints a short summary.
#include <infinfer/infinfer.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define AG_PI 3.14159265358979323846
#define AG_DT 0.01
#define AG_DURATION 3600.0
#define AG_STEPS ((unsigned)(AG_DURATION / AG_DT))
#define AG_CYCLE_S 20.0
#define AG_SEGMENT_S 5.0
#define AG_CYCLES ((unsigned)(AG_DURATION / AG_CYCLE_S))
#define AG_KV 20.0
#define AG_AMAX 400.0
#define AG_UMAX 24.0
#define AG_ENCODER_Q 0.05
#define AG_LEARNING_RATE 1.0e-4F
#define AG_PRETRAIN_STEPS 4000U
#define AG_PRETRAIN_EPOCHS 40U
#define AG_PRETRAIN_LR 2.0e-3F

/* Nominal plant constants. */
#define AG_J 2.0e-4
#define AG_R0 2.0
#define AG_KT0 0.05
#define AG_KE0 0.05
#define AG_B0 1.0e-4
#define AG_TC0 0.015
#define AG_TLOAD 0.03
#define AG_WS 20.0

#define AG_HIDDEN 6U
#define AG_PARAMS 31U

enum {
    AG_X = 0,
    AG_W1 = 1,
    AG_Z1 = 2,
    AG_H = 3,
    AG_W2 = 4,
    AG_Y0 = 5,
    AG_B2 = 6,
    AG_Y = 7,
    AG_T = 8,
    AG_NEGT = 9,
    AG_M1 = 10,
    AG_DIFF = 11,
    AG_SQ = 12,
    AG_LOSS = 13,
    AG_SLOT_COUNT = 14
};

static const infr_graph_slot kAgSlots[AG_SLOT_COUNT] = {
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = AG_HIDDEN * 4U, .rows = AG_HIDDEN, .cols = 4, .is_parameter = 1,
     .dtype = INFR_DTYPE_F32},
    {.elem_count = AG_HIDDEN, .rows = 1, .cols = AG_HIDDEN, .is_parameter = 0,
     .dtype = INFR_DTYPE_F32},
    {.elem_count = AG_HIDDEN, .rows = 1, .cols = AG_HIDDEN, .is_parameter = 0,
     .dtype = INFR_DTYPE_F32},
    {.elem_count = AG_HIDDEN, .rows = 1, .cols = AG_HIDDEN, .is_parameter = 1,
     .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
};

static const uint32_t kAgFc1In[2] = {AG_X, AG_W1};
static const uint32_t kAgZ1Out[1] = {AG_Z1};
static const uint32_t kAgTanhIn[1] = {AG_Z1};
static const uint32_t kAgHOut[1] = {AG_H};
static const uint32_t kAgFc2In[2] = {AG_H, AG_W2};
static const uint32_t kAgY0Out[1] = {AG_Y0};
static const uint32_t kAgBiasIn[2] = {AG_Y0, AG_B2};
static const uint32_t kAgYOut[1] = {AG_Y};
static const uint32_t kAgNegTIn[2] = {AG_T, AG_M1};
static const uint32_t kAgNegTOut[1] = {AG_NEGT};
static const uint32_t kAgDiffIn[2] = {AG_Y, AG_NEGT};
static const uint32_t kAgDiffOut[1] = {AG_DIFF};
static const uint32_t kAgSqIn[2] = {AG_DIFF, AG_DIFF};
static const uint32_t kAgSqOut[1] = {AG_SQ};
static const uint32_t kAgLossIn[1] = {AG_SQ};
static const uint32_t kAgLossOut[1] = {AG_LOSS};

static const infr_graph_node kAgNodes[8] = {
    {.op = "fc", .inputs = kAgFc1In, .input_count = 2, .outputs = kAgZ1Out, .output_count = 1},
    {.op = "tanh", .inputs = kAgTanhIn, .input_count = 1, .outputs = kAgHOut,
     .output_count = 1},
    {.op = "fc", .inputs = kAgFc2In, .input_count = 2, .outputs = kAgY0Out,
     .output_count = 1},
    {.op = "add", .inputs = kAgBiasIn, .input_count = 2, .outputs = kAgYOut,
     .output_count = 1},
    {.op = "scale", .inputs = kAgNegTIn, .input_count = 2, .outputs = kAgNegTOut,
     .output_count = 1},
    {.op = "add", .inputs = kAgDiffIn, .input_count = 2, .outputs = kAgDiffOut,
     .output_count = 1},
    {.op = "mul", .inputs = kAgSqIn, .input_count = 2, .outputs = kAgSqOut,
     .output_count = 1},
    {.op = "sum", .inputs = kAgLossIn, .input_count = 1, .outputs = kAgLossOut,
     .output_count = 1},
};

typedef struct ag_model {
    double state_storage[36];
    double activation_storage[128];
    infr_state_region state;
    infr_activation_region activation;
    infr_graph graph;
} ag_model;

typedef struct ag_cycle {
    double time_s;
    double age;
    double static_error;
    double max_static_error;
    double u100_pred;
    double u100_true;
    double param_delta;
} ag_cycle;

static float ag_clampf(float value, float low, float high)
{
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

static double ag_clampd(double value, double low, double high)
{
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

/* Aging as a fraction of the motor's simulated service life. */
static void ag_plant_coeffs(double age, double *r, double *kt, double *ke, double *b,
                            double *tc)
{
    const double wear = age >= 0.5 ? 0.25 : 0.0;
    *r = AG_R0 * (1.0 + 0.30 * age);
    *kt = AG_KT0 * (1.0 - 0.20 * age);
    *ke = AG_KE0 * (1.0 - 0.20 * age);
    *b = AG_B0 * (1.0 + 1.00 * age) * (1.0 + wear);
    *tc = AG_TC0 * (1.00 + 1.00 * age) * (1.0 + wear);
}

static double ag_plant_accel(double omega, double u, double age)
{
    double r;
    double kt;
    double ke;
    double b;
    double tc;
    ag_plant_coeffs(age, &r, &kt, &ke, &b, &tc);
    const double current = (u - ke * omega) / r;
    return (kt * current - b * omega - tc * tanh(omega / AG_WS) - AG_TLOAD) / AG_J;
}

static double ag_true_u100(double age)
{
    double r;
    double kt;
    double ke;
    double b;
    double tc;
    ag_plant_coeffs(age, &r, &kt, &ke, &b, &tc);
    const double omega = 100.0;
    return (r / kt) * (b * omega + tc * tanh(omega / AG_WS) + AG_TLOAD) + ke * omega;
}

static void ag_features(double omega, double accel, float x[4])
{
    x[0] = (float)(accel / 100.0);
    x[1] = (float)(omega / 200.0);
    x[2] = (float)tanh(omega / AG_WS);
    x[3] = 1.0F;
}

static double ag_measure(double omega)
{
    return round(omega / AG_ENCODER_Q) * AG_ENCODER_Q;
}

static int ag_init(ag_model *model, uint32_t seed)
{
    memset(model, 0, sizeof *model);
    infr_status status = infr_state_init(&model->state, model->state_storage,
                                         sizeof model->state_storage);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_activation_init(&model->activation, model->activation_storage,
                                  sizeof model->activation_storage);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_graph_init(&model->graph, INFR_GRAPH_STEP, kAgSlots, AG_SLOT_COUNT,
                              kAgNodes, 8U, NULL, &model->activation, &model->state);
    if (status != INFR_OK) {
        return (int)status;
    }
    const uint32_t trainable[3] = {AG_W1, AG_W2, AG_B2};
    status = infr_graph_set_trainable(&model->graph, trainable, 3U);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_state_seal(&model->state);
    if (status != INFR_OK) {
        return (int)status;
    }

    uint32_t lcg = seed;
    const uint32_t params[3] = {AG_W1, AG_W2, AG_B2};
    for (uint32_t k = 0U; k < 3U; ++k) {
        const uint32_t slot = params[k];
        float *w = (float *)infr_graph_slot_data(&model->graph, slot);
        for (uint32_t i = 0U; i < kAgSlots[slot].elem_count; ++i) {
            lcg = lcg * 1664525U + 1013904223U;
            w[i] = ((float)((lcg >> 16) & 0x3FFU) / 1024.0F - 0.5F) * 0.2F;
        }
    }
    ((float *)infr_graph_slot_data(&model->graph, AG_M1))[0] = -1.0F;
    return 0;
}

static int ag_forward(ag_model *model, const float x[4], float *y)
{
    if (infr_graph_slot_data(&model->graph, AG_X) == NULL) {
        return -1;
    }
    memcpy(infr_graph_slot_data(&model->graph, AG_X), x, 4U * sizeof(float));
    infr_status status = infr_graph_forward(&model->graph);
    if (status != INFR_OK) {
        return (int)status;
    }
    if (y != NULL) {
        *y = *((const float *)infr_graph_slot_data(&model->graph, AG_Y));
    }
    return 0;
}

static int ag_train(ag_model *model, const float x[4], float target, float lr,
                    float *loss)
{
    if (infr_graph_slot_data(&model->graph, AG_X) == NULL ||
        infr_graph_slot_data(&model->graph, AG_T) == NULL) {
        return -1;
    }
    memcpy(infr_graph_slot_data(&model->graph, AG_X), x, 4U * sizeof(float));
    *((float *)infr_graph_slot_data(&model->graph, AG_T)) = target;
    infr_status status = infr_graph_forward(&model->graph);
    if (status != INFR_OK) {
        return (int)status;
    }
    if (loss != NULL) {
        *loss = *((const float *)infr_graph_slot_data(&model->graph, AG_LOSS));
    }
    float *seed = (float *)infr_graph_grad_data(&model->graph, AG_LOSS);
    if (seed == NULL) {
        return -1;
    }
    seed[0] = 1.0F;
    status = infr_graph_backward(&model->graph);
    if (status != INFR_OK) {
        return (int)status;
    }
    status = infr_graph_step(&model->graph, lr);
    return (int)status;
}

static void ag_read_weights(const ag_model *model, float weights[AG_PARAMS])
{
    memcpy(weights, infr_graph_slot_data(&model->graph, AG_W1), 24U * sizeof(float));
    memcpy(weights + 24, infr_graph_slot_data(&model->graph, AG_W2), 6U * sizeof(float));
    weights[30] = *((const float *)infr_graph_slot_data(&model->graph, AG_B2));
}

static void ag_load_weights(ag_model *model, const float weights[AG_PARAMS])
{
    memcpy(infr_graph_slot_data(&model->graph, AG_W1), weights, 24U * sizeof(float));
    memcpy(infr_graph_slot_data(&model->graph, AG_W2), weights + 24, 6U * sizeof(float));
    *((float *)infr_graph_slot_data(&model->graph, AG_B2)) = weights[30];
}

static double ag_param_delta(const ag_model *model, const float weights0[AG_PARAMS])
{
    float weights[AG_PARAMS];
    ag_read_weights(model, weights);
    double sum = 0.0;
    for (uint32_t i = 0U; i < AG_PARAMS; ++i) {
        const double d = (double)weights[i] - (double)weights0[i];
        sum += d * d;
    }
    return sqrt(sum);
}

static int ag_pretrain(float weights[AG_PARAMS], double *mse_out)
{
    static float xs[AG_PRETRAIN_STEPS][4];
    static float us[AG_PRETRAIN_STEPS];
    ag_model model;
    int status = ag_init(&model, 12345U);
    if (status != 0) {
        return status;
    }

    double omega = 0.0;
    for (uint32_t k = 0U; k < AG_PRETRAIN_STEPS; ++k) {
        const double t = (double)k * AG_DT;
        const double u = 8.0 + 4.0 * sin(2.0 * AG_PI * 0.4 * t) +
                         2.0 * sin(2.0 * AG_PI * 1.1 * t);
        const double accel = ag_plant_accel(omega, u, 0.0);
        const double next = omega + AG_DT * accel;
        ag_features(0.5 * (omega + next), (next - omega) / AG_DT, xs[k]);
        us[k] = (float)u;
        omega = next;
    }

    for (uint32_t epoch = 0U; epoch < AG_PRETRAIN_EPOCHS; ++epoch) {
        for (uint32_t k = 0U; k < AG_PRETRAIN_STEPS; ++k) {
            status = ag_train(&model, xs[k], us[k], AG_PRETRAIN_LR, NULL);
            if (status != 0) {
                return status;
            }
        }
    }
    double mse = 0.0;
    for (uint32_t k = 0U; k < AG_PRETRAIN_STEPS; ++k) {
        float y = 0.0F;
        status = ag_forward(&model, xs[k], &y);
        if (status != 0) {
            return status;
        }
        const double err = (double)y - (double)us[k];
        mse += err * err;
    }
    *mse_out = mse / (double)AG_PRETRAIN_STEPS;
    ag_read_weights(&model, weights);
    return 0;
}

static double ag_setpoint(double t)
{
    static const double speeds[4] = {50.0, 100.0, 150.0, 200.0};
    const double in_cycle = fmod(t, AG_CYCLE_S);
    const unsigned segment = (unsigned)(in_cycle / AG_SEGMENT_S);
    return speeds[segment < 4U ? segment : 3U];
}

static unsigned ag_segment(double t)
{
    const double in_cycle = fmod(t, AG_CYCLE_S);
    return (unsigned)(in_cycle / AG_SEGMENT_S);
}

static double ag_segment_phase(double t)
{
    return fmod(t, AG_SEGMENT_S);
}

static int ag_run_branch(bool adaptive, const float weights0[AG_PARAMS], ag_cycle *cycles,
                         double *final_delta, unsigned *updates)
{
    ag_model model;
    int status = ag_init(&model, 54321U);
    if (status != 0) {
        return status;
    }
    ag_load_weights(&model, weights0);
    if (updates != NULL) {
        *updates = 0U;
    }

    double omega = 0.0;
    double prev_meas = 0.0;
    bool have_prev = false;
    double cycle_sum = 0.0;
    unsigned cycle_count = 0U;
    double cycle_max = 0.0;
    unsigned cycle_index = 0U;
    const unsigned cycle_ticks = (unsigned)(AG_CYCLE_S / AG_DT);

    for (uint32_t k = 0U; k < AG_STEPS; ++k) {
        const double t = (double)k * AG_DT;
        const double age = t / AG_DURATION;
        const double wref = ag_setpoint(t);
        const double meas = ag_measure(omega);
        const double error = wref - meas;
        const double a_cmd = ag_clampd(AG_KV * error, -AG_AMAX, AG_AMAX);
        float x[4];
        ag_features(meas, a_cmd, x);
        float u_pred_f = 0.0F;
        status = ag_forward(&model, x, &u_pred_f);
        if (status != 0) {
            return status;
        }
        const double u = ag_clampd((double)u_pred_f, -AG_UMAX, AG_UMAX);
        const double accel = ag_plant_accel(omega, u, age);
        const double next = omega + AG_DT * accel;
        const double meas_next = ag_measure(next);

        if (adaptive && have_prev) {
            const double a_meas = (meas_next - prev_meas) / AG_DT;
            float xt[4];
            ag_features(0.5 * (meas + meas_next), a_meas, xt);
            status = ag_train(&model, xt, (float)u, AG_LEARNING_RATE, NULL);
            if (status != 0) {
                return status;
            }
            if (updates != NULL) {
                ++(*updates);
            }
        }

        omega = next;
        prev_meas = meas_next;
        have_prev = true;

        if (ag_segment(t) == 1U && ag_segment_phase(t) >= 3.0) {
            const double err = fabs(wref - omega);
            cycle_sum += err;
            cycle_count++;
            if (err > cycle_max) {
                cycle_max = err;
            }
        }

        if ((k + 1U) % cycle_ticks == 0U) {
            ag_cycle *row = &cycles[cycle_index++];
            row->time_s = (double)(k + 1U) * AG_DT;
            row->age = row->time_s / AG_DURATION;
            row->static_error = cycle_count ? cycle_sum / (double)cycle_count : 0.0;
            row->max_static_error = cycle_max;
            row->u100_true = ag_true_u100(row->age);
            float probe = 0.0F;
            float xp[4];
            ag_features(100.0, 0.0, xp);
            status = ag_forward(&model, xp, &probe);
            if (status != 0) {
                return status;
            }
            row->u100_pred = (double)probe;
            row->param_delta = ag_param_delta(&model, weights0);
            cycle_sum = 0.0;
            cycle_count = 0U;
            cycle_max = 0.0;
        }
    }
    if (final_delta != NULL) {
        *final_delta = cycles[AG_CYCLES - 1U].param_delta;
    }
    return cycle_index == AG_CYCLES ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <output-dir>\n", argv[0]);
        return 2;
    }
    if (infr_kernel_init() != INFR_OK) {
        fprintf(stderr, "motor-aging: infr_kernel_init failed\n");
        return 1;
    }
    if (infr_kernel_set_tier(INFR_TIER_SCALAR) != INFR_OK) {
        fprintf(stderr, "motor-aging: infr_kernel_set_tier failed\n");
        return 1;
    }

    float weights0[AG_PARAMS];
    double pretrain_mse = 0.0;
    int status = ag_pretrain(weights0, &pretrain_mse);
    if (status != 0) {
        fprintf(stderr, "motor-aging: pretrain failed (%d)\n", status);
        return 1;
    }

    static ag_cycle fixed[AG_CYCLES];
    static ag_cycle fine[AG_CYCLES];
    double fixed_delta = 0.0;
    double fine_delta = 0.0;
    unsigned fixed_updates = 0U;
    unsigned fine_updates = 0U;
    status = ag_run_branch(false, weights0, fixed, &fixed_delta, &fixed_updates);
    if (status != 0) {
        fprintf(stderr, "motor-aging: fixed branch failed (%d)\n", status);
        return 1;
    }
    status = ag_run_branch(true, weights0, fine, &fine_delta, &fine_updates);
    if (status != 0) {
        fprintf(stderr, "motor-aging: fine-tune branch failed (%d)\n", status);
        return 1;
    }

    char path[1024];
    if (snprintf(path, sizeof path, "%s/motor_aging_cycles.csv", argv[1]) >=
        (int)sizeof path) {
        return 1;
    }
    FILE *csv = fopen(path, "wb");
    if (csv == NULL) {
        fprintf(stderr, "motor-aging: cannot write %s\n", path);
        return 1;
    }
    fputs("cycle,time_min,time_s,age,wear_step,static_error_fixed,static_error_fine,"
          "max_error_fine,u100_true,u100_fixed,u100_fine,param_delta_fine\n",
          csv);
    for (unsigned i = 0U; i < AG_CYCLES; ++i) {
        fprintf(csv, "%u,%.4f,%.2f,%.6f,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", i,
                fixed[i].time_s / 60.0, fixed[i].time_s, fixed[i].age,
                fixed[i].age >= 0.5 ? 0.25 : 0.0, fixed[i].static_error,
                fine[i].static_error, fine[i].max_static_error, fixed[i].u100_true,
                fixed[i].u100_pred, fine[i].u100_pred, fine[i].param_delta);
    }
    fclose(csv);

    double fine_peak = 0.0;
    double fine_peak_time = 0.0;
    double fine_sample_peak = 0.0;
    double fixed_peak = 0.0;
    for (unsigned i = 0U; i < AG_CYCLES; ++i) {
        if (fine[i].static_error > fine_peak) {
            fine_peak = fine[i].static_error;
            fine_peak_time = fine[i].time_s;
        }
        if (fine[i].max_static_error > fine_sample_peak) {
            fine_sample_peak = fine[i].max_static_error;
        }
        if (fixed[i].static_error > fixed_peak) {
            fixed_peak = fixed[i].static_error;
        }
    }
    const ag_cycle *fixed_last = &fixed[AG_CYCLES - 1U];
    const ag_cycle *fine_last = &fine[AG_CYCLES - 1U];
    const double true_first = fixed[0].u100_true;
    const double true_last = fixed_last->u100_true;

    printf("motor-aging: %u steps x %.0f ms (%.0f s), 4->6->1 head, %u parameters, "
           "encoder quantum %.2f rad/s\n",
           (unsigned)AG_STEPS, AG_DT * 1000.0, AG_DURATION, (unsigned)AG_PARAMS,
           AG_ENCODER_Q);
    printf("pretrain: %u epochs x %u healthy samples, mse=%.6f\n",
           (unsigned)AG_PRETRAIN_EPOCHS, (unsigned)AG_PRETRAIN_STEPS, pretrain_mse);
    printf("static error at 100 rad/s (mean over the settled 2 s of each 5 s hold):\n");
    printf("  fixed: first=%.4f rad/s, final=%.4f rad/s, peak=%.4f rad/s\n",
           fixed[0].static_error, fixed_last->static_error, fixed_peak);
    printf("  fine-tune: first=%.4f rad/s, final=%.4f rad/s, cycle-mean peak=%.4f "
           "rad/s at %.0f s, sample peak=%.4f rad/s\n",
           fine[0].static_error, fine_last->static_error, fine_peak, fine_peak_time,
           fine_sample_peak);
    printf("voltage at 100 rad/s:\n");
    printf("  true: first=%.4f V, final=%.4f V\n", true_first, true_last);
    printf("  fixed: final=%.4f V (error %+.4f V)\n", fixed_last->u100_pred,
           fixed_last->u100_pred - true_last);
    printf("  fine-tune: final=%.4f V (error %+.4f V)\n", fine_last->u100_pred,
           fine_last->u100_pred - true_last);
    printf("head move: fixed=%.6f, fine-tune=%.6f; adaptive updates=%u\n", fixed_delta,
           fine_delta, fine_updates);
    return 0;
}
