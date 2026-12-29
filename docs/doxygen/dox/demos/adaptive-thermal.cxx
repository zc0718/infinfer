// adaptive-thermal.cxx -- APP-2: the same 63-parameter adaptive PID on a slow
// two-node RC thermal plant with a deadband and hysteresis actuator.
//
// Usage: adaptive-thermal <output-dir>
// Writes thermal_matrix.csv (three scenarios x fixed/adaptive) and
// thermal_trace.csv (the setpoint-step scenario, for the figure), and prints
// a short summary.
#include <infinfer/infinfer.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define STEPS 1500U
#define DT 0.1F
#define KP_MIN 0.2F
#define KP_MAX 3.0F
#define KI_MIN 0.0F
#define KI_MAX 1.5F
#define KD_MIN 0.0F
#define KD_MAX 2.0F
#define U_LIMIT 1.0F
#define P_MAX 25.0F
#define DEADBAND 0.02F
#define HYSTERESIS 0.01F
#define R_MA 0.8F
#define R_AM 1.2F
#define C_M 120.0F
#define C_A 80.0F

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
    double state_storage[36];
    double act_storage[128];
    infr_state_region state;
    infr_activation_region activation;
    infr_graph graph;
} ap_mlp;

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
    d0 = ap_clampf(d0, -0.01F, 0.01F);
    d1 = ap_clampf(d1, -0.01F, 0.01F);
    d2 = ap_clampf(d2, -0.01F, 0.01F);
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

typedef struct run_metrics {
    double itae;
    double final_abs_error;
    double max_abs_u;
    double settling_s;
    float kp;
    float ki;
    float kd;
    int diverged;
} run_metrics;

static const char *scenario_name(int scenario)
{
    static const char *names[3] = {"setpoint_step", "ambient_step", "capacity_increase"};
    return names[scenario];
}

static void features_from(float e, float de, float integ, float u_prev, float t,
                          float features[6])
{
    features[0] = ap_clampf(e / 5.0F, -1.0F, 1.0F);
    features[1] = ap_clampf(de / 5.0F, -1.0F, 1.0F);
    features[2] = ap_clampf(integ / 50.0F, -1.0F, 1.0F);
    features[3] = fabsf(u_prev) >= 0.999F ? 1.0F : 0.0F;
    features[4] = fabsf(features[0]);
    features[5] = ap_clampf(t / (DT * (float)STEPS), 0.0F, 1.0F);
}

static run_metrics simulate(int scenario, int adaptive, uint32_t seed, FILE *trace)
{
    float t_mass = 20.0F;
    float t_air = 20.0F;
    float integ = 0.0F;
    float prev_e = 0.0F;
    float kp = 1.5F;
    float ki = 0.3F;
    float kd = 0.5F;
    float u_prev = 0.0F;
    float actuator_dir = 0.0F;
    double itae = 0.0;
    double max_abs_u = 0.0;
    double last_out_t = 0.0;
    float e = 0.0F;
    int diverged = 0;

    ap_mlp mlp;
    if (adaptive && ap_init(&mlp, seed) != 0) {
        diverged = 1;
    }
    for (uint32_t k = 0U; k < STEPS; ++k) {
        const float t = (float)k * DT;
        const float setpoint = 25.0F;
        const float ambient = (scenario == 1 && t >= 40.0F) ? 25.0F : 20.0F;
        const float cm = scenario == 2 ? C_M * 1.5F : C_M;
        e = setpoint - t_air;
        const float de = k > 0U ? (e - prev_e) / DT : 0.0F;
        if (adaptive) {
            float features[6];
            float teacher[3];
            float proposed[3] = {0.0F, 0.0F, 0.0F};
            features_from(e, de, integ, u_prev, t, features);
            ap_teacher(features, teacher);
            int status = ap_step(&mlp, features, teacher, proposed, 0.05F);
            float delta[3];
            for (int i = 0; i < 3; ++i) {
                const int wrong_sign = proposed[i] * teacher[i] < 0.0F && fabsf(teacher[i]) > 1.0e-5F;
                const int bad = status != 0 || !isfinite(proposed[i]) ||
                                fabsf(proposed[i]) > 0.02F || wrong_sign;
                delta[i] = bad ? teacher[i] : proposed[i];
            }
            kp = ap_clampf(kp + delta[0], KP_MIN, KP_MAX);
            ki = ap_clampf(ki + delta[1], KI_MIN, KI_MAX);
            kd = ap_clampf(kd + delta[2], KD_MIN, KD_MAX);
        }
        const float u_raw = kp * e + ki * integ + kd * de;
        const float u = ap_clampf(u_raw, -U_LIMIT, U_LIMIT);
        if (fabsf(u) < 1.0F) {
            integ += e * DT;
        }
        if (u > DEADBAND) {
            actuator_dir = 1.0F;
        } else if (u < -DEADBAND) {
            actuator_dir = -1.0F;
        } else if (fabsf(u) < DEADBAND - HYSTERESIS) {
            actuator_dir = 0.0F;
        }
        float power = 0.0F;
        if (actuator_dir > 0.0F) {
            power = fmaxf(0.0F, u - DEADBAND) * P_MAX;
        } else if (actuator_dir < 0.0F) {
            power = fminf(0.0F, u + DEADBAND) * P_MAX;
        }
        const float q_ma = (t_mass - t_air) / R_MA;
        const float q_am = (t_air - ambient) / R_AM;
        t_mass += DT * (power - q_ma) / cm;
        t_air += DT * (q_ma - q_am) / C_A;
        itae += (double)fabsf(e) * (double)t * (double)DT;
        if (fabsf(u) > max_abs_u) {
            max_abs_u = fabsf(u);
        }
        if (fabsf(e) > 0.02F * setpoint) {
            last_out_t = (double)t;
        }
        if (!isfinite(t_air) || fabsf(t_air) > 1.0e4F) {
            diverged = 1;
        }
        if (trace != NULL && scenario == 0) {
            fprintf(trace, "setpoint_step,%s,%u,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                    adaptive ? "adaptive" : "fixed", k, (double)t, (double)setpoint, (double)t_air,
                    (double)u, (double)kp, (double)ki, (double)kd);
        }
        u_prev = u;
        prev_e = e;
    }

    run_metrics out;
    out.itae = itae;
    out.final_abs_error = (double)fabsf(e);
    out.max_abs_u = max_abs_u;
    out.settling_s = last_out_t;
    out.kp = kp;
    out.ki = ki;
    out.kd = kd;
    out.diverged = diverged;
    return out;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <output-dir>\n", argv[0]);
        return 2;
    }
    if (infr_kernel_init() != INFR_OK) {
        fprintf(stderr, "adaptive-thermal: infr_kernel_init failed\n");
        return 1;
    }
    if (infr_kernel_set_tier(INFR_TIER_SCALAR) != INFR_OK) {
        fprintf(stderr, "adaptive-thermal: infr_kernel_set_tier failed\n");
        return 1;
    }
    char path[1024];
    if (snprintf(path, sizeof path, "%s/thermal_matrix.csv", argv[1]) >= (int)sizeof path) {
        return 1;
    }
    FILE *matrix = fopen(path, "wb");
    if (matrix == NULL) {
        fprintf(stderr, "adaptive-thermal: cannot write %s\n", path);
        return 1;
    }
    if (snprintf(path, sizeof path, "%s/thermal_trace.csv", argv[1]) >= (int)sizeof path) {
        fclose(matrix);
        return 1;
    }
    FILE *trace = fopen(path, "wb");
    if (trace == NULL) {
        fprintf(stderr, "adaptive-thermal: cannot write %s\n", path);
        fclose(matrix);
        return 1;
    }
    fputs("scenario,controller,itae,final_abs_error,settling_s,max_abs_u,kp,kd,ki,diverged\n",
          matrix);
    fputs("scenario,controller,step,time_s,setpoint,temperature,u,kp,ki,kd\n", trace);

    double worst_ratio = 0.0;
    int worse = 0;
    int any_diverged = 0;
    printf("thermal: 3 scenarios x fixed/adaptive, 63 parameters, dt=%.1f s, %u steps\n",
           (double)DT, STEPS);
    printf("scenario          fixed_ITAE  adaptive_ITAE\n");
    for (int scenario = 0; scenario < 3; ++scenario) {
        run_metrics fixed = simulate(scenario, 0, 0U, trace);
        run_metrics adaptive = simulate(scenario, 1, 2000U + (uint32_t)scenario, trace);
        const run_metrics rows[2] = {fixed, adaptive};
        for (int controller = 0; controller < 2; ++controller) {
            const run_metrics *m = &rows[controller];
            fprintf(matrix, "%s,%s,%.6f,%.6g,%.4f,%.6g,%.6g,%.6g,%.6g,%d\n",
                    scenario_name(scenario), controller == 0 ? "fixed" : "adaptive", m->itae,
                    m->final_abs_error, m->settling_s, m->max_abs_u, (double)m->kp,
                    (double)m->kd, (double)m->ki, m->diverged);
            any_diverged |= m->diverged;
        }
        const double ratio = fixed.itae > 0.0 ? adaptive.itae / fixed.itae : 1.0;
        if (ratio > worst_ratio) {
            worst_ratio = ratio;
        }
        if (ratio > 1.0001 || adaptive.diverged) {
            worse = 1;
        }
        printf("%-16s  %10.2f  %12.2f\n", scenario_name(scenario), fixed.itae, adaptive.itae);
    }
    fclose(matrix);
    fclose(trace);
    printf("worst ITAE ratio adaptive/fixed = %.4f\n", worst_ratio);
    printf("adaptive never worse than fixed: %s\n", (!worse && !any_diverged) ? "yes" : "no");
    return (!worse && !any_diverged) ? 0 : 1;
}
