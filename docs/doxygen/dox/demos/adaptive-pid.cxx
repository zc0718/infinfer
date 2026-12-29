// adaptive-pid.cxx -- APP-1: a PID loop whose three gains are adjusted online
// by a small 6 -> 6 -> 3 graph trained in place from a teacher rule.
//
// The plant, controller, safety clamps and fallback are application code. The
// graph has 63 parameters and runs in INFR_GRAPH_STEP mode: a forward pass
// proposes three gain deltas, a backward pass computes the gradient from the
// teacher target, and one STEP updates the weights. The plant is never
// differentiated through.
//
// Usage: adaptive-pid <output-dir>
// Writes nnpid_matrix.csv (four scenarios x fixed/adaptive) and nnpid_trace.csv
// (the step scenario, for the figure), and prints a short summary.
#include <infinfer/infinfer.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define STEPS 600U
#define DT 0.01F
#define KP_MIN 0.2F
#define KP_MAX 2.5F
#define KI_MIN 0.0F
#define KI_MAX 1.5F
#define KD_MIN 0.0F
#define KD_MAX 0.5F
#define U_LIMIT 1.0F

#include "adaptive-common.hxx"

static const char *scenario_name(int scenario)
{
    static const char *names[4] = {"step", "multi_setpoint", "disturbance", "saturation"};
    return names[scenario];
}

static float scenario_setpoint(int scenario, float t)
{
    switch (scenario) {
    case 0:
        return 1.0F;
    case 1:
        if (t < 2.0F) {
            return 1.0F;
        }
        return t < 4.0F ? -0.5F : 0.8F;
    case 2:
        return 1.0F;
    default:
        return 2.5F;
    }
}

static void features_from(float e, float de, float integ, float u_prev, float t,
                          float features[6])
{
    features[0] = ap_clampf(e / 2.0F, -1.0F, 1.0F);
    features[1] = ap_clampf(de / 20.0F, -1.0F, 1.0F);
    features[2] = ap_clampf(integ / 10.0F, -1.0F, 1.0F);
    features[3] = fabsf(u_prev) >= 0.999F ? 1.0F : 0.0F;
    features[4] = fabsf(features[0]);
    features[5] = ap_clampf(t / (DT * (float)STEPS), 0.0F, 1.0F);
}

static run_metrics simulate(int scenario, int adaptive, uint32_t seed, FILE *trace)
{
    float y = 0.0F;
    float v = 0.0F;
    float integ = 0.0F;
    float prev_e = 0.0F;
    float kp = 1.2F;
    float ki = 0.8F;
    float kd = 0.1F;
    float u_prev = 0.0F;
    double itae = 0.0;
    double max_abs_u = 0.0;
    double last_out_t = 0.0;
    float sp = 0.0F;
    float e = 0.0F;
    int diverged = 0;

    ap_mlp mlp;
    if (adaptive && ap_init(&mlp, seed) != 0) {
        diverged = 1;
    }

    for (uint32_t k = 0U; k < STEPS; ++k) {
        const float t = (float)k * DT;
        sp = scenario_setpoint(scenario, t);
        const float wn = (scenario == 2 && t >= 2.0F) ? 2.2F : 3.0F;
        const float zeta = 0.8F;
        const float plant_gain = wn * wn;
        e = sp - y;
        integ += e * DT;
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
        float u = kp * e + ki * integ + kd * de;
        u = ap_clampf(u, -U_LIMIT, U_LIMIT);
        float plant_u = u;
        if (scenario == 2 && t >= 2.0F && t < 2.05F) {
            plant_u += 0.2F;
        }
        const float acc = -2.0F * zeta * wn * v - wn * wn * y + plant_gain * plant_u;
        v += acc * DT;
        y += v * DT;
        itae += (double)fabsf(e) * (double)t * (double)DT;
        if (fabsf(u) > max_abs_u) {
            max_abs_u = fabsf(u);
        }
        if (fabsf(e) > 0.02F * fabsf(sp)) {
            last_out_t = (double)t;
        }
        if (!isfinite(y) || fabsf(y) > 1.0e4F) {
            diverged = 1;
        }
        if (trace != NULL && scenario == 0) {
            fprintf(trace, "step,%s,%u,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                    adaptive ? "adaptive" : "fixed", k, (double)t, (double)sp, (double)y,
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
    static const ap_demo_config cfg = {
        "adaptive-pid",
        "nnpid",
        "nnpid_matrix.csv",
        "nnpid_trace.csv",
        "scenario,controller,step,time_s,setpoint,output,u,kp,ki,kd\n",
        4,
        DT,
        STEPS,
        1000U,
        simulate,
        scenario_name,
    };
    return ap_run_demo(argc, argv, &cfg);
}
