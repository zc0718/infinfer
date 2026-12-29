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
    if (argc != 2) {
        fprintf(stderr, "usage: %s <output-dir>\n", argv[0]);
        return 2;
    }
    if (infr_kernel_init() != INFR_OK) {
        fprintf(stderr, "adaptive-pid: infr_kernel_init failed\n");
        return 1;
    }
    if (infr_kernel_set_tier(INFR_TIER_SCALAR) != INFR_OK) {
        fprintf(stderr, "adaptive-pid: infr_kernel_set_tier failed\n");
        return 1;
    }

    char path[1024];
    if (snprintf(path, sizeof path, "%s/nnpid_matrix.csv", argv[1]) >= (int)sizeof path) {
        return 1;
    }
    FILE *matrix = fopen(path, "wb");
    if (matrix == NULL) {
        fprintf(stderr, "adaptive-pid: cannot write %s\n", path);
        return 1;
    }
    if (snprintf(path, sizeof path, "%s/nnpid_trace.csv", argv[1]) >= (int)sizeof path) {
        fclose(matrix);
        return 1;
    }
    FILE *trace = fopen(path, "wb");
    if (trace == NULL) {
        fprintf(stderr, "adaptive-pid: cannot write %s\n", path);
        fclose(matrix);
        return 1;
    }
    fputs("scenario,controller,itae,final_abs_error,settling_s,max_abs_u,kp,kd,ki,diverged\n",
          matrix);
    fputs("scenario,controller,step,time_s,setpoint,output,u,kp,ki,kd\n", trace);

    double worst_ratio = 0.0;
    int worse = 0;
    int any_diverged = 0;
    printf("nnpid: 4 scenarios x fixed/adaptive, 63 parameters, dt=%.2f s, %u steps\n",
           (double)DT, STEPS);
    printf("scenario          fixed_ITAE  adaptive_ITAE\n");
    for (int scenario = 0; scenario < 4; ++scenario) {
        run_metrics fixed = simulate(scenario, 0, 0U, trace);
        run_metrics adaptive = simulate(scenario, 1, 1000U + (uint32_t)scenario, trace);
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
    printf("adaptive never worse than fixed: %s\n",
           (!worse && !any_diverged) ? "yes" : "no");
    return (!worse && !any_diverged) ? 0 : 1;
}
