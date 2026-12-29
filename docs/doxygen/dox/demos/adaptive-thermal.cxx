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

#include "adaptive-common.hxx"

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
    static const ap_demo_config cfg = {
        "adaptive-thermal",
        "thermal",
        "thermal_matrix.csv",
        "thermal_trace.csv",
        "scenario,controller,step,time_s,setpoint,temperature,u,kp,ki,kd\n",
        3,
        DT,
        STEPS,
        2000U,
        simulate,
        scenario_name,
    };
    return ap_run_demo(argc, argv, &cfg);
}
