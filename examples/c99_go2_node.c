/*
 * c99_go2_node.c — Standalone Python-Free 1000 Hz Unitree Go2 Quadruped Edge Firmware
 *
 * Demonstrates the complete 3-layer RetroAGI quadruped control stack in pure C99
 * (zero Python, zero PyTorch, zero heap allocation in the 500-1000 Hz control loop):
 *   - Layer 1: LowState (IMU + 12-DOF joint encoders) + O(1) residual surprise monitor
 *   - Layer 2: OutcomeNetwork Transformer gait/recovery macro planner (25-50 Hz)
 *   - Layer 3: 12-DOF CompiledSkillPolicy + Hardware SafetyShield + 12-ch RLS fault ID
 *              -> LowCmd joint PD torques
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -I retroagi/framework/c_edge \
 *       examples/c99_go2_node.c -o c99_go2_node -lm
 *
 * Run:
 *   ./c99_go2_node outcome_c99.bin skill_c99.bin [steps]
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define RETROAGI_EDGE_IMPLEMENTATION
#include "retroagi_edge.h"

static uint8_t *load_file_bytes(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <outcome_c99.bin> <skill_c99.bin> [steps]\n", argv[0]);
        return 2;
    }

    const char *outcome_path = argv[1];
    const char *skill_path = argv[2];
    int32_t n_steps = (argc >= 4) ? (int32_t)atoi(argv[3]) : 2000;
    if (n_steps < 10) n_steps = 10;

    size_t out_len = 0, sk_len = 0;
    uint8_t *out_buf = load_file_bytes(outcome_path, &out_len);
    uint8_t *sk_buf = load_file_bytes(skill_path, &sk_len);
    if (!out_buf || !sk_buf) {
        fprintf(stderr, "Failed to read Go2 C99 model blobs\n");
        free(out_buf);
        free(sk_buf);
        return 1;
    }

    ragi_outcome_t net;
    ragi_skill_t skill;
    if (ragi_outcome_init_from_buf(&net, out_buf, out_len) != 0 ||
        ragi_skill_init_from_buf(&skill, sk_buf, sk_len) != 0) {
        fprintf(stderr, "Failed to initialize Go2 C99 models\n");
        free(out_buf);
        free(sk_buf);
        return 1;
    }

    /* Unitree Go2 12-DOF hardware limits (FR, FL, RR, RL: hip, thigh, calf) */
    const double q_min[12] = {
        -0.80, -0.50, -2.50, -0.80, -0.50, -2.50,
        -0.80, -0.50, -2.50, -0.80, -0.50, -2.50
    };
    const double q_max[12] = {
         0.80,  2.80, -0.85,  0.80,  2.80, -0.85,
         0.80,  2.80, -0.85,  0.80,  2.80, -0.85
    };
    const double qd_max[12] = {
        18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
        18.0, 18.0, 18.0, 18.0, 18.0, 18.0
    };
    const double u_max[12] = {
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0
    };
    const double du_max[12] = {
        0.75, 0.75, 0.75, 0.75, 0.75, 0.75,
        0.75, 0.75, 0.75, 0.75, 0.75, 0.75
    };

    ragi_shield_t shield;
    ragi_shield_init(
        &shield, 12, q_min, q_max, qd_max, u_max, du_max,
        0.08, 0.40, 0, 0.0, 0, NULL, NULL
    );
    ragi_rls_t rls;
    ragi_rls_init(&rls, 12, 1.0, 0.25, 0.985, 0.35, 1.30, 0.05);
    ragi_surprise_t surprise;
    ragi_surprise_init(&surprise, 16, 0.08);

    double q[12] = {
        0.0, 0.80, -1.55, 0.0, 0.80, -1.55,
        0.0, 0.80, -1.55, 0.0, 0.80, -1.55
    };
    double qd[12] = {0.0};
    float x_skill[128];
    float u_raw[16];
    float u_safe[12];
    float tokens[256];
    int32_t cands[24];
    float preds[72];
    memset(x_skill, 0, sizeof(x_skill));
    memset(tokens, 0, sizeof(tokens));
    int32_t n_cands = 4;
    for (int32_t c = 0; c < n_cands; ++c) {
        cands[c * 3 + 0] = 0;
        cands[c * 3 + 1] = -1;
        cands[c * 3 + 2] = c;
    }

    double sum_l3_us = 0.0, max_l3_us = 0.0, sum_l2_us = 0.0;
    int32_t l3_misses = 0, l2_calls = 0, best_macro = 0;

    for (int32_t step = 0; step < n_steps; ++step) {
        if (step % 25 == 0) {
            double tl2 = now_us();
            ragi_outcome_predict(&net, tokens, n_cands, cands, preds);
            sum_l2_us += now_us() - tl2;
            l2_calls += 1;
            float best_val = -1e9f;
            for (int32_t c = 0; c < n_cands; ++c) {
                float score = preds[c * RAGI_PRED_COLS + 4] - 100.0f * preds[c * RAGI_PRED_COLS + 0];
                if (score > best_val) { best_val = score; best_macro = c; }
            }
        }

        double t0 = now_us();
        for (int j = 0; j < 12; ++j) {
            x_skill[j] = (float)q[j];
            x_skill[12 + j] = (float)qd[j];
        }
        ragi_skill_eval(&skill, x_skill, u_raw);
        ragi_shield_filter(&shield, u_raw, q, qd, NULL, u_safe);

        /* Online 12-DOF leg actuator gain ID (simulate 40% FR-calf weakening after step 500) */
        double phi[12], y_obs[12];
        double res_sum = 0.0;
        for (int j = 0; j < 12; ++j) {
            double g_true = (step >= 500 && j == 2) ? 0.60 : 1.0;
            phi[j] = (double)u_safe[j];
            y_obs[j] = g_true * phi[j];
            res_sum += fabs(y_obs[j] - rls.theta[j] * phi[j]);
            qd[j] = 0.95 * qd[j] + 0.002 * y_obs[j];
            q[j] += 0.001 * qd[j];
        }
        ragi_rls_update(&rls, phi, y_obs);
        double mean_res = 0.0;
        (void)ragi_surprise_push(&surprise, res_sum / 12.0, &mean_res);

        double dt_us = now_us() - t0;
        sum_l3_us += dt_us;
        if (dt_us > max_l3_us) max_l3_us = dt_us;
        if (dt_us > 1000.0) l3_misses += 1;
    }

    printf(
        "c99_go2_node OK | steps=%d | L3 mean=%.2f us max=%.2f us misses_1kHz=%d/%d | "
        "L2 mean=%.1f us (%d calls) | rls_fr_calf=%.3f | best_macro=%d | estop=%d\n",
        n_steps,
        sum_l3_us / (double)n_steps,
        max_l3_us,
        l3_misses,
        n_steps,
        l2_calls > 0 ? sum_l2_us / (double)l2_calls : 0.0,
        l2_calls,
        rls.theta[2],
        best_macro,
        shield.estop_latched
    );

    ragi_outcome_free(&net);
    ragi_skill_free(&skill);
    free(out_buf);
    free(sk_buf);
    return 0;
}
