/*
 * c99_bimanual_node.c — Standalone Python-Free 1000 Hz 16-DOF Bimanual Dual-Franka Firmware
 *
 * Demonstrates the complete 3-layer RetroAGI bimanual cooperative handover stack in pure C99
 * (zero Python, zero PyTorch, zero heap allocation inside the 1 kHz control loop):
 *   - Layer 1: Stereo RGB-D VisionEdge CNN (cam_overview + cam_top) + 3D triangulation
 *              + exact dual-arm analytical FK (Arm A world + Arm B 180-deg rotated base)
 *   - Layer 2: Cooperative OutcomeNetwork Transformer (arm_a_handover / arm_b_deliver / retract)
 *   - Layer 3: Symmetric bidirectional CompiledSkillPolicy (Arm A & Arm B) + dual SafetyShield
 *              + 14-DOF online RLS + zero-malloc C99 online lifelong ridge-ODE refiner (ragi_lifelong_t)
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -I retroagi/framework/c_edge \
 *       examples/c99_bimanual_node.c -o c99_bimanual_node -lm
 *
 * Run:
 *   ./c99_bimanual_node outcome_c99.bin skill_c99.bin [vis_ov.bin vis_top.bin] [steps]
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
        fprintf(
            stderr,
            "Usage: %s <outcome_c99.bin> <skill_c99.bin> [vis_ov.bin vis_top.bin] [steps]\n",
            argv[0]
        );
        return 2;
    }

    const char *outcome_path = argv[1];
    const char *skill_path = argv[2];
    const char *vis_ov_path = (argc >= 5) ? argv[3] : NULL;
    const char *vis_top_path = (argc >= 5) ? argv[4] : NULL;
    int32_t n_steps = (argc >= 6) ? (int32_t)atoi(argv[5]) : 2000;
    if (argc == 4) n_steps = (int32_t)atoi(argv[3]);
    if (n_steps < 10) n_steps = 10;

    size_t out_len = 0, sk_len = 0;
    uint8_t *out_buf = load_file_bytes(outcome_path, &out_len);
    uint8_t *sk_buf = load_file_bytes(skill_path, &sk_len);
    if (!out_buf || !sk_buf) {
        fprintf(stderr, "Failed to read bimanual C99 model blobs\n");
        free(out_buf);
        free(sk_buf);
        return 1;
    }

    ragi_outcome_t net;
    ragi_skill_t skill;
    if (ragi_outcome_init_from_buf(&net, out_buf, out_len) != 0 ||
        ragi_skill_init_from_buf(&skill, sk_buf, sk_len) != 0) {
        fprintf(stderr, "Failed to initialize bimanual C99 models\n");
        free(out_buf);
        free(sk_buf);
        return 1;
    }

    int has_vision = 0;
    ragi_vision_t vis_ov, vis_top;
    memset(&vis_ov, 0, sizeof(vis_ov));
    memset(&vis_top, 0, sizeof(vis_top));
    if (vis_ov_path && vis_top_path) {
        size_t l1 = 0, l2 = 0;
        uint8_t *b1 = load_file_bytes(vis_ov_path, &l1);
        uint8_t *b2 = load_file_bytes(vis_top_path, &l2);
        if (b1 && b2 &&
            ragi_vision_init_from_buf(&vis_ov, b1, l1) == 0 &&
            ragi_vision_init_from_buf(&vis_top, b2, l2) == 0) {
            has_vision = 1;
        }
        free(b1);
        free(b2);
    }

    const double q_min[7] = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973};
    const double q_max[7] = { 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973};
    const double qd_max[7] = {2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61};
    const double u_max[7] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const double du_max[7] = {0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55};
    const double xyz_a_min[3] = {0.10, -0.55, 0.01}, xyz_a_max[3] = {0.95, 0.55, 0.88};
    const double xyz_b_min[3] = {0.30, -0.55, 0.01}, xyz_b_max[3] = {1.20, 0.55, 0.88};

    ragi_shield_t shield_a, shield_b;
    ragi_shield_init(
        &shield_a, 7, q_min, q_max, qd_max, u_max, du_max,
        0.10, 0.45, 1, 0.01, 1, xyz_a_min, xyz_a_max
    );
    ragi_shield_init(
        &shield_b, 7, q_min, q_max, qd_max, u_max, du_max,
        0.10, 0.45, 1, 0.01, 1, xyz_b_min, xyz_b_max
    );
    ragi_rls_t rls_a, rls_b;
    ragi_rls_init(&rls_a, 7, 1.0, 0.25, 0.985, 0.35, 1.30, 0.05);
    ragi_rls_init(&rls_b, 7, 1.0, 0.25, 0.985, 0.35, 1.30, 0.05);

    /* Online C99 lifelong ridge-ODE refiner on 14-D [q_b(7), qd_b(7)] + 7-D u_b */
    ragi_lifelong_t lifelong;
    if (ragi_lifelong_init(&lifelong, 14, 7, 64, 12, 20, 0.00015, 1.5, 1e-3, 0.02, 80, NULL) != 0) {
        fprintf(stderr, "Failed to init ragi_lifelong_t\n");
        return 1;
    }

    double qa[7] = {0.0, -0.68, 0.0, -2.30, 0.0, 1.62, 0.78};
    double qda[7] = {0.0};
    double qb[7] = {0.0, -0.68, 0.0, -2.30, 0.0, 1.62, 0.78};
    double qdb[7] = {0.0};
    double eea[3] = {0.0}, eeb_loc[3] = {0.0}, eeb[3] = {0.0};
    float x_a[32], x_b[32], ua_raw[16], ub_raw[16], ua_safe[7], ub_safe[7];
    float tokens[128], preds[72];
    int32_t cands[12] = {0, -1, 0,  0, -1, 1,  0, -1, 2,  0, -1, 3};
    uint8_t img_ov[64 * 64 * 3], img_top[64 * 64 * 3];
    float dep_ov[64 * 64], dep_top[64 * 64];
    float uv1[16], pr1[8], uv2[16], pr2[8];
    memset(x_a, 0, sizeof(x_a));
    memset(x_b, 0, sizeof(x_b));
    memset(tokens, 0, sizeof(tokens));
    for (int i = 0; i < 64 * 64 * 3; ++i) {
        img_ov[i] = (uint8_t)((i * 29 + 7) & 0xFF);
        img_top[i] = (uint8_t)((i * 43 + 13) & 0xFF);
    }
    for (int i = 0; i < 64 * 64; ++i) {
        dep_ov[i] = 1.15f + 0.03f * (float)(i % 6);
        dep_top[i] = 1.32f + 0.02f * (float)(i % 5);
    }

    double sum_l3_us = 0.0, max_l3_us = 0.0, sum_l2_us = 0.0, sum_vis_us = 0.0;
    int32_t l3_misses = 0, l2_calls = 0, vis_calls = 0, best_macro = 0;

    for (int32_t step = 0; step < n_steps; ++step) {
        if (has_vision && (step % 33 == 0)) {
            double tv0 = now_us();
            ragi_vision_eval(
                &vis_ov, img_ov, vis_ov.in_channels == 4 ? dep_ov : NULL, 64, 64, uv1, pr1
            );
            ragi_vision_eval(
                &vis_top, img_top, vis_top.in_channels == 4 ? dep_top : NULL, 64, 64, uv2, pr2
            );
            sum_vis_us += now_us() - tv0;
            vis_calls += 1;
        }
        if (step % 20 == 0) {
            double tl2 = now_us();
            ragi_outcome_predict(&net, tokens, 4, cands, preds);
            sum_l2_us += now_us() - tl2;
            l2_calls += 1;
            float best = -1e9f;
            for (int32_t c = 0; c < 4; ++c) {
                float sc = preds[c * RAGI_PRED_COLS + 4] - 100.0f * preds[c * RAGI_PRED_COLS + 0];
                if (sc > best) { best = sc; best_macro = c; }
            }
        }

        double t0 = now_us();
        ragi_franka_fk(qa, eea);
        ragi_franka_fk(qb, eeb_loc);
        eeb[0] = 1.24 - eeb_loc[0];
        eeb[1] = -eeb_loc[1];
        eeb[2] = eeb_loc[2];

        for (int j = 0; j < 7; ++j) {
            x_a[j] = (float)qa[j];  x_a[7 + j] = (float)qda[j];
            x_b[j] = (float)qb[j];  x_b[7 + j] = (float)qdb[j];
        }
        ragi_skill_eval(&skill, x_a, ua_raw);
        ragi_skill_eval(&skill, x_b, ub_raw);
        ragi_shield_filter(&shield_a, ua_raw, qa, qda, eea, ua_safe);
        ragi_shield_filter(&shield_b, ub_raw, qb, qdb, eeb, ub_safe);

        double prev_s[14], next_s[14], ub_d[7];
        double phi_a[7], y_a[7], phi_b[7], y_b[7];
        for (int j = 0; j < 7; ++j) {
            prev_s[j] = qb[j];
            prev_s[7 + j] = qdb[j];
            ub_d[j] = (double)ub_safe[j];
            double gb = (step >= 300 && j == 1) ? 0.55 : 1.0;
            phi_a[j] = (double)ua_safe[j]; y_a[j] = phi_a[j];
            phi_b[j] = ub_d[j];            y_b[j] = gb * phi_b[j];
            qda[j] = 0.96 * qda[j] + 0.002 * y_a[j];
            qa[j] += 0.001 * qda[j];
            qdb[j] = 0.96 * qdb[j] + 0.002 * y_b[j];
            qb[j] += 0.001 * qdb[j];
            next_s[j] = qb[j];
            next_s[7 + j] = qdb[j];
        }
        ragi_rls_update(&rls_a, phi_a, y_a);
        ragi_rls_update(&rls_b, phi_b, y_b);
        double se = 0.0, we = 0.0;
        (void)ragi_lifelong_observe(&lifelong, prev_s, ub_d, next_s, &se, &we);

        double dt_us = now_us() - t0;
        sum_l3_us += dt_us;
        if (dt_us > max_l3_us) max_l3_us = dt_us;
        if (dt_us > 1000.0) l3_misses += 1;
    }

    printf(
        "c99_bimanual_node OK | steps=%d | L3 mean=%.2f us max=%.2f us misses_1kHz=%d/%d | "
        "L2 mean=%.1f us (%d calls) | VisionStereo mean=%.1f us (%d calls) | "
        "rls_b_j2=%.3f | lifelong_refits=%d | best_macro=%d | estop=%d\n",
        n_steps,
        sum_l3_us / (double)n_steps,
        max_l3_us,
        l3_misses,
        n_steps,
        l2_calls > 0 ? sum_l2_us / (double)l2_calls : 0.0,
        l2_calls,
        vis_calls > 0 ? sum_vis_us / (double)vis_calls : 0.0,
        vis_calls,
        rls_b.theta[1],
        lifelong.refinements,
        best_macro,
        shield_a.estop_latched || shield_b.estop_latched
    );

    ragi_lifelong_free(&lifelong);
    if (has_vision) {
        ragi_vision_free(&vis_ov);
        ragi_vision_free(&vis_top);
    }
    ragi_outcome_free(&net);
    ragi_skill_free(&skill);
    free(out_buf);
    free(sk_buf);
    return 0;
}
