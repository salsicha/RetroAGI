/*
 * c99_franka_node.c — Standalone Python-Free 1000 Hz Franka Emika Panda Edge Firmware
 *
 * Demonstrates the complete 3-layer RetroAGI control stack in pure portable C99
 * (zero Python, zero PyTorch, zero heap allocation inside the 1 kHz control loop):
 *   - Layer 1: Stereo VisionEdge CNN (ragi_vision_eval) + two-view 3D triangulation
 *              (ragi_triangulate_two_views) + analytical 7-DOF FK (ragi_franka_fk)
 *              + O(1) residual surprise monitor (ragi_surprise_push)
 *   - Layer 2: OutcomeNetwork Transformer macro planner (ragi_outcome_predict, 50 Hz)
 *   - Layer 3: CompiledSkillPolicy (ragi_skill_eval, 1000 Hz) + Hardware SafetyShield
 *              (ragi_shield_filter) + 7-DOF online MultiChannelRLS (ragi_rls_update)
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -I retroagi/framework/c_edge \
 *       examples/c99_franka_node.c -o c99_franka_node -lm
 *
 * Run (after exporting blobs via `python -m retroagi.framework.export_c_edge`):
 *   ./c99_franka_node outcome_c99.bin skill_c99.bin [vision_front_c99.bin vision_side_c99.bin] [steps]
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
            "Usage: %s <outcome_c99.bin> <skill_c99.bin> "
            "[vision_front_c99.bin vision_side_c99.bin] [steps]\n",
            argv[0]
        );
        return 2;
    }

    const char *outcome_path = argv[1];
    const char *skill_path = argv[2];
    const char *vis_f_path = (argc >= 5) ? argv[3] : NULL;
    const char *vis_s_path = (argc >= 5) ? argv[4] : NULL;
    int32_t n_steps = (argc >= 6) ? (int32_t)atoi(argv[5]) : 2000;
    if (argc == 4) n_steps = (int32_t)atoi(argv[3]);
    if (n_steps < 10) n_steps = 10;

    size_t out_len = 0, sk_len = 0;
    uint8_t *out_buf = load_file_bytes(outcome_path, &out_len);
    uint8_t *sk_buf = load_file_bytes(skill_path, &sk_len);
    if (!out_buf || !sk_buf) {
        fprintf(stderr, "Failed to read model binary blobs\n");
        free(out_buf);
        free(sk_buf);
        return 1;
    }

    ragi_outcome_t net;
    ragi_skill_t skill;
    if (ragi_outcome_init_from_buf(&net, out_buf, out_len) != 0 ||
        ragi_skill_init_from_buf(&skill, sk_buf, sk_len) != 0) {
        fprintf(stderr, "Failed to initialize RetroAGI C99 models\n");
        free(out_buf);
        free(sk_buf);
        return 1;
    }

    int has_vision = 0;
    ragi_vision_t vis_f, vis_s;
    memset(&vis_f, 0, sizeof(vis_f));
    memset(&vis_s, 0, sizeof(vis_s));
    if (vis_f_path && vis_s_path) {
        size_t vf_len = 0, vs_len = 0;
        uint8_t *vf_buf = load_file_bytes(vis_f_path, &vf_len);
        uint8_t *vs_buf = load_file_bytes(vis_s_path, &vs_len);
        if (vf_buf && vs_buf &&
            ragi_vision_init_from_buf(&vis_f, vf_buf, vf_len) == 0 &&
            ragi_vision_init_from_buf(&vis_s, vs_buf, vs_len) == 0) {
            has_vision = 1;
        }
        free(vf_buf);
        free(vs_buf);
    }

    /* Franka Emika Panda 7-DOF hardware limits */
    const double q_min[7] = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973};
    const double q_max[7] = { 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973};
    const double qd_max[7] = {2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61};
    const double u_max[7] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const double du_max[7] = {0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55};
    const double xyz_min[3] = {0.10, -0.55, 0.01};
    const double xyz_max[3] = {0.95,  0.55, 0.85};

    ragi_shield_t shield;
    ragi_shield_init(
        &shield, 7, q_min, q_max, qd_max, u_max, du_max,
        0.10, 0.45, 1, 0.01, 1, xyz_min, xyz_max
    );
    ragi_rls_t rls;
    ragi_rls_init(&rls, 7, 1.0, 0.25, 0.985, 0.35, 1.30, 0.05);
    ragi_surprise_t surprise;
    ragi_surprise_init(&surprise, 12, 0.06);

    /* Calibrated stereo camera matrices matching FrankaPandaWorld (64x64) */
    const double K[9] = {77.254834, 0.0, 32.0, 0.0, 77.254834, 32.0, 0.0, 0.0, 1.0};
    const double pos_f[3] = {1.05, 0.28, 0.62};
    const double R_f[9] = {
        -0.4537, -0.5988,  0.6601,
         0.8912, -0.3049,  0.3360,
         0.0000,  0.7406,  0.6719
    };
    const double pos_s[3] = {0.50, -0.68, 0.52};
    const double R_s[9] = {
        1.0, 0.0,    0.0,
        0.0, 0.5603, -0.8283,
        0.0, 0.8283,  0.5603
    };

    /* Pre-allocated loop buffers (zero malloc in 1 kHz loop) */
    double q[7] = {0.0, -0.68, 0.0, -2.30, 0.0, 1.62, 0.78};
    double qd[7] = {0.0};
    double ee[3] = {0.0};
    double puck_xyz[3] = {0.46, 0.0, 0.032};
    float x_skill[64];
    float u_raw[16];
    float u_safe[7];
    float tokens[256];
    int32_t cands[24];
    float preds[72];
    uint8_t frame_f[64 * 64 * 3];
    uint8_t frame_s[64 * 64 * 3];
    float depth_f[64 * 64];
    float depth_s[64 * 64];
    float uv_f[16], pr_f[8], uv_s[16], pr_s[8];

    memset(x_skill, 0, sizeof(x_skill));
    memset(tokens, 0, sizeof(tokens));
    for (int i = 0; i < 64 * 64 * 3; ++i) {
        frame_f[i] = (uint8_t)((i * 37 + 19) & 0xFF);
        frame_s[i] = (uint8_t)((i * 53 + 11) & 0xFF);
    }
    for (int i = 0; i < 64 * 64; ++i) {
        depth_f[i] = 0.75f + 0.05f * (float)(i % 7);
        depth_s[i] = 0.80f + 0.04f * (float)(i % 5);
    }
    int32_t n_cands = 4;
    for (int32_t c = 0; c < n_cands; ++c) {
        cands[c * 3 + 0] = 0;
        cands[c * 3 + 1] = -1;
        cands[c * 3 + 2] = c;
    }

    double sum_l3_us = 0.0, max_l3_us = 0.0;
    double sum_l2_us = 0.0, sum_vis_us = 0.0;
    int32_t l3_misses = 0, l2_calls = 0, vis_calls = 0;
    int32_t best_macro = 0;

    for (int32_t step = 0; step < n_steps; ++step) {
        /* 1. Vision + Triangulation at 30 Hz (every 33 ticks) */
        if (has_vision && (step % 33 == 0)) {
            double tv0 = now_us();
            ragi_vision_eval(
                &vis_f, frame_f, vis_f.in_channels == 4 ? depth_f : NULL, 64, 64, uv_f, pr_f
            );
            ragi_vision_eval(
                &vis_s, frame_s, vis_s.in_channels == 4 ? depth_s : NULL, 64, 64, uv_s, pr_s
            );
            ragi_triangulate_two_views(
                (double)uv_f[0], (double)uv_f[1], K, pos_f, R_f,
                (double)uv_s[0], (double)uv_s[1], K, pos_s, R_s,
                puck_xyz
            );
            sum_vis_us += now_us() - tv0;
            vis_calls += 1;
        }

        /* 2. Layer 2 OutcomeNetwork macro choice at 50 Hz (every 20 ticks) */
        if (step % 20 == 0) {
            double tl2 = now_us();
            ragi_outcome_predict(&net, tokens, n_cands, cands, preds);
            sum_l2_us += now_us() - tl2;
            l2_calls += 1;
            float best_val = -1e9f;
            for (int32_t c = 0; c < n_cands; ++c) {
                float p_die = preds[c * RAGI_PRED_COLS + 0];
                float p_prog = preds[c * RAGI_PRED_COLS + 4];
                float score = p_prog - 100.0f * p_die;
                if (score > best_val) { best_val = score; best_macro = c; }
            }
        }

        /* 3. Layer 3 hard real-time 1000 Hz loop: FK + Skill + SafetyShield + RLS + Surprise */
        double t0 = now_us();
        ragi_franka_fk(q, ee);
        for (int j = 0; j < 7; ++j) {
            x_skill[j] = (float)q[j];
            x_skill[7 + j] = (float)qd[j];
        }
        x_skill[14] = (float)ee[0];
        x_skill[15] = (float)ee[1];
        x_skill[16] = (float)ee[2];

        ragi_skill_eval(&skill, x_skill, u_raw);
        ragi_shield_filter(&shield, u_raw, q, qd, ee, u_safe);

        /* Online 7-DOF actuator gain RLS + O(1) surprise monitor */
        double phi[7], y_obs[7];
        double res_norm = 0.0;
        for (int j = 0; j < 7; ++j) {
            double gain_true = (j == 2) ? 0.65 : 1.0; /* simulated 35% joint-3 torque drop */
            phi[j] = (double)u_safe[j];
            y_obs[j] = gain_true * phi[j];
            double r = fabs(y_obs[j] - rls.theta[j] * phi[j]);
            res_norm += r;
            qd[j] = 0.96 * qd[j] + 0.002 * y_obs[j];
            q[j] += 0.001 * qd[j];
        }
        ragi_rls_update(&rls, phi, y_obs);
        double mean_res = 0.0;
        (void)ragi_surprise_push(&surprise, res_norm / 7.0, &mean_res);

        double dt_us = now_us() - t0;
        sum_l3_us += dt_us;
        if (dt_us > max_l3_us) max_l3_us = dt_us;
        if (dt_us > 1000.0) l3_misses += 1;
    }

    printf(
        "c99_franka_node OK | steps=%d | L3 mean=%.2f us max=%.2f us misses_1kHz=%d/%d | "
        "L2 mean=%.1f us (%d calls) | VisionStereo mean=%.1f us (%d calls) | "
        "ee=(%.3f,%.3f,%.3f) | rls_j3=%.3f | best_macro=%d | estop=%d\n",
        n_steps,
        sum_l3_us / (double)n_steps,
        max_l3_us,
        l3_misses,
        n_steps,
        l2_calls > 0 ? sum_l2_us / (double)l2_calls : 0.0,
        l2_calls,
        vis_calls > 0 ? sum_vis_us / (double)vis_calls : 0.0,
        vis_calls,
        ee[0], ee[1], ee[2],
        rls.theta[2],
        best_macro,
        shield.estop_latched
    );

    if (has_vision) {
        ragi_vision_free(&vis_f);
        ragi_vision_free(&vis_s);
    }
    ragi_outcome_free(&net);
    ragi_skill_free(&skill);
    free(out_buf);
    free(sk_buf);
    return 0;
}
