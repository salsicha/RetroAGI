"""1000 Hz C99 Edge Runtime Bit-Exact Parity, Zero-GC Latency & Closed-Loop Benchmark.

1. Compiles ``retroagi/framework/c_edge/retroagi_edge.h`` with ``gcc -O3 -march=native``.
2. Verifies bit-exact parity (< 1e-5) of Layer 2 ``OutcomeNetwork``, Layer 3
   ``CompiledSkillPolicy`` (``pick_skill`` & ``fast_skill``), and ``SafetyShield``
   on both Franka Panda v3 and Unitree Go2 v2.
3. Compiles and executes a standalone zero-Python C99 binary measuring 10,000-tick
   Layer 3 (skill + SafetyShield + RLS) and 2,000-pass Layer 2 Transformer latency
   (mean, p99, p99.9, max in microseconds) against a 1000 Hz (1000 us) deadline.
4. Runs closed-loop real MuJoCo Franka ``PickPlace`` (10 seeds) powered by the
   native C99 ``COutcomePredictor`` & ``CSkillRunner`` with ``"torch" not in sys.modules``.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from retroagi.domains.franka_panda.real import make_franka_safety_limits
from retroagi.framework import registry
from retroagi.framework.agent import Agent
from retroagi.framework.edge_runtime import NumPyOutcomePredictor
from retroagi.framework.export_c_edge import (
    HEADER_PATH,
    CLifelongAdapter,
    COutcomePredictor,
    CSafetyShield,
    CSkillRunner,
    compile_c_edge_library,
    pack_outcome_binary,
    pack_skill_binary,
)
from retroagi.framework.fast_skill import CompiledSkillPolicy
from retroagi.framework.language import MissionExecutor
from retroagi.framework.play import play
from retroagi.framework.robot_bridge import SafetyShield

C_BENCH_SRC = r"""
#define _POSIX_C_SOURCE 200809L
#define RETROAGI_EDGE_IMPLEMENTATION
#include "retroagi_edge.h"
#include <stdio.h>
#include <time.h>

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    *out_len = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    return buf;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    size_t sk_len = 0, out_len = 0;
    uint8_t *sk_buf = read_file(argv[1], &sk_len);
    uint8_t *out_buf = read_file(argv[2], &out_len);
    int dof = atoi(argv[3]);
    if (!sk_buf || !out_buf) return 3;

    ragi_skill_t sk;
    ragi_outcome_t net;
    if (ragi_skill_init_from_buf(&sk, sk_buf, sk_len) != 0) return 4;
    if (ragi_outcome_init_from_buf(&net, out_buf, out_len) != 0) return 5;

    ragi_shield_t sh;
    double qmin[32], qmax[32], qdmax[32], umax[32], dumax[32], q[32], qd[32], phi[32], y[32];
    for (int i = 0; i < dof; ++i) {
        qmin[i] = -2.8; qmax[i] = 2.8; qdmax[i] = 2.5; umax[i] = 1.0; dumax[i] = 0.55;
        q[i] = 0.1 * (i - 2); qd[i] = 0.05; phi[i] = 0.2; y[i] = 0.18;
    }
    ragi_shield_init(&sh, dof, qmin, qmax, qdmax, umax, dumax, 0.08, 3.5, 0, 0.0, 0, NULL, NULL);
    ragi_rls_t rls;
    ragi_rls_init(&rls, dof, 1.0, 0.04, 0.985, 0.78, 1.25, 1e-3);

    float x[128] = {0}, u_raw[32] = {0}, u_safe[32] = {0};
    for (int i = 0; i < sk.in_dim; ++i) x[i] = 0.05f * (float)((i % 7) - 3);

    /* Warmup */
    for (int i = 0; i < 200; ++i) {
        ragi_skill_eval(&sk, x, u_raw);
        ragi_shield_filter(&sh, u_raw, q, qd, NULL, u_safe);
        ragi_rls_update(&rls, phi, y);
    }

    const int N_L3 = 10000;
    double *t_l3 = (double *)malloc((size_t)N_L3 * sizeof(double));
    int misses_1khz = 0;
    double sum_l3 = 0.0;
    for (int i = 0; i < N_L3; ++i) {
        x[0] = 0.01f * (float)(i & 15);
        double t0 = now_us();
        ragi_skill_eval(&sk, x, u_raw);
        ragi_shield_filter(&sh, u_raw, q, qd, NULL, u_safe);
        ragi_rls_update(&rls, phi, y);
        double dt = now_us() - t0;
        t_l3[i] = dt;
        sum_l3 += dt;
        if (dt > 1000.0) misses_1khz++;
    }
    qsort(t_l3, (size_t)N_L3, sizeof(double), cmp_double);

    float toks[512] = {0};
    int32_t cands[24];
    for (int i = 0; i < 8; ++i) { cands[i * 3 + 0] = 0; cands[i * 3 + 1] = -1; cands[i * 3 + 2] = i; }
    float preds[72];
    int n_cands = net.members[0].groups[0].heads < 8 ? net.members[0].groups[0].heads : 8;
    for (int i = 0; i < 50; ++i) ragi_outcome_predict(&net, toks, n_cands, cands, preds);

    const int N_L2 = 2000;
    double *t_l2 = (double *)malloc((size_t)N_L2 * sizeof(double));
    double sum_l2 = 0.0;
    for (int i = 0; i < N_L2; ++i) {
        toks[0] = 0.01f * (float)(i & 15);
        double t0 = now_us();
        ragi_outcome_predict(&net, toks, n_cands, cands, preds);
        double dt = now_us() - t0;
        t_l2[i] = dt;
        sum_l2 += dt;
    }
    qsort(t_l2, (size_t)N_L2, sizeof(double), cmp_double);

    printf("{\"l3_mean_us\": %.2f, \"l3_p99_us\": %.2f, \"l3_p999_us\": %.2f, \"l3_max_us\": %.2f, "
           "\"l3_1khz_misses\": %d, \"l2_mean_us\": %.2f, \"l2_p99_us\": %.2f, \"l2_max_us\": %.2f}\n",
           sum_l3 / N_L3, t_l3[(int)(N_L3 * 0.99)], t_l3[(int)(N_L3 * 0.999)], t_l3[N_L3 - 1],
           misses_1khz, sum_l2 / N_L2, t_l2[(int)(N_L2 * 0.99)], t_l2[N_L2 - 1]);

    free(t_l3); free(t_l2);
    ragi_skill_free(&sk); ragi_outcome_free(&net);
    free(sk_buf); free(out_buf);
    return 0;
}
"""


def run_standalone_c_bench(skill_json: str, outcome_npz: str, dof: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sk_bin = td_p / "skill.bin"
        out_bin = td_p / "outcome.bin"
        c_file = td_p / "bench.c"
        exe = td_p / "bench_c99"
        sk_bin.write_bytes(pack_skill_binary(skill_json))
        out_bin.write_bytes(pack_outcome_binary(outcome_npz))
        c_file.write_text(C_BENCH_SRC)
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O3",
                "-march=native",
                "-I",
                str(HEADER_PATH.parent),
                str(c_file),
                "-o",
                str(exe),
                "-lm",
            ],
            check=True,
        )
        res = subprocess.run(
            [str(exe), str(sk_bin), str(out_bin), str(dof)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(res.stdout.strip())


def main() -> int:
    compile_c_edge_library(force=True)
    report = {}

    # 1. Bit-exact parity checks on Franka Panda, Unitree Go2 & Bimanual Dual-Franka
    for dname, sk_path, edge_path, dof, p_kind in (
        (
            "franka_panda",
            "artifacts/franka_panda/pick_skill.json",
            "artifacts/franka_panda/outcome_edge.npz",
            7,
            "level",
        ),
        (
            "unitree_go2",
            "artifacts/unitree_go2/fast_skill.json",
            "artifacts/unitree_go2/outcome_edge.npz",
            12,
            "level",
        ),
        (
            "bimanual_franka",
            "artifacts/bimanual_franka/pick_skill.json",
            "artifacts/bimanual_franka/outcome_edge.npz",
            14,
            "handover",
        ),
    ):
        if not Path(edge_path).exists():
            continue
        dom = registry.load(dname)
        bw = dom.practice(1, p_kind)
        st = dom.truth_source().read(bw)
        cands = dom.space.candidates(st)

        py_out = NumPyOutcomePredictor.load(edge_path, dom.space).predict(st, cands)
        c_pred = COutcomePredictor(edge_path, dom.space)
        c_out = c_pred.predict(st, cands)
        mask = np.isfinite(py_out)
        out_diff = float(np.max(np.abs(py_out[mask] - c_out[mask])))

        py_sk = CompiledSkillPolicy.load(sk_path)
        c_sk = CSkillRunner(py_sk)
        rng = np.random.default_rng(0)
        sk_diffs = []
        for _ in range(32):
            x = rng.normal(0.0, 1.0, py_sk.w1.shape[0]).astype(np.float32)
            sk_diffs.append(float(np.max(np.abs(py_sk.act(x) - c_sk.act(x)))))
        c_sk.close()
        c_pred.close()

        # Pure standalone C99 10,000-tick 1 kHz timing (zero Python!)
        c_timing = run_standalone_c_bench(sk_path, edge_path, dof)
        report[dname] = {
            "outcome_max_abs_diff": float(f"{out_diff:.2e}"),
            "skill_max_abs_diff": float(f"{max(sk_diffs):.2e}"),
            "c99_standalone": c_timing,
        }

    # 2. SafetyShield parity check (Franka 7-DOF)
    lim = make_franka_safety_limits()
    py_sh = SafetyShield(lim)
    c_sh = CSafetyShield(lim)
    rng = np.random.default_rng(7)
    sh_diffs = []
    for _ in range(50):
        u = rng.uniform(-1.5, 1.5, 7).astype(np.float32)
        q = rng.uniform(-2.7, 2.7, 7)
        qd = rng.uniform(-2.5, 2.5, 7)
        ee = np.array([0.5, 0.0, 0.12])
        sh_diffs.append(
            float(np.max(np.abs(py_sh.filter(u, q, qd, ee) - c_sh.filter(u, q, qd, ee))))
        )
    c_sh.close()
    report["safety_shield_max_abs_diff"] = float(f"{max(sh_diffs):.2e}")

    # 3. Closed-loop real MuJoCo Franka PickPlace (10 seeds) powered by C99 Layer 2 + Layer 3!
    dom_f = registry.load("franka_panda").using(controller="distilled")
    c_pred_f = COutcomePredictor("artifacts/franka_panda/outcome_edge.npz", dom_f.space)
    c_pick = CSkillRunner("artifacts/franka_panda/pick_skill.json")
    orig_ctrl = dom_f.controller

    def _c_controller():
        ctrl = orig_ctrl()
        ctrl._pick_exec = c_pick  # execute Layer 3 pick skill directly in C99!
        return ctrl

    dom_f.controller = _c_controller
    mc_c99 = lambda mode: dom_f.chooser(c_pred_f, mode)  # noqa: E731
    ex = MissionExecutor(dom_f, mc_c99)
    ok = 0
    mds = []
    for s in range(10):
        w = dom_f.real_world("PickPlace")
        w.reset(seed=s)
        ex.run(
            w,
            dom_f.source("memory", "PickPlace"),
            "pick up the blue puck and lift it over the barrier onto the green pad",
            max_total_steps=180,
            default_step_budget=180,
        )
        ok += int(w.finished)
        mds.append(w.min_dist * 100.0)
        w.close()
    c_pred_f.close()
    c_pick.close()
    report["c99_closed_loop_franka_pickplace"] = {
        "finished": f"{ok}/10",
        "mean_min_d_cm": round(float(np.mean(mds)), 2),
    }

    # 4. Closed-loop real MuJoCo Unitree Go2 (HardwareReal & SlipperyPush, 5 seeds each, C99 L2 + L3!)
    dom_g = registry.load("unitree_go2").using(controller="distilled")
    c_pred_g = COutcomePredictor("artifacts/unitree_go2/outcome_edge.npz", dom_g.space)
    c_fast_g = CSkillRunner("artifacts/unitree_go2/fast_skill.json")
    orig_g_ctrl = dom_g.controller

    def _c_go2_ctrl():
        ctrl = orig_g_ctrl()
        ctrl.fast_skill = c_fast_g
        return ctrl

    for lvl in ("HardwareReal", "SlipperyPush"):
        surv = 0
        xs = []
        scores = []
        for s in range(5):
            w = dom_g.real_world(lvl)
            w.reset(seed=s)
            src = dom_g.source("memory", lvl)
            agent = Agent(src, lambda m: dom_g.chooser(c_pred_g, m), _c_go2_ctrl, dom_g.idle)
            agent.reset(s, "run")
            play(w, agent, 250)
            surv += int(not w.died)
            xs.append(float(w.obs[0]))
            scores.append(float(w.score))
            w.close()
        report[f"c99_closed_loop_go2_{lvl.lower()}"] = {
            "survived": f"{surv}/5",
            "mean_x_m": round(float(np.mean(xs)), 2),
            "mean_score": round(float(np.mean(scores)), 1),
        }
    c_pred_g.close()
    c_fast_g.close()

    # 5. Closed-loop real 16-DOF MuJoCo Bimanual Dual-Franka Handover (5 seeds, C99 L2 + dual L3!)
    if Path("artifacts/bimanual_franka/outcome_edge.npz").exists():
        dom_b = registry.load("bimanual_franka")
        c_pred_b = COutcomePredictor("artifacts/bimanual_franka/outcome_edge.npz", dom_b.space)
        c_pick_b = CSkillRunner("artifacts/bimanual_franka/pick_skill.json")
        orig_b_ctrl = dom_b.controller

        def _c_bi_ctrl():
            ctrl = orig_b_ctrl()
            ctrl._pick_a = c_pick_b
            ctrl._pick_b = c_pick_b
            return ctrl

        ho = fin = died = 0
        for s in range(5):
            w = dom_b.real_world("Handover")
            w.reset(seed=s)
            src = dom_b.source("memory", "Handover")
            agent = Agent(src, lambda m: dom_b.chooser(c_pred_b, m), _c_bi_ctrl, dom_b.idle)
            agent.reset(s, "handover")
            play(w, agent, 400)
            ho += int(w.handover_reached or w.finished or float(w.obs[34]) > 0.56)
            fin += int(w.finished)
            died += int(w.died)
            w.close()
        c_pred_b.close()
        c_pick_b.close()
        report["c99_closed_loop_bimanual_handover"] = {
            "handovers": f"{ho}/5",
            "finished": f"{fin}/5",
            "died": f"{died}/5",
        }

    # 6. C99 online lifelong ridge-ODE refiner (ragi_lifelong_t) parity & microsecond timing
    import time

    rng_ll = np.random.default_rng(19)
    obs_d, act_d = 14, 7
    f_d = obs_d + act_d + 1
    w_true = rng_ll.normal(0.0, 0.08, (f_d, obs_d))
    w_prior = np.zeros((f_d, obs_d), dtype=np.float64)
    c_ll = CLifelongAdapter(
        obs_d,
        act_d,
        cap=64,
        window=8,
        min_buffer=24,
        baseline_err=0.005,
        threshold_ratio=1.5,
        ridge=1e-3,
        prior_weight=0.05,
        cooldown=20,
        w_prior=w_prior,
    )
    Xs_ll, Ys_ll = [], []
    for _ in range(36):
        o = rng_ll.normal(0.0, 0.5, obs_d)
        u = rng_ll.normal(0.0, 0.5, act_d)
        xf = np.concatenate([o, u, [1.0]])
        dy = xf @ w_true
        Xs_ll.append(xf)
        Ys_ll.append(dy)
        c_ll.observe(o, u, o + dy)
    t_rf0 = time.perf_counter()
    for _ in range(100):
        c_ll.refit()
    refit_us = (time.perf_counter() - t_rf0) * 1e6 / 100.0
    X_m = np.stack(Xs_ll)
    Y_m = np.stack(Ys_ll)
    pw = 0.05 * len(X_m)
    w_np = np.linalg.solve(X_m.T @ X_m + (1e-3 + pw) * np.eye(f_d), X_m.T @ Y_m + pw * w_prior)
    ll_diff = float(np.max(np.abs(c_ll.weights() - w_np)))
    ll_refs = c_ll.refinements
    c_ll.close()
    report["c99_lifelong_ode_refiner"] = {
        "max_abs_diff_vs_numpy": float(f"{ll_diff:.2e}"),
        "refit_mean_us": round(refit_us, 1),
        "auto_refinements": ll_refs,
    }
    report["torch_in_sys_modules"] = "torch" in sys.modules
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
