/*
 * retroagi_edge.h — Zero-dependency C99/C++17 header-only 1000 Hz Edge Runtime
 * for RetroAGI (Layer 2 OutcomeNetwork Transformer + Layer 3 CompiledSkillPolicy
 * + Layer 3 MultiChannelRLS + Hardware SafetyShield).
 *
 * Design guarantees for hard real-time embedded robotics (Franka FCI 1 kHz,
 * Unitree Go2 500 Hz, RT-PREEMPT Linux, Jetson, MCU):
 *   - Pure C99 + standard <math.h> only (zero heap allocation in hot loops).
 *   - Bit-exact (< 1e-5 max abs diff) parity with Python edge_runtime.py & PyTorch.
 *   - Single-header STB style: define RETROAGI_EDGE_IMPLEMENTATION in one C/C++ TU.
 */

#ifndef RETROAGI_EDGE_H
#define RETROAGI_EDGE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAGI_MAX_GROUPS 16
#define RAGI_MAX_LAYERS 8
#define RAGI_MAX_KINDS 32
#define RAGI_MAX_TOKENS 64
#define RAGI_PRED_COLS 9
#define RAGI_AFTER_COL 8

/* ======================== Layer 3: CompiledSkillPolicy ======================== */

typedef struct {
    int32_t in_dim;
    int32_t h1_dim;
    int32_t h2_dim;
    int32_t out_dim;
    int32_t mode;       /* 0 = continuous (tanh * out_scale), 1 = discrete (logits) */
    int32_t activation; /* 0 = relu, 1 = tanh */
    int32_t chunk_len;
    float out_scale;
    const float *x_mean;
    const float *x_std;
    const float *w1; /* [in_dim, h1_dim] row-major */
    const float *b1; /* [h1_dim] */
    const float *w2; /* [h1_dim, h2_dim] row-major (NULL if h2_dim == 0) */
    const float *b2; /* [h2_dim] */
    const float *w3; /* [last_h, out_dim] row-major */
    const float *b3; /* [out_dim] */
    float *scratch;  /* pre-allocated scratch buffer (h1_dim + h2_dim + in_dim) */
} ragi_skill_t;

/* ======================== Layer 3: Hardware SafetyShield ======================== */

typedef struct {
    int32_t dof;
    double q_margin;
    double boundary_kd;
    int32_t has_z_min;
    double z_min;
    int32_t has_xyz_box;
    double xyz_min[3];
    double xyz_max[3];
    double q_min[32];
    double q_max[32];
    double qd_max[32];
    double u_max[32];
    double du_max[32];
    double prev_u[32];
    int32_t steps;
    int32_t torque_clips;
    int32_t slew_clips;
    int32_t boundary_interventions;
    int32_t velocity_interventions;
    int32_t workspace_violations;
    int32_t estop_latched;
} ragi_shield_t;

/* ======================== Layer 3: 1D Multi-Channel RLS ======================== */

typedef struct {
    int32_t n_channels;
    double lam;
    double min_excitation;
    double theta[32];
    double P[32];
    double lo[32];
    double hi[32];
    int32_t updates;
} ragi_rls_t;

/* ======================== Layer 2: OutcomeNetwork Transformer ======================== */

typedef struct {
    int32_t slots;    /* 0 means single-token (count=1) */
    int32_t reads;    /* input feature width read */
    int32_t heads;    /* output heads per token */
    int32_t has_pres; /* 1 if presence slice [pres_first, pres_last) is used */
    int32_t pres_first;
    int32_t pres_last;
    const float *scale; /* [reads] */
    const float *in_w;  /* [reads, width] */
    const float *in_b;  /* [width] */
    const float *out_w; /* [width, heads * n_outputs] */
    const float *out_b; /* [heads * n_outputs] */
} ragi_group_t;

typedef struct {
    int32_t ffn_dim;
    const float *in_proj_w;  /* [width, 3 * width] */
    const float *in_proj_b;  /* [3 * width] */
    const float *out_proj_w; /* [width, width] */
    const float *out_proj_b; /* [width] */
    const float *lin1_w;     /* [width, ffn_dim] */
    const float *lin1_b;     /* [ffn_dim] */
    const float *lin2_w;     /* [ffn_dim, width] */
    const float *lin2_b;     /* [width] */
    const float *n1_w;       /* [width] */
    const float *n1_b;       /* [width] */
    const float *n2_w;       /* [width] */
    const float *n2_b;       /* [width] */
} ragi_enc_layer_t;

typedef struct {
    int32_t width;
    int32_t layers;
    int32_t heads;
    int32_t head_dim;
    int32_t norm_first;
    int32_t n_outputs;
    int32_t n_groups;
    int32_t n_kinds;
    int32_t total_tokens;
    int32_t max_ffn_dim;
    int32_t has_shared;
    const float *kind_emb; /* [n_groups, width] */
    const float *shared_w; /* [width] */
    const float *shared_b; /* [1] */
    int32_t kind_group[RAGI_MAX_KINDS];
    int32_t kind_first[RAGI_MAX_KINDS];
    int32_t kind_last[RAGI_MAX_KINDS];
    ragi_group_t groups[RAGI_MAX_GROUPS];
    ragi_enc_layer_t enc[RAGI_MAX_LAYERS];
    float *scratch; /* pre-allocated scratch workspace (zero malloc in forward) */
} ragi_outcome_member_t;

typedef struct {
    int32_t n_members;
    float risk_std;
    ragi_outcome_member_t *members;
    uint8_t *owned_buf; /* copied flat binary buffer */
    float *ens_scratch; /* [n_members * max_cands * 9] */
    int32_t ens_cap;
} ragi_outcome_t;

/* Public C ABI */
int ragi_skill_init_from_buf(ragi_skill_t *sk, const uint8_t *buf, size_t len);
void ragi_skill_free(ragi_skill_t *sk);
void ragi_skill_eval(const ragi_skill_t *sk, const float *x, float *out);

void ragi_shield_init(
    ragi_shield_t *sh,
    int32_t dof,
    const double *q_min,
    const double *q_max,
    const double *qd_max,
    const double *u_max,
    const double *du_max,
    double q_margin,
    double boundary_kd,
    int32_t has_z_min,
    double z_min,
    int32_t has_xyz_box,
    const double *xyz_min,
    const double *xyz_max
);
void ragi_shield_reset(ragi_shield_t *sh);
void ragi_shield_trigger_estop(ragi_shield_t *sh);
void ragi_shield_filter(
    ragi_shield_t *sh,
    const float *u_cmd,
    const double *q,
    const double *qd,
    const double *ee_pos,
    float *u_out
);

void ragi_rls_init(
    ragi_rls_t *rls,
    int32_t n_channels,
    double prior,
    double init_cov,
    double lam,
    double lo,
    double hi,
    double min_excitation
);
void ragi_rls_update(ragi_rls_t *rls, const double *phi, const double *y);

int ragi_outcome_init_from_buf(ragi_outcome_t *net, const uint8_t *buf, size_t len);
void ragi_outcome_free(ragi_outcome_t *net);
int ragi_outcome_predict(
    ragi_outcome_t *net,
    const float *flat_tokens,
    int32_t n_cands,
    const int32_t *cand_rows, /* [n_cands * 3]: (kind, slot, modifier) */
    float *out_preds          /* [n_cands * 9] */
);

/* Convenience heap-allocated handle API for ctypes / C++ callers */
ragi_skill_t *ragi_skill_create(const uint8_t *buf, size_t len);
void ragi_skill_destroy(ragi_skill_t *sk);
ragi_outcome_t *ragi_outcome_create(const uint8_t *buf, size_t len);
void ragi_outcome_destroy(ragi_outcome_t *net);
ragi_shield_t *ragi_shield_create(
    int32_t dof,
    const double *q_min,
    const double *q_max,
    const double *qd_max,
    const double *u_max,
    const double *du_max,
    double q_margin,
    double boundary_kd,
    int32_t has_z_min,
    double z_min,
    int32_t has_xyz_box,
    const double *xyz_min,
    const double *xyz_max
);
void ragi_shield_destroy(ragi_shield_t *sh);
int32_t ragi_shield_estop_status(const ragi_shield_t *sh);

#ifdef RETROAGI_EDGE_IMPLEMENTATION

static inline int32_t _ragi_read_i32(const uint8_t **p) {
    int32_t v;
    memcpy(&v, *p, sizeof(int32_t));
    *p += sizeof(int32_t);
    return v;
}

static inline float _ragi_read_f32(const uint8_t **p) {
    float v;
    memcpy(&v, *p, sizeof(float));
    *p += sizeof(float);
    return v;
}

static inline const float *_ragi_read_f32_arr(const uint8_t **p, size_t count) {
    const float *ptr = (const float *)(*p);
    *p += count * sizeof(float);
    return ptr;
}

/* y[M, N] = x[M, K] @ w[K, N] + b[N] (b may be NULL) */
static inline void _ragi_gemm_bias(
    const float *x,
    const float *w,
    const float *b,
    float *y,
    int32_t M,
    int32_t K,
    int32_t N
) {
    for (int32_t m = 0; m < M; ++m) {
        float *ym = y + (size_t)m * (size_t)N;
        if (b != NULL) {
            memcpy(ym, b, (size_t)N * sizeof(float));
        } else {
            memset(ym, 0, (size_t)N * sizeof(float));
        }
        const float *xm = x + (size_t)m * (size_t)K;
        for (int32_t k = 0; k < K; ++k) {
            const float xmk = xm[k];
            const float *wk = w + (size_t)k * (size_t)N;
            for (int32_t n = 0; n < N; ++n) {
                ym[n] += xmk * wk[n];
            }
        }
    }
}

static inline void _ragi_layernorm(
    const float *x,
    const float *w,
    const float *b,
    float *y,
    int32_t T,
    int32_t W
) {
    const float inv_w = 1.0f / (float)W;
    for (int32_t t = 0; t < T; ++t) {
        const float *xt = x + (size_t)t * (size_t)W;
        float *yt = y + (size_t)t * (size_t)W;
        double mean = 0.0;
        for (int32_t j = 0; j < W; ++j) mean += (double)xt[j];
        mean *= (double)inv_w;
        double var = 0.0;
        for (int32_t j = 0; j < W; ++j) {
            double d = (double)xt[j] - mean;
            var += d * d;
        }
        var *= (double)inv_w;
        float inv_std = 1.0f / sqrtf((float)var + 1e-5f);
        float mf = (float)mean;
        for (int32_t j = 0; j < W; ++j) {
            yt[j] = ((xt[j] - mf) * inv_std) * w[j] + b[j];
        }
    }
}

static inline float _ragi_sigmoid(float x) {
    if (x < -40.0f) x = -40.0f;
    if (x > 40.0f) x = 40.0f;
    return 1.0f / (1.0f + expf(-x));
}

/* ======================== CompiledSkillPolicy Impl ======================== */

int ragi_skill_init_from_buf(ragi_skill_t *sk, const uint8_t *buf, size_t len) {
    if (!sk || !buf || len < 36) return -1;
    if (memcmp(buf, "RAGISKL1", 8) != 0) return -2;
    memset(sk, 0, sizeof(*sk));
    const uint8_t *p = buf + 8;
    sk->in_dim = _ragi_read_i32(&p);
    sk->h1_dim = _ragi_read_i32(&p);
    sk->h2_dim = _ragi_read_i32(&p);
    sk->out_dim = _ragi_read_i32(&p);
    sk->mode = _ragi_read_i32(&p);
    sk->activation = _ragi_read_i32(&p);
    sk->chunk_len = _ragi_read_i32(&p);
    sk->out_scale = _ragi_read_f32(&p);

    sk->x_mean = _ragi_read_f32_arr(&p, (size_t)sk->in_dim);
    sk->x_std = _ragi_read_f32_arr(&p, (size_t)sk->in_dim);
    sk->w1 = _ragi_read_f32_arr(&p, (size_t)sk->in_dim * (size_t)sk->h1_dim);
    sk->b1 = _ragi_read_f32_arr(&p, (size_t)sk->h1_dim);
    if (sk->h2_dim > 0) {
        sk->w2 = _ragi_read_f32_arr(&p, (size_t)sk->h1_dim * (size_t)sk->h2_dim);
        sk->b2 = _ragi_read_f32_arr(&p, (size_t)sk->h2_dim);
    }
    int32_t last_h = sk->h2_dim > 0 ? sk->h2_dim : sk->h1_dim;
    sk->w3 = _ragi_read_f32_arr(&p, (size_t)last_h * (size_t)sk->out_dim);
    sk->b3 = _ragi_read_f32_arr(&p, (size_t)sk->out_dim);

    size_t scratch_n = (size_t)(sk->in_dim + sk->h1_dim + sk->h2_dim + 16);
    sk->scratch = (float *)malloc(scratch_n * sizeof(float));
    if (!sk->scratch) return -3;
    return 0;
}

void ragi_skill_free(ragi_skill_t *sk) {
    if (!sk) return;
    free(sk->scratch);
    sk->scratch = NULL;
}

void ragi_skill_eval(const ragi_skill_t *sk, const float *x, float *out) {
    float *z = sk->scratch;
    float *h1 = z + sk->in_dim;
    float *h2 = h1 + sk->h1_dim;

    for (int32_t i = 0; i < sk->in_dim; ++i) {
        z[i] = (x[i] - sk->x_mean[i]) / sk->x_std[i];
    }
    _ragi_gemm_bias(z, sk->w1, sk->b1, h1, 1, sk->in_dim, sk->h1_dim);
    if (sk->activation == 1) {
        for (int32_t i = 0; i < sk->h1_dim; ++i) h1[i] = tanhf(h1[i]);
    } else {
        for (int32_t i = 0; i < sk->h1_dim; ++i) {
            if (h1[i] < 0.0f) h1[i] = 0.0f;
        }
    }

    const float *last_vec = h1;
    int32_t last_dim = sk->h1_dim;
    if (sk->h2_dim > 0) {
        _ragi_gemm_bias(h1, sk->w2, sk->b2, h2, 1, sk->h1_dim, sk->h2_dim);
        if (sk->activation == 1) {
            for (int32_t i = 0; i < sk->h2_dim; ++i) h2[i] = tanhf(h2[i]);
        } else {
            for (int32_t i = 0; i < sk->h2_dim; ++i) {
                if (h2[i] < 0.0f) h2[i] = 0.0f;
            }
        }
        last_vec = h2;
        last_dim = sk->h2_dim;
    }

    _ragi_gemm_bias(last_vec, sk->w3, sk->b3, out, 1, last_dim, sk->out_dim);
    if (sk->mode == 0) {
        for (int32_t i = 0; i < sk->out_dim; ++i) {
            out[i] = tanhf(out[i]) * sk->out_scale;
        }
    }
}

/* ======================== SafetyShield Impl ======================== */

void ragi_shield_init(
    ragi_shield_t *sh,
    int32_t dof,
    const double *q_min,
    const double *q_max,
    const double *qd_max,
    const double *u_max,
    const double *du_max,
    double q_margin,
    double boundary_kd,
    int32_t has_z_min,
    double z_min,
    int32_t has_xyz_box,
    const double *xyz_min,
    const double *xyz_max
) {
    memset(sh, 0, sizeof(*sh));
    sh->dof = dof > 32 ? 32 : dof;
    sh->q_margin = q_margin;
    sh->boundary_kd = boundary_kd;
    sh->has_z_min = has_z_min;
    sh->z_min = z_min;
    sh->has_xyz_box = has_xyz_box;
    if (has_xyz_box && xyz_min && xyz_max) {
        for (int i = 0; i < 3; ++i) {
            sh->xyz_min[i] = xyz_min[i];
            sh->xyz_max[i] = xyz_max[i];
        }
    }
    for (int32_t j = 0; j < sh->dof; ++j) {
        sh->q_min[j] = q_min[j];
        sh->q_max[j] = q_max[j];
        sh->qd_max[j] = qd_max[j];
        sh->u_max[j] = u_max[j];
        sh->du_max[j] = du_max[j];
    }
}

void ragi_shield_reset(ragi_shield_t *sh) {
    memset(sh->prev_u, 0, sizeof(sh->prev_u));
    sh->steps = 0;
    sh->torque_clips = 0;
    sh->slew_clips = 0;
    sh->boundary_interventions = 0;
    sh->velocity_interventions = 0;
    sh->workspace_violations = 0;
    sh->estop_latched = 0;
}

void ragi_shield_trigger_estop(ragi_shield_t *sh) {
    sh->estop_latched = 1;
}

static inline double _ragi_clip(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

void ragi_shield_filter(
    ragi_shield_t *sh,
    const float *u_cmd,
    const double *q,
    const double *qd,
    const double *ee_pos,
    float *u_out
) {
    sh->steps += 1;
    double u[32];
    for (int32_t j = 0; j < sh->dof; ++j) {
        u[j] = (double)u_cmd[j];
        if (!isfinite(u[j]) || !isfinite(q[j]) || !isfinite(qd[j])) {
            sh->estop_latched = 1;
        }
    }
    if (ee_pos != NULL) {
        for (int i = 0; i < 3; ++i) {
            if (!isfinite(ee_pos[i])) sh->estop_latched = 1;
        }
        if (!sh->estop_latched) {
            if (sh->has_z_min && ee_pos[2] < sh->z_min - 0.03) {
                sh->workspace_violations += 1;
            }
            if (sh->has_xyz_box) {
                for (int i = 0; i < 3; ++i) {
                    if (ee_pos[i] < sh->xyz_min[i] - 0.05 || ee_pos[i] > sh->xyz_max[i] + 0.05) {
                        sh->workspace_violations += 1;
                        break;
                    }
                }
            }
        }
    }

    if (sh->estop_latched) {
        for (int32_t j = 0; j < sh->dof; ++j) {
            double us = _ragi_clip(-sh->boundary_kd * qd[j], -sh->u_max[j], sh->u_max[j]);
            sh->prev_u[j] = us;
            u_out[j] = (float)us;
        }
        return;
    }

    int b_int = 0, v_int = 0, t_clip = 0, s_clip = 0;
    double qm = sh->q_margin > 1e-4 ? sh->q_margin : 1e-4;
    for (int32_t j = 0; j < sh->dof; ++j) {
        if (q[j] <= sh->q_min[j] + sh->q_margin && u[j] < 0.0) {
            double alpha = _ragi_clip((sh->q_min[j] + sh->q_margin - q[j]) / qm, 0.0, 1.0);
            double brake = -sh->boundary_kd * qd[j];
            if (brake < 0.0) brake = 0.0;
            u[j] = (1.0 - alpha) * u[j] + alpha * brake;
            b_int = 1;
        } else if (q[j] >= sh->q_max[j] - sh->q_margin && u[j] > 0.0) {
            double alpha = _ragi_clip((q[j] - (sh->q_max[j] - sh->q_margin)) / qm, 0.0, 1.0);
            double brake = -sh->boundary_kd * qd[j];
            if (brake > 0.0) brake = 0.0;
            u[j] = (1.0 - alpha) * u[j] + alpha * brake;
            b_int = 1;
        }
        if (fabs(qd[j]) > sh->qd_max[j]) {
            v_int = 1;
            double sgn_v = qd[j] > 0.0 ? 1.0 : (qd[j] < 0.0 ? -1.0 : 0.0);
            double sgn_u = u[j] > 0.0 ? 1.0 : (u[j] < 0.0 ? -1.0 : 0.0);
            if (sgn_u == sgn_v) {
                u[j] = -sh->boundary_kd * (qd[j] - sgn_v * sh->qd_max[j]);
            }
        }
        double u_cl = _ragi_clip(u[j], -sh->u_max[j], sh->u_max[j]);
        if (fabs(u_cl - u[j]) > 1e-9) t_clip = 1;
        u[j] = u_cl;

        double du = u[j] - sh->prev_u[j];
        double du_cl = _ragi_clip(du, -sh->du_max[j], sh->du_max[j]);
        if (fabs(du_cl - du) > 1e-9) s_clip = 1;
        u[j] = sh->prev_u[j] + du_cl;
        sh->prev_u[j] = u[j];
        u_out[j] = (float)u[j];
    }
    sh->boundary_interventions += b_int;
    sh->velocity_interventions += v_int;
    sh->torque_clips += t_clip;
    sh->slew_clips += s_clip;
}

/* ======================== 1D Multi-Channel RLS Impl ======================== */

void ragi_rls_init(
    ragi_rls_t *rls,
    int32_t n_channels,
    double prior,
    double init_cov,
    double lam,
    double lo,
    double hi,
    double min_excitation
) {
    memset(rls, 0, sizeof(*rls));
    rls->n_channels = n_channels > 32 ? 32 : n_channels;
    rls->lam = lam;
    rls->min_excitation = min_excitation;
    for (int32_t i = 0; i < rls->n_channels; ++i) {
        rls->theta[i] = prior;
        rls->P[i] = init_cov;
        rls->lo[i] = lo;
        rls->hi[i] = hi;
    }
}

void ragi_rls_update(ragi_rls_t *rls, const double *phi, const double *y) {
    for (int32_t i = 0; i < rls->n_channels; ++i) {
        double p = phi[i];
        if (fabs(p) < rls->min_excitation) continue;
        double P = rls->P[i];
        double denom = rls->lam + p * P * p;
        double K = (P * p) / denom;
        double err = y[i] - p * rls->theta[i];
        rls->theta[i] = _ragi_clip(rls->theta[i] + K * err, rls->lo[i], rls->hi[i]);
        rls->P[i] = (P - K * p * P) / rls->lam;
    }
    rls->updates += 1;
}

/* ======================== OutcomeNetwork Transformer Impl ======================== */

static int _ragi_parse_member(ragi_outcome_member_t *m, const uint8_t **pp) {
    memset(m, 0, sizeof(*m));
    m->width = _ragi_read_i32(pp);
    m->layers = _ragi_read_i32(pp);
    m->heads = _ragi_read_i32(pp);
    m->head_dim = m->width / m->heads;
    m->norm_first = _ragi_read_i32(pp);
    m->n_outputs = _ragi_read_i32(pp);
    m->n_groups = _ragi_read_i32(pp);
    m->n_kinds = _ragi_read_i32(pp);
    m->has_shared = _ragi_read_i32(pp);

    if (m->n_groups > RAGI_MAX_GROUPS || m->layers > RAGI_MAX_LAYERS || m->n_kinds > RAGI_MAX_KINDS) {
        return -10;
    }
    for (int32_t k = 0; k < m->n_kinds; ++k) {
        m->kind_group[k] = _ragi_read_i32(pp);
        m->kind_first[k] = _ragi_read_i32(pp);
        m->kind_last[k] = _ragi_read_i32(pp);
    }

    m->total_tokens = 0;
    for (int32_t g = 0; g < m->n_groups; ++g) {
        ragi_group_t *gr = &m->groups[g];
        gr->slots = _ragi_read_i32(pp);
        gr->reads = _ragi_read_i32(pp);
        gr->heads = _ragi_read_i32(pp);
        gr->has_pres = _ragi_read_i32(pp);
        gr->pres_first = _ragi_read_i32(pp);
        gr->pres_last = _ragi_read_i32(pp);
        gr->scale = _ragi_read_f32_arr(pp, (size_t)gr->reads);
        gr->in_w = _ragi_read_f32_arr(pp, (size_t)gr->reads * (size_t)m->width);
        gr->in_b = _ragi_read_f32_arr(pp, (size_t)m->width);
        gr->out_w = _ragi_read_f32_arr(pp, (size_t)m->width * (size_t)gr->heads * (size_t)m->n_outputs);
        gr->out_b = _ragi_read_f32_arr(pp, (size_t)gr->heads * (size_t)m->n_outputs);
        m->total_tokens += (gr->slots > 0 ? gr->slots : 1);
    }
    if (m->total_tokens > RAGI_MAX_TOKENS) return -11;

    m->kind_emb = _ragi_read_f32_arr(pp, (size_t)m->n_groups * (size_t)m->width);
    if (m->has_shared) {
        m->shared_w = _ragi_read_f32_arr(pp, (size_t)m->width);
        m->shared_b = _ragi_read_f32_arr(pp, 1);
    }

    m->max_ffn_dim = 0;
    for (int32_t li = 0; li < m->layers; ++li) {
        ragi_enc_layer_t *L = &m->enc[li];
        L->ffn_dim = _ragi_read_i32(pp);
        if (L->ffn_dim > m->max_ffn_dim) m->max_ffn_dim = L->ffn_dim;
        size_t W = (size_t)m->width;
        size_t F = (size_t)L->ffn_dim;
        L->in_proj_w = _ragi_read_f32_arr(pp, W * 3 * W);
        L->in_proj_b = _ragi_read_f32_arr(pp, 3 * W);
        L->out_proj_w = _ragi_read_f32_arr(pp, W * W);
        L->out_proj_b = _ragi_read_f32_arr(pp, W);
        L->lin1_w = _ragi_read_f32_arr(pp, W * F);
        L->lin1_b = _ragi_read_f32_arr(pp, F);
        L->lin2_w = _ragi_read_f32_arr(pp, F * W);
        L->lin2_b = _ragi_read_f32_arr(pp, W);
        L->n1_w = _ragi_read_f32_arr(pp, W);
        L->n1_b = _ragi_read_f32_arr(pp, W);
        L->n2_w = _ragi_read_f32_arr(pp, W);
        L->n2_b = _ragi_read_f32_arr(pp, W);
    }

    /* Pre-allocate scratch buffer for zero-malloc forward passes */
    size_t T = (size_t)m->total_tokens;
    size_t W = (size_t)m->width;
    size_t F = (size_t)(m->max_ffn_dim > m->width ? m->max_ffn_dim : m->width);
    size_t max_heads_out = 0;
    for (int32_t g = 0; g < m->n_groups; ++g) {
        size_t cnt = (size_t)(m->groups[g].slots > 0 ? m->groups[g].slots : 1);
        max_heads_out += cnt * (size_t)m->groups[g].heads * (size_t)m->n_outputs;
    }
    size_t total_floats =
        T * W * 6 + T * 3 * W + T * F + (size_t)m->heads * T * T + max_heads_out + 256;
    m->scratch = (float *)malloc(total_floats * sizeof(float));
    if (!m->scratch) return -12;
    return 0;
}

static void _ragi_member_predict(
    const ragi_outcome_member_t *m,
    const float *flat_tokens,
    int32_t n_cands,
    const int32_t *cand_rows,
    float *out_preds
) {
    const int32_t T = m->total_tokens;
    const int32_t W = m->width;
    const int32_t H = m->heads;
    const int32_t D = m->head_dim;

    float *ptr = m->scratch;
    float *h = ptr; ptr += (size_t)T * (size_t)W;
    float *h_tmp = ptr; ptr += (size_t)T * (size_t)W;
    float *h_norm = ptr; ptr += (size_t)T * (size_t)W;
    float *ctx = ptr; ptr += (size_t)T * (size_t)W;
    float *qkv = ptr; ptr += (size_t)T * (size_t)(3 * W);
    float *ffn_h = ptr; ptr += (size_t)T * (size_t)m->max_ffn_dim;
    float *scores = ptr; ptr += (size_t)H * (size_t)T * (size_t)T;
    float *raw_out = ptr;

    uint8_t absent[RAGI_MAX_TOKENS];
    int32_t tok_off = 0;
    const float *in_cursor = flat_tokens;

    /* 1. Input token scaling + linear projection + kind_emb */
    for (int32_t g = 0; g < m->n_groups; ++g) {
        const ragi_group_t *gr = &m->groups[g];
        const int32_t cnt = gr->slots > 0 ? gr->slots : 1;
        const int32_t R = gr->reads;
        const float *kemb = m->kind_emb + (size_t)g * (size_t)W;

        for (int32_t s = 0; s < cnt; ++s) {
            const float *row = in_cursor + (size_t)s * (size_t)R;
            if (gr->has_pres) {
                float asum = 0.0f;
                for (int32_t j = gr->pres_first; j < gr->pres_last; ++j) asum += fabsf(row[j]);
                absent[tok_off + s] = (asum == 0.0f) ? 1 : 0;
            } else {
                absent[tok_off + s] = 0;
            }
            float scaled[128];
            for (int32_t j = 0; j < R; ++j) scaled[j] = row[j] / gr->scale[j];
            float *dst = h + (size_t)(tok_off + s) * (size_t)W;
            _ragi_gemm_bias(scaled, gr->in_w, gr->in_b, dst, 1, R, W);
            for (int32_t j = 0; j < W; ++j) dst[j] += kemb[j];
        }
        in_cursor += (size_t)cnt * (size_t)R;
        tok_off += cnt;
    }

    /* 2. Transformer encoder layers */
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    for (int32_t li = 0; li < m->layers; ++li) {
        const ragi_enc_layer_t *L = &m->enc[li];
        const float *mha_in = h;
        if (m->norm_first) {
            _ragi_layernorm(h, L->n1_w, L->n1_b, h_norm, T, W);
            mha_in = h_norm;
        }
        /* QKV projection: [T, 3W] */
        _ragi_gemm_bias(mha_in, L->in_proj_w, L->in_proj_b, qkv, T, W, 3 * W);

        /* Multi-head attention */
        for (int32_t hd = 0; hd < H; ++hd) {
            int32_t d0 = hd * D;
            float *sc_h = scores + (size_t)hd * (size_t)T * (size_t)T;
            for (int32_t t1 = 0; t1 < T; ++t1) {
                const float *q_row = qkv + (size_t)t1 * (size_t)(3 * W) + d0;
                float *sc_row = sc_h + (size_t)t1 * (size_t)T;
                float smax = -1e30f;
                for (int32_t t2 = 0; t2 < T; ++t2) {
                    float val;
                    if (absent[t2]) {
                        val = -1e9f;
                    } else {
                        const float *k_row = qkv + (size_t)t2 * (size_t)(3 * W) + W + d0;
                        float dot = 0.0f;
                        for (int32_t d = 0; d < D; ++d) dot += q_row[d] * k_row[d];
                        val = dot * inv_sqrt_d;
                    }
                    sc_row[t2] = val;
                    if (val > smax) smax = val;
                }
                float ssum = 0.0f;
                for (int32_t t2 = 0; t2 < T; ++t2) {
                    sc_row[t2] = expf(sc_row[t2] - smax);
                    ssum += sc_row[t2];
                }
                float inv_sum = 1.0f / (ssum > 1e-12f ? ssum : 1e-12f);
                for (int32_t t2 = 0; t2 < T; ++t2) sc_row[t2] *= inv_sum;

                float *c_row = ctx + (size_t)t1 * (size_t)W + d0;
                for (int32_t d = 0; d < D; ++d) c_row[d] = 0.0f;
                for (int32_t t2 = 0; t2 < T; ++t2) {
                    float a = sc_row[t2];
                    const float *v_row = qkv + (size_t)t2 * (size_t)(3 * W) + 2 * W + d0;
                    for (int32_t d = 0; d < D; ++d) c_row[d] += a * v_row[d];
                }
            }
        }

        _ragi_gemm_bias(ctx, L->out_proj_w, L->out_proj_b, h_tmp, T, W, W);
        for (int32_t i = 0; i < T * W; ++i) h_tmp[i] += h[i];
        if (m->norm_first) {
            memcpy(h, h_tmp, (size_t)(T * W) * sizeof(float));
            _ragi_layernorm(h, L->n2_w, L->n2_b, h_norm, T, W);
            _ragi_gemm_bias(h_norm, L->lin1_w, L->lin1_b, ffn_h, T, W, L->ffn_dim);
        } else {
            _ragi_layernorm(h_tmp, L->n1_w, L->n1_b, h, T, W);
            _ragi_gemm_bias(h, L->lin1_w, L->lin1_b, ffn_h, T, W, L->ffn_dim);
        }
        for (int32_t i = 0; i < T * L->ffn_dim; ++i) {
            if (ffn_h[i] < 0.0f) ffn_h[i] = 0.0f;
        }
        _ragi_gemm_bias(ffn_h, L->lin2_w, L->lin2_b, h_tmp, T, L->ffn_dim, W);
        for (int32_t i = 0; i < T * W; ++i) h_tmp[i] += h[i];
        if (m->norm_first) {
            memcpy(h, h_tmp, (size_t)(T * W) * sizeof(float));
        } else {
            _ragi_layernorm(h_tmp, L->n2_w, L->n2_b, h, T, W);
        }
    }

    /* 3. Per-group output heads */
    size_t group_out_off[RAGI_MAX_GROUPS];
    size_t out_cursor = 0;
    tok_off = 0;
    for (int32_t g = 0; g < m->n_groups; ++g) {
        const ragi_group_t *gr = &m->groups[g];
        const int32_t cnt = gr->slots > 0 ? gr->slots : 1;
        const int32_t out_w_cols = gr->heads * m->n_outputs;
        group_out_off[g] = out_cursor;
        _ragi_gemm_bias(
            h + (size_t)tok_off * (size_t)W,
            gr->out_w,
            gr->out_b,
            raw_out + out_cursor,
            cnt,
            W,
            out_w_cols
        );
        out_cursor += (size_t)cnt * (size_t)out_w_cols;
        tok_off += cnt;
    }

    /* Optional AFTER value centering */
    if (m->n_outputs > RAGI_AFTER_COL && m->has_shared) {
        float h_mean[256];
        for (int32_t j = 0; j < W; ++j) h_mean[j] = 0.0f;
        float w_sum = 0.0f;
        for (int32_t t = 0; t < T; ++t) {
            if (!absent[t]) {
                w_sum += 1.0f;
                const float *ht = h + (size_t)t * (size_t)W;
                for (int32_t j = 0; j < W; ++j) h_mean[j] += ht[j];
            }
        }
        float inv_ws = 1.0f / (w_sum > 1.0f ? w_sum : 1.0f);
        float state_val = m->shared_b[0];
        for (int32_t j = 0; j < W; ++j) state_val += (h_mean[j] * inv_ws) * m->shared_w[j];

        double total = 0.0, cells = 0.0;
        tok_off = 0;
        for (int32_t g = 0; g < m->n_groups; ++g) {
            const ragi_group_t *gr = &m->groups[g];
            const int32_t cnt = gr->slots > 0 ? gr->slots : 1;
            const float *go = raw_out + group_out_off[g];
            for (int32_t s = 0; s < cnt; ++s) {
                if (!absent[tok_off + s]) {
                    for (int32_t hd = 0; hd < gr->heads; ++hd) {
                        total += (double)go[((size_t)s * (size_t)gr->heads + (size_t)hd) * (size_t)m->n_outputs + RAGI_AFTER_COL];
                    }
                    cells += (double)gr->heads;
                }
            }
            tok_off += cnt;
        }
        float shift = state_val - (float)(total / (cells > 1.0 ? cells : 1.0));
        for (int32_t g = 0; g < m->n_groups; ++g) {
            const ragi_group_t *gr = &m->groups[g];
            const int32_t cnt = gr->slots > 0 ? gr->slots : 1;
            float *go = raw_out + group_out_off[g];
            for (int32_t s = 0; s < cnt; ++s) {
                for (int32_t hd = 0; hd < gr->heads; ++hd) {
                    go[((size_t)s * (size_t)gr->heads + (size_t)hd) * (size_t)m->n_outputs + RAGI_AFTER_COL] += shift;
                }
            }
        }
    }

    /* 4. Gather candidates + sigmoid chances (0,1,2,3,7) + scale amounts (4,5,6,8) */
    static const int32_t CHANCES_IDX[5] = {0, 1, 2, 3, 7};
    static const int32_t AMOUNTS_IDX[4] = {4, 5, 6, 8};
    static const float AMOUNTS_SCALE[4] = {64.0f, 64.0f, 5.0f, 512.0f};
    for (int32_t ci = 0; ci < n_cands; ++ci) {
        int32_t kind = cand_rows[ci * 3 + 0];
        int32_t slot = cand_rows[ci * 3 + 1];
        int32_t mod = cand_rows[ci * 3 + 2];
        int32_t g = m->kind_group[kind];
        const ragi_group_t *gr = &m->groups[g];
        int32_t cnt = gr->slots > 0 ? gr->slots : 1;
        int32_t s_idx = slot < 0 ? 0 : (slot >= cnt ? cnt - 1 : slot);
        int32_t m_cl = mod < 0 ? 0 : (mod > m->kind_last[kind] ? m->kind_last[kind] : mod);
        int32_t h_idx = m->kind_first[kind] + m_cl;
        if (h_idx >= gr->heads) h_idx = gr->heads - 1;
        const float *src =
            raw_out + group_out_off[g] + ((size_t)s_idx * (size_t)gr->heads + (size_t)h_idx) * (size_t)m->n_outputs;
        float *dst = out_preds + (size_t)ci * RAGI_PRED_COLS;
        for (int32_t c = 0; c < RAGI_PRED_COLS; ++c) dst[c] = NAN;
        for (int32_t c = 0; c < 5; ++c) {
            int32_t col = CHANCES_IDX[c];
            if (col < m->n_outputs) dst[col] = _ragi_sigmoid(src[col]);
        }
        for (int32_t a = 0; a < 4; ++a) {
            int32_t col = AMOUNTS_IDX[a];
            if (col < m->n_outputs) dst[col] = src[col] * AMOUNTS_SCALE[a];
        }
    }
}

int ragi_outcome_init_from_buf(ragi_outcome_t *net, const uint8_t *buf, size_t len) {
    if (!net || !buf || len < 16) return -1;
    if (memcmp(buf, "RAGIOUT1", 8) != 0) return -2;
    memset(net, 0, sizeof(*net));
    net->owned_buf = (uint8_t *)malloc(len);
    if (!net->owned_buf) return -3;
    memcpy(net->owned_buf, buf, len);

    const uint8_t *p = net->owned_buf + 8;
    net->n_members = _ragi_read_i32(&p);
    net->risk_std = _ragi_read_f32(&p);
    net->members = (ragi_outcome_member_t *)calloc((size_t)net->n_members, sizeof(ragi_outcome_member_t));
    if (!net->members) return -4;

    for (int32_t mi = 0; mi < net->n_members; ++mi) {
        int rc = _ragi_parse_member(&net->members[mi], &p);
        if (rc != 0) return rc;
    }
    return 0;
}

void ragi_outcome_free(ragi_outcome_t *net) {
    if (!net) return;
    if (net->members) {
        for (int32_t mi = 0; mi < net->n_members; ++mi) free(net->members[mi].scratch);
        free(net->members);
    }
    free(net->owned_buf);
    free(net->ens_scratch);
    memset(net, 0, sizeof(*net));
}

int ragi_outcome_predict(
    ragi_outcome_t *net,
    const float *flat_tokens,
    int32_t n_cands,
    const int32_t *cand_rows,
    float *out_preds
) {
    if (!net || n_cands <= 0) return 0;
    if (net->n_members == 1) {
        _ragi_member_predict(&net->members[0], flat_tokens, n_cands, cand_rows, out_preds);
        return 0;
    }
    int32_t need = net->n_members * n_cands * RAGI_PRED_COLS;
    if (need > net->ens_cap) {
        free(net->ens_scratch);
        net->ens_scratch = (float *)malloc((size_t)need * sizeof(float));
        if (!net->ens_scratch) return -1;
        net->ens_cap = need;
    }
    for (int32_t mi = 0; mi < net->n_members; ++mi) {
        _ragi_member_predict(
            &net->members[mi],
            flat_tokens,
            n_cands,
            cand_rows,
            net->ens_scratch + (size_t)mi * (size_t)n_cands * RAGI_PRED_COLS
        );
    }
    float inv_m = 1.0f / (float)net->n_members;
    for (int32_t ci = 0; ci < n_cands; ++ci) {
        for (int32_t col = 0; col < RAGI_PRED_COLS; ++col) {
            double sum = 0.0;
            for (int32_t mi = 0; mi < net->n_members; ++mi) {
                sum += (double)net->ens_scratch[((size_t)mi * (size_t)n_cands + (size_t)ci) * RAGI_PRED_COLS + col];
            }
            float mean = (float)(sum * (double)inv_m);
            if (col == 0 && net->risk_std > 0.0f) {
                double vsum = 0.0;
                for (int32_t mi = 0; mi < net->n_members; ++mi) {
                    double d = (double)net->ens_scratch[((size_t)mi * (size_t)n_cands + (size_t)ci) * RAGI_PRED_COLS] - (double)mean;
                    vsum += d * d;
                }
                float std_d = sqrtf((float)(vsum * (double)inv_m));
                mean = (float)_ragi_clip((double)(mean + net->risk_std * std_d), 0.0, 1.0);
            }
            out_preds[(size_t)ci * RAGI_PRED_COLS + col] = mean;
        }
    }
    return 0;
}

/* Convenience heap-allocated handles */
ragi_skill_t *ragi_skill_create(const uint8_t *buf, size_t len) {
    ragi_skill_t *sk = (ragi_skill_t *)calloc(1, sizeof(ragi_skill_t));
    if (!sk) return NULL;
    uint8_t *copy = (uint8_t *)malloc(len);
    if (!copy) { free(sk); return NULL; }
    memcpy(copy, buf, len);
    if (ragi_skill_init_from_buf(sk, copy, len) != 0) {
        free(copy);
        free(sk);
        return NULL;
    }
    /* Keep backing pointer right behind scratch? Simpler: store via x_mean offset on destroy */
    return sk;
}

void ragi_skill_destroy(ragi_skill_t *sk) {
    if (!sk) return;
    /* Backing buffer starts 40 bytes before x_mean */
    if (sk->x_mean) free((uint8_t *)sk->x_mean - 40);
    ragi_skill_free(sk);
    free(sk);
}

ragi_outcome_t *ragi_outcome_create(const uint8_t *buf, size_t len) {
    ragi_outcome_t *net = (ragi_outcome_t *)calloc(1, sizeof(ragi_outcome_t));
    if (!net) return NULL;
    if (ragi_outcome_init_from_buf(net, buf, len) != 0) {
        ragi_outcome_free(net);
        free(net);
        return NULL;
    }
    return net;
}

void ragi_outcome_destroy(ragi_outcome_t *net) {
    if (!net) return;
    ragi_outcome_free(net);
    free(net);
}

ragi_shield_t *ragi_shield_create(
    int32_t dof,
    const double *q_min,
    const double *q_max,
    const double *qd_max,
    const double *u_max,
    const double *du_max,
    double q_margin,
    double boundary_kd,
    int32_t has_z_min,
    double z_min,
    int32_t has_xyz_box,
    const double *xyz_min,
    const double *xyz_max
) {
    ragi_shield_t *sh = (ragi_shield_t *)calloc(1, sizeof(ragi_shield_t));
    if (!sh) return NULL;
    ragi_shield_init(
        sh, dof, q_min, q_max, qd_max, u_max, du_max, q_margin, boundary_kd,
        has_z_min, z_min, has_xyz_box, xyz_min, xyz_max
    );
    return sh;
}

void ragi_shield_destroy(ragi_shield_t *sh) {
    free(sh);
}

int32_t ragi_shield_estop_status(const ragi_shield_t *sh) {
    return sh ? sh->estop_latched : 1;
}

#endif /* RETROAGI_EDGE_IMPLEMENTATION */

#ifdef __cplusplus
}
#endif

#endif /* RETROAGI_EDGE_H */
