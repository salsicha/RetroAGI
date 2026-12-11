"""Domain-agnostic 100% Offline World & Skill Distillation (MOPO / Conservative
Offline MBPO — zero domain imports, zero online simulator queries).

Given ONLY a fixed offline dataset ``(obs, act, rew, next_obs, done)`` recorded
from a real or high-fidelity robot (saved as ``.npz`` or passed as NumPy arrays),
this module:
  1. Trains a probabilistic Gaussian dynamics ensemble (top-K elites by held-out
     validation NLL) strictly on the offline transitions — never querying the
     target robot simulator during training.
  2. Runs Model-Based Offline Policy Optimization (MOPO): short-horizon
     stochastic rollouts inside the learned elite ensemble with an uncertainty
     penalty ``r_pen = r - penalty_coef * ||sigma_ens||_2`` to prevent
     out-of-distribution world-model exploitation, training an entropy-regularized
     Soft Actor-Critic (SAC) policy strictly inside the learned world model.
  3. Exports the deterministic mean actor bit-for-bit to a pure-NumPy
     ``CompiledSkillPolicy`` (<0.03 ms/step, zero PyTorch at runtime).
"""

import time
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np

from .fast_skill import CompiledSkillPolicy


def save_offline_dataset(
    path: Union[str, Path],
    obs: np.ndarray,
    act: np.ndarray,
    rew: np.ndarray,
    next_obs: np.ndarray,
    done: np.ndarray,
    **meta,
) -> Path:
    """Persist a fixed offline robotics transition dataset to compressed ``.npz``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "obs": np.asarray(obs, dtype=np.float32),
        "act": np.asarray(act, dtype=np.float32),
        "rew": np.asarray(rew, dtype=np.float32).reshape(-1),
        "next_obs": np.asarray(next_obs, dtype=np.float32),
        "done": np.asarray(done, dtype=np.float32).reshape(-1),
    }
    for k, v in meta.items():
        payload[f"meta_{k}"] = np.asarray(v)
    np.savez_compressed(out, **payload)
    return out


def load_offline_dataset(path: Union[str, Path]) -> dict:
    """Load an offline transition dataset previously saved by ``save_offline_dataset``."""
    raw = np.load(path, allow_pickle=False)
    return {k: raw[k] for k in raw.files}


def distill_offline_mopo_skill(
    obs: np.ndarray,
    act: np.ndarray,
    rew: np.ndarray,
    next_obs: np.ndarray,
    done: np.ndarray,
    *,
    act_scale: Union[float, np.ndarray] = 1.0,
    done_fn: Optional[Callable] = None,
    world_hidden: int = 224,
    n_models: int = 7,
    n_elites: int = 5,
    world_epochs: int = 45,
    actor_hidden: int = 64,
    critic_hidden: int = 256,
    rollout_horizon: int = 5,
    rollout_batch: int = 1024,
    penalty_coef: float = 0.25,
    bc_coef: float = 0.0,
    rounds: int = 30,
    sac_updates: int = 600,
    real_ratio: float = 0.30,
    seed: int = 0,
    verbose: bool = True,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Train a continuous motor skill strictly offline from fixed transition arrays
    using MOPO (probabilistic dynamics ensemble + uncertainty-penalized imagined
    rollouts + SAC), with **zero** calls to any simulator or real robot.

    Parameters
    ----------
    obs, act, rew, next_obs, done:
        Fixed offline dataset arrays of shape ``(N, obs_dim)``, ``(N, act_dim)``,
        ``(N,)``, ``(N, obs_dim)``, ``(N,)``.
    act_scale:
        Scalar or per-joint action scale bound (applied symmetrically ``[-s, +s]``).
    penalty_coef:
        MOPO uncertainty penalty coefficient ``lambda`` multiplying ensemble
        standard deviation norm on imagined transitions.
    bc_coef:
        Optional lightweight behavior-cloning regularization weight toward
        high-return offline actions (``0.0`` disables BC).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    obs_arr = np.asarray(obs, dtype=np.float32)
    act_arr = np.asarray(act, dtype=np.float32)
    rew_arr = np.asarray(rew, dtype=np.float32).reshape(-1)
    nobs_arr = np.asarray(next_obs, dtype=np.float32)
    done_arr = np.asarray(done, dtype=np.float32).reshape(-1)

    n_total, obs_dim = obs_arr.shape
    act_dim = act_arr.shape[1]
    if n_total < 64:
        raise ValueError(f"Need at least 64 offline transitions, got {n_total}")

    act_scale_arr = np.broadcast_to(np.asarray(act_scale, dtype=np.float32), (act_dim,)).copy()
    act_scale_scalar = float(np.max(act_scale_arr))
    # Normalize actions to [-1, +1] internally so CompiledSkillPolicy exports cleanly
    # with uniform output_scale (or per-channel scaling folded into final linear layer).
    act_norm_arr = np.clip(act_arr / np.maximum(act_scale_arr, 1e-6), -1.0, 1.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    out_dim = obs_dim + 1
    t_start = time.perf_counter()

    class _ProbWorldEnsemble(nn.Module):
        def __init__(self, E: int):
            super().__init__()
            self.E = E
            in_d = obs_dim + act_dim
            self.w1 = nn.Parameter(torch.randn(E, in_d, world_hidden) * (1.0 / np.sqrt(in_d)))
            self.b1 = nn.Parameter(torch.zeros(E, 1, world_hidden))
            self.w2 = nn.Parameter(
                torch.randn(E, world_hidden, world_hidden) * (1.0 / np.sqrt(world_hidden))
            )
            self.b2 = nn.Parameter(torch.zeros(E, 1, world_hidden))
            self.w3 = nn.Parameter(
                torch.randn(E, world_hidden, out_dim * 2) * (0.5 / np.sqrt(world_hidden))
            )
            self.b3 = nn.Parameter(torch.zeros(E, 1, out_dim * 2))
            self.max_logvar = nn.Parameter(torch.full((1, 1, out_dim), 0.5))
            self.min_logvar = nn.Parameter(torch.full((1, 1, out_dim), -10.0))

        def forward(self, x: torch.Tensor):
            h = F.silu(torch.bmm(x, self.w1) + self.b1)
            h = F.silu(torch.bmm(h, self.w2) + self.b2)
            raw = torch.bmm(h, self.w3) + self.b3
            mean, logvar = raw[..., :out_dim], raw[..., out_dim:]
            logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
            logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
            return mean, logvar

        def loss(self, x: torch.Tensor, y: torch.Tensor):
            mean, logvar = self.forward(x)
            inv_var = torch.exp(-logvar)
            mse_loss = ((mean - y) ** 2) * inv_var
            bound_loss = 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
            return (mse_loss + logvar).mean() + bound_loss

    class _SACActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(obs_dim, actor_hidden)
            self.fc2 = nn.Linear(actor_hidden, actor_hidden)
            self.mu_head = nn.Linear(actor_hidden, act_dim)
            self.logstd_head = nn.Linear(actor_hidden, act_dim)

        def forward(self, x: torch.Tensor):
            h = torch.tanh(self.fc2(torch.tanh(self.fc1(x))))
            mu = self.mu_head(h)
            log_std = self.logstd_head(h).clamp(-5.0, 2.0)
            return mu, log_std

        def sample(self, x: torch.Tensor):
            mu, log_std = self.forward(x)
            std = log_std.exp()
            eps = torch.randn_like(mu)
            u = mu + std * eps
            a = torch.tanh(u)
            log_prob = (-0.5 * (eps.pow(2) + 2.0 * log_std + np.log(2.0 * np.pi))).sum(
                dim=-1, keepdim=True
            )
            log_prob -= (2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))).sum(dim=-1, keepdim=True)
            return a, log_prob

    class _SACCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.q1 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, 1),
            )
            self.q2 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, 1),
            )

        def forward(self, s, a):
            x = torch.cat([s, a], dim=-1)
            return self.q1(x), self.q2(x)

    # Detect exact offline episode boundaries via done flag or state reset discontinuity
    ep_end = np.zeros(n_total, dtype=bool)
    ep_end[-1] = True
    if n_total > 1:
        jumps = np.linalg.norm(obs_arr[1:] - nobs_arr[:-1], axis=1) > 0.05
        ep_end[:-1] = (done_arr[:-1] > 0.5) | jumps
    # Compute full-episode return per transition so high-return offline episodes dominate support
    ep_ret_arr = np.zeros(n_total, dtype=np.float32)
    start_i = 0
    for i in range(n_total):
        if ep_end[i]:
            tot_r = float(rew_arr[start_i : i + 1].sum())
            ep_ret_arr[start_i : i + 1] = tot_r
            start_i = i + 1
    g_mu = float(ep_ret_arr.mean())
    g_sd = max(float(ep_ret_arr.std()), 1e-4)
    G_z = torch.tensor((ep_ret_arr - g_mu) / g_sd, dtype=torch.float32, device=device).unsqueeze(-1)
    # Sharp return-based weights (high-return offline episodes dominate BC support; random logs ~0)
    W_ret = torch.clamp(torch.exp(3.0 * G_z.clamp(-3.0, 3.0)), 1e-3, 50.0)
    W_ret = W_ret / W_ret.mean().clamp(min=1e-4)

    # ---- Step 1: Fit probabilistic dynamics ensemble strictly on offline dataset ----
    S_t = torch.tensor(obs_arr, dtype=torch.float32, device=device)
    A_t = torch.tensor(act_norm_arr, dtype=torch.float32, device=device)
    R_t = torch.tensor(rew_arr, dtype=torch.float32, device=device)
    NS_t = torch.tensor(nobs_arr, dtype=torch.float32, device=device)
    D_t = torch.tensor(done_arr, dtype=torch.float32, device=device)

    X_all = torch.cat([S_t, A_t], dim=-1)
    Y_all = torch.cat([NS_t - S_t, R_t.unsqueeze(-1)], dim=-1)

    n_val = max(32, int(0.15 * n_total))
    perm = torch.randperm(n_total, device=device)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    x_mu = X_all[tr_idx].mean(0, keepdim=True)
    x_sd = X_all[tr_idx].std(0, keepdim=True).clamp(min=1e-4)
    y_mu = Y_all[tr_idx].mean(0, keepdim=True)
    y_sd = Y_all[tr_idx].std(0, keepdim=True).clamp(min=1e-4)
    s_mu = S_t[tr_idx].mean(0, keepdim=True)
    s_sd = S_t[tr_idx].std(0, keepdim=True).clamp(min=1e-4)

    X_tr = (X_all[tr_idx] - x_mu) / x_sd
    Y_tr = (Y_all[tr_idx] - y_mu) / y_sd
    X_val = (X_all[val_idx] - x_mu) / x_sd
    Y_val = (Y_all[val_idx] - y_mu) / y_sd

    ens = _ProbWorldEnsemble(n_models).to(device)
    opt_w = torch.optim.Adam(ens.parameters(), lr=1e-3, weight_decay=1e-5)

    n_tr = len(tr_idx)
    bs_w = min(256, max(32, n_tr // 4))
    for _ in range(world_epochs):
        for _ in range(max(4, n_tr // bs_w)):
            bi = torch.randint(0, n_tr, (n_models, bs_w), device=device)
            opt_w.zero_grad()
            loss = ens.loss(X_tr[bi], Y_tr[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ens.parameters(), 5.0)
            opt_w.step()

    with torch.no_grad():
        xv_e = X_val.unsqueeze(0).expand(n_models, -1, -1)
        yv_e = Y_val.unsqueeze(0).expand(n_models, -1, -1)
        vm, vlv = ens(xv_e)
        val_nll = (((vm - yv_e) ** 2) * torch.exp(-vlv) + vlv).mean(dim=(1, 2))
        val_mse = ((vm - yv_e) ** 2).mean(dim=(1, 2))
        elites = torch.argsort(val_nll)[: min(n_elites, n_models)].tolist()
        best_val_mse = float(val_mse[elites].mean().item())
        best_val_nll = float(val_nll[elites].mean().item())

    t_world = time.perf_counter() - t_start
    if verbose:
        print(
            f"[offline_distill/MOPO] World ensemble trained on {n_total} offline transitions "
            f"({t_world:.2f}s) | elites={elites} val_mse={best_val_mse:.5f} val_nll={best_val_nll:.3f}",
            flush=True,
        )

    # ---- Step 2: MOPO imagined rollouts + SAC strictly inside the learned ensemble ----
    actor = _SACActor().to(device)
    critic = _SACCritic().to(device)
    critic_t = _SACCritic().to(device)
    critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(np.log(0.15), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)

    M_cap = 200_000
    M_s = torch.zeros(M_cap, obs_dim, device=device)
    M_a = torch.zeros(M_cap, act_dim, device=device)
    M_r = torch.zeros(M_cap, device=device)
    M_ns = torch.zeros(M_cap, obs_dim, device=device)
    M_d = torch.zeros(M_cap, device=device)
    M_len = 0
    M_ptr = 0

    elites_t = torch.tensor(elites, dtype=torch.long, device=device)
    obs_min = S_t.min(0).values - 0.5 * s_sd.squeeze(0)
    obs_max = S_t.max(0).values + 0.5 * s_sd.squeeze(0)

    def _imagine_mopo(horizon: int, batch_n: int) -> Tuple[float, float]:
        nonlocal M_len, M_ptr
        with torch.no_grad():
            idx = torch.randint(0, n_total, (batch_n,), device=device)
            s = S_t[idx]
            mean_pen_r, mean_unc = [], []
            for _ in range(horizon):
                sn = (s - s_mu) / s_sd
                a, _ = actor.sample(sn)
                xn = (torch.cat([s, a], dim=-1) - x_mu) / x_sd
                # Evaluate ALL elite models to compute epistemic + aleatoric uncertainty!
                xe = xn.unsqueeze(0).expand(n_models, -1, -1)
                me_all, lve_all = ens(xe)
                me = me_all[elites_t]  # [K, B, out_dim]
                ste = torch.exp(0.5 * lve_all[elites_t])  # [K, B, out_dim]
                # MOPO uncertainty: Frobenius norm of ensemble std (epistemic + aleatoric)
                epistemic_var = me.var(dim=0)  # [B, out_dim]
                aleatoric_var = (ste**2).mean(dim=0)  # [B, out_dim]
                unc = torch.sqrt((epistemic_var + aleatoric_var).mean(dim=-1).clamp(min=1e-8))

                # Pick a random elite per trajectory step for transition dynamics
                pick = torch.randint(0, len(elites), (len(s),), device=device)
                ar = torch.arange(len(s), device=device)
                y_norm = me[pick, ar] + ste[pick, ar] * torch.randn_like(me[pick, ar])
                y = y_norm * y_sd + y_mu

                ns = torch.clamp(s + y[:, :obs_dim], obs_min, obs_max)
                r_raw = y[:, obs_dim]
                r_pen = r_raw - penalty_coef * unc
                if done_fn is not None:
                    d_flag = done_fn(ns).float()
                else:
                    d_flag = torch.zeros_like(r_pen)

                mean_pen_r.append(float(r_pen.mean().item()))
                mean_unc.append(float(unc.mean().item()))

                cnt = len(s)
                if M_ptr + cnt <= M_cap:
                    M_s[M_ptr : M_ptr + cnt] = s
                    M_a[M_ptr : M_ptr + cnt] = a
                    M_r[M_ptr : M_ptr + cnt] = r_pen
                    M_ns[M_ptr : M_ptr + cnt] = ns
                    M_d[M_ptr : M_ptr + cnt] = d_flag
                else:
                    first = M_cap - M_ptr
                    M_s[M_ptr:] = s[:first]
                    M_a[M_ptr:] = a[:first]
                    M_r[M_ptr:] = r_pen[:first]
                    M_ns[M_ptr:] = ns[:first]
                    M_d[M_ptr:] = d_flag[:first]
                    rem = cnt - first
                    M_s[:rem] = s[first:]
                    M_a[:rem] = a[first:]
                    M_r[:rem] = r_pen[first:]
                    M_ns[:rem] = ns[first:]
                    M_d[:rem] = d_flag[first:]
                M_ptr = (M_ptr + cnt) % M_cap
                M_len = min(M_cap, M_len + cnt)

                alive = d_flag < 0.5
                if not bool(alive.any()):
                    break
                s = ns[alive]
            return float(np.mean(mean_pen_r)), float(np.mean(mean_unc))

    # Warm-start actor with brief return-weighted offline BC when bc_coef > 0 (zero env calls!)
    if bc_coef > 0.0:
        w_probs = (W_ret.squeeze(-1) / W_ret.sum()).detach()
        opt_pre = torch.optim.Adam(actor.parameters(), lr=1.5e-3)
        for _ in range(min(900, max(150, n_total // 25))):
            idx_p = torch.multinomial(w_probs, min(256, n_total), replacement=True)
            mu_p, _ = actor((S_t[idx_p] - s_mu) / s_sd)
            loss_p = F.mse_loss(torch.tanh(mu_p), A_t[idx_p])
            opt_pre.zero_grad()
            loss_p.backward()
            opt_pre.step()

    # Track best actor by imagined return inside the conservative ensemble (still zero env calls!)
    best_model_ret = -1e18
    best_state = None
    last_unc = 0.0

    for rnd in range(rounds):
        cur_h = min(rollout_horizon, 1 + rnd // max(1, rounds // max(1, rollout_horizon)))
        mean_r, last_unc = _imagine_mopo(cur_h, rollout_batch)

        bs = 256
        n_real = max(1, int(bs * real_ratio))
        n_mod = bs - n_real
        for _ in range(sac_updates):
            ir = torch.randint(0, n_total, (n_real,), device=device)
            im = torch.randint(0, M_len, (n_mod,), device=device)
            sb = torch.cat([S_t[ir], M_s[im]], dim=0)
            ab = torch.cat([A_t[ir], M_a[im]], dim=0)
            rb = torch.cat([R_t[ir], M_r[im]], dim=0)
            nsb = torch.cat([NS_t[ir], M_ns[im]], dim=0)
            db = torch.cat([D_t[ir], M_d[im]], dim=0)

            sbn = (sb - s_mu) / s_sd
            nsbn = (nsb - s_mu) / s_sd
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                na, nlogp = actor.sample(nsbn)
                tq1, tq2 = critic_t(nsbn, na)
                tq = torch.min(tq1, tq2) - alpha * nlogp
                target = rb.unsqueeze(-1) + 0.99 * (1.0 - db.unsqueeze(-1)) * tq

            q1, q2 = critic(sbn, ab)
            loss_c = F.mse_loss(q1, target) + F.mse_loss(q2, target)
            opt_c.zero_grad()
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_c.step()

            pa, plogp = actor.sample(sbn)
            pq1, pq2 = critic(sbn, pa)
            q_pi_min = torch.min(pq1, pq2)
            if bc_coef > 0.0:
                # Return- & Advantage-Weighted AWAC-MOPO:
                # combines empirical offline return-to-go weights W_ret with critic advantage
                # so MOPO extracts high-return skills from mixed/noisy offline logs cleanly!
                q_scale = q_pi_min.abs().mean().detach().clamp(min=1.0)
                loss_q = (alpha * plogp - q_pi_min).mean() / q_scale
                sr_n = (S_t[ir] - s_mu) / s_sd
                mu_real, _ = actor(sr_n)
                a_pi = torch.tanh(mu_real)
                with torch.no_grad():
                    qd1, qd2 = critic(sr_n, A_t[ir])
                    qp1, qp2 = critic(sr_n, a_pi.detach())
                    adv = (torch.min(qd1, qd2) - torch.min(qp1, qp2)) / q_scale
                    w_awac = W_ret[ir] * torch.clamp(
                        torch.exp(1.5 * adv.clamp(-2.0, 2.0)), 0.1, 4.0
                    )
                    w_awac = w_awac / w_awac.mean().clamp(min=1e-4)
                loss_bc = (w_awac * (a_pi - A_t[ir]).pow(2)).mean()
                loss_a = loss_q + bc_coef * loss_bc
            else:
                loss_a = (alpha * plogp - q_pi_min).mean()
            opt_a.zero_grad()
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            opt_a.step()

            loss_alpha = -(log_alpha * (plogp.detach() + target_entropy)).mean()
            opt_alpha.zero_grad()
            loss_alpha.backward()
            opt_alpha.step()
            with torch.no_grad():
                log_alpha.clamp_(-5.0, 1.0)

            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                    pt.data.mul_(0.995).add_(p.data, alpha=0.005)

        # Conservative model-based evaluation (zero real env calls!)
        if rnd % max(1, rounds // 6) == 0 or rnd == rounds - 1:
            with torch.no_grad():
                ev_idx = torch.randint(0, n_total, (512,), device=device)
                s_ev = S_t[ev_idx]
                ret_ev = torch.zeros(512, device=device)
                alive_ev = torch.ones(512, dtype=torch.bool, device=device)
                for _ in range(max(10, rollout_horizon * 3)):
                    mu_ev, _ = actor((s_ev - s_mu) / s_sd)
                    a_ev = torch.tanh(mu_ev)
                    xn = (torch.cat([s_ev, a_ev], dim=-1) - x_mu) / x_sd
                    me_all, lve_all = ens(xn.unsqueeze(0).expand(n_models, -1, -1))
                    me = me_all[elites_t]
                    ste = torch.exp(0.5 * lve_all[elites_t])
                    unc = torch.sqrt(
                        (me.var(dim=0) + (ste**2).mean(dim=0)).mean(dim=-1).clamp(min=1e-8)
                    )
                    y = me.mean(dim=0) * y_sd + y_mu
                    r_ev = y[:, obs_dim] - penalty_coef * unc
                    ret_ev += r_ev * alive_ev.float()
                    s_ev = torch.clamp(s_ev + y[:, :obs_dim], obs_min, obs_max)
                    if done_fn is not None:
                        alive_ev = alive_ev & (~done_fn(s_ev))
                cur_ret = float(ret_ev.mean().item())
                # Only latch best_state after critic/world-rollout warmup so rnd=0 never wins trivially
                if (rnd >= rounds // 2 or rnd == rounds - 1) and cur_ret >= best_model_ret:
                    best_model_ret = cur_ret
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in actor.state_dict().items()
                    }
                if verbose:
                    print(
                        f"[offline_distill/MOPO] rnd={rnd:2d}/{rounds} H={cur_h} "
                        f"alpha={log_alpha.exp().item():.3f} unc={last_unc:.3f} "
                        f"model_ret={cur_ret:7.2f} elapsed={time.perf_counter() - t_start:5.1f}s",
                        flush=True,
                    )

    if best_state is not None:
        actor.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Export deterministic mean actor bit-for-bit to pure-NumPy CompiledSkillPolicy!
    # Notice: actor outputs tanh(mu) in [-1, 1]; CompiledSkillPolicy applies
    # tanh(w3 @ h + b3) * output_scale. When act_scale is uniform scalar, output_scale = scalar.
    # For per-joint heterogeneous scales (e.g. Franka [87,87,87,87,12,12,12]), keep
    # output_scale=1.0 and let the controller multiply by joint torque limits, OR if uniform use scalar!
    uniform_scale = float(act_scale_arr[0]) if np.allclose(act_scale_arr, act_scale_arr[0]) else 1.0
    with torch.no_grad():
        policy = CompiledSkillPolicy(
            mode="continuous",
            x_mean=s_mu.squeeze(0).detach().cpu().numpy().astype(np.float32),
            x_std=s_sd.squeeze(0).detach().cpu().numpy().astype(np.float32),
            w1=actor.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
            b1=actor.fc1.bias.detach().cpu().numpy().astype(np.float32),
            w2=actor.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
            b2=actor.fc2.bias.detach().cpu().numpy().astype(np.float32),
            w3=actor.mu_head.weight.detach().cpu().numpy().T.astype(np.float32),
            b3=actor.mu_head.bias.detach().cpu().numpy().astype(np.float32),
            out_scale=uniform_scale,
            activation="tanh",
        )

    sample_obs = obs_arr[0]
    t0 = time.perf_counter()
    for _ in range(500):
        policy.act(sample_obs)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 500.0

    stats = {
        "offline_transitions": int(n_total),
        "online_env_queries": 0,
        "world_train_s": float(t_world),
        "total_train_s": float(time.perf_counter() - t_start),
        "val_mse": float(best_val_mse),
        "val_nll": float(best_val_nll),
        "best_model_return": float(best_model_ret),
        "final_ensemble_unc": float(last_unc),
        "ms_per_step": float(ms_per_step),
        "act_scale_is_uniform": bool(np.allclose(act_scale_arr, act_scale_arr[0])),
        "act_scale_max": act_scale_scalar,
    }
    return policy, stats


def distill_offline_iql_chunked_skill(
    obs: np.ndarray,
    act: np.ndarray,
    rew: np.ndarray,
    next_obs: np.ndarray,
    done: np.ndarray,
    *,
    act_scale: Union[float, np.ndarray] = 1.0,
    chunk_len: int = 4,
    expectile: float = 0.75,
    beta: float = 3.0,
    ret_temp: float = 2.5,
    top_percentile: float = 0.0,
    gamma: float = 0.99,
    actor_hidden: int = 192,
    critic_hidden: int = 256,
    iql_steps: int = 2500,
    actor_steps: int = 3500,
    batch_size: int = 256,
    obs_noise_std: float = 0.01,
    jump_thresh: float = 0.05,
    seed: int = 0,
    verbose: bool = True,
) -> Tuple[CompiledSkillPolicy, dict]:
    """100% Offline Implicit Q-Learning (IQL) + Action-Chunked Policy Distillation
    (zero domain imports, zero online simulator queries).

    1. Fits Twin-Q ``(Q1, Q2)`` and asymmetric expectile value ``V(s)`` strictly
       on logged ``(s, a, r, s')`` transitions — never querying out-of-distribution
       actions in the critic.
    2. Constructs valid ``chunk_len``-step action chunks ``a_{t:t+K-1}`` respecting
       detected episode boundaries.
    3. Trains a 2-hidden-layer chunked actor ``pi(s) -> a_{t:t+K-1}`` via
       Advantage-Weighted Regression (combining IQL advantage ``Q(s, a) - V(s)``
       with empirical episode-return weighting) and optional input-noise DR.
    4. Exports bit-for-bit to a pure-NumPy ``CompiledSkillPolicy(chunk_len=K)``
       executable via ``ActionChunkExecutor`` (<0.03 ms/step, zero PyTorch).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    obs_arr = np.asarray(obs, dtype=np.float32)
    act_arr = np.asarray(act, dtype=np.float32)
    rew_arr = np.asarray(rew, dtype=np.float32).reshape(-1)
    nobs_arr = np.asarray(next_obs, dtype=np.float32)
    done_arr = np.asarray(done, dtype=np.float32).reshape(-1)

    n_total, obs_dim = obs_arr.shape
    act_dim = act_arr.shape[1]
    k_chunk = max(1, int(chunk_len))
    if n_total < 64:
        raise ValueError(f"Need at least 64 offline transitions, got {n_total}")

    act_scale_arr = np.broadcast_to(np.asarray(act_scale, dtype=np.float32), (act_dim,)).copy()
    act_norm_arr = np.clip(act_arr / np.maximum(act_scale_arr, 1e-6), -1.0, 1.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    t_start = time.perf_counter()

    # 1. Detect episode boundaries strictly from offline transitions
    ep_end = np.zeros(n_total, dtype=bool)
    ep_end[-1] = True
    if n_total > 1:
        jumps = np.linalg.norm(obs_arr[1:] - nobs_arr[:-1], axis=1) > jump_thresh
        ep_end[:-1] = (done_arr[:-1] > 0.5) | jumps

    # Build K-step action chunks (clamping to final action at episode end) and episode returns
    ep_ret_arr = np.zeros(n_total, dtype=np.float32)
    chunks = np.zeros((n_total, k_chunk, act_dim), dtype=np.float32)
    start_i = 0
    n_episodes = 0
    for i in range(n_total):
        if ep_end[i]:
            tot_r = float(rew_arr[start_i : i + 1].sum())
            ep_ret_arr[start_i : i + 1] = tot_r
            for t in range(start_i, i + 1):
                for c in range(k_chunk):
                    idx_c = min(i, t + c)
                    chunks[t, c] = act_norm_arr[idx_c]
            start_i = i + 1
            n_episodes += 1
    chunks_flat = chunks.reshape(n_total, k_chunk * act_dim)

    S_t = torch.tensor(obs_arr, dtype=torch.float32, device=device)
    A_t = torch.tensor(act_norm_arr, dtype=torch.float32, device=device)
    AC_t = torch.tensor(chunks_flat, dtype=torch.float32, device=device)
    R_t = torch.tensor(rew_arr, dtype=torch.float32, device=device)
    NS_t = torch.tensor(nobs_arr, dtype=torch.float32, device=device)
    D_t = torch.tensor(done_arr, dtype=torch.float32, device=device)

    s_mu = S_t.mean(0, keepdim=True)
    s_sd = S_t.std(0, keepdim=True).clamp(min=1e-4)
    Sn_t = (S_t - s_mu) / s_sd
    NSn_t = (NS_t - s_mu) / s_sd
    r_sd = float(R_t.std().item())
    Rn_t = R_t / max(r_sd, 1e-3)

    # 2. Implicit Q-Learning (IQL): V(s) expectile loss + Twin-Q Bellman backup strictly in-sample
    class _TwinQ(nn.Module):
        def __init__(self):
            super().__init__()
            self.q1 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, 1),
            )
            self.q2 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, critic_hidden),
                nn.SiLU(),
                nn.Linear(critic_hidden, 1),
            )

        def forward(self, s, a):
            x = torch.cat([s, a], dim=-1)
            return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    v_net = nn.Sequential(
        nn.Linear(obs_dim, critic_hidden),
        nn.SiLU(),
        nn.Linear(critic_hidden, critic_hidden),
        nn.SiLU(),
        nn.Linear(critic_hidden, 1),
    ).to(device)
    q_net = _TwinQ().to(device)
    q_targ = _TwinQ().to(device)
    q_targ.load_state_dict(q_net.state_dict())

    opt_v = torch.optim.Adam(v_net.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(q_net.parameters(), lr=3e-4)

    bs = min(batch_size, n_total)
    last_v_loss, last_q_loss = 0.0, 0.0
    for _ in range(iql_steps):
        bi = torch.randint(0, n_total, (bs,), device=device)
        sb, ab, rb, nsb, db = Sn_t[bi], A_t[bi], Rn_t[bi], NSn_t[bi], D_t[bi]

        with torch.no_grad():
            qt1, qt2 = q_targ(sb, ab)
            q_min = torch.minimum(qt1, qt2)
        v_pred = v_net(sb).squeeze(-1)
        diff = q_min - v_pred
        w_exp = torch.where(diff > 0, expectile, 1.0 - expectile)
        loss_v = (w_exp * diff.pow(2)).mean()
        opt_v.zero_grad()
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(v_net.parameters(), 10.0)
        opt_v.step()

        with torch.no_grad():
            v_next = v_net(nsb).squeeze(-1)
            y_q = rb + gamma * (1.0 - db) * v_next
        q1, q2 = q_net(sb, ab)
        loss_q = F.mse_loss(q1, y_q) + F.mse_loss(q2, y_q)
        opt_q.zero_grad()
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
        opt_q.step()

        with torch.no_grad():
            for p, pt in zip(q_net.parameters(), q_targ.parameters()):
                pt.data.mul_(0.995).add_(p.data, alpha=0.005)
        last_v_loss = float(loss_v.item())
        last_q_loss = float(loss_q.item())

    # 3. Compute state-conditioned IQL advantages + baseline-subtracted episode advantage
    #    EpAdv_i = G_i - V_IQL(s_{i,0}) (invariant to lucky vs hard initial states!)
    with torch.no_grad():
        adv_all = torch.zeros(n_total, device=device)
        v_all = torch.zeros(n_total, device=device)
        for i0 in range(0, n_total, 2048):
            i1 = min(n_total, i0 + 2048)
            q1, q2 = q_targ(Sn_t[i0:i1], A_t[i0:i1])
            v = v_net(Sn_t[i0:i1]).squeeze(-1)
            v_all[i0:i1] = v
            adv_all[i0:i1] = torch.minimum(q1, q2) - v
        adv_z = (adv_all - adv_all.mean()) / adv_all.std().clamp(min=1e-4)

        # Compute spawn-invariant episode advantage: discounted G_0 (in Rn_t units) - V_IQL(s_0)
        v_np = v_all.cpu().numpy()
        rn_np = Rn_t.cpu().numpy()
        ep_adv_arr = np.zeros(n_total, dtype=np.float32)
        s0_i = 0
        for i in range(n_total):
            if ep_end[i]:
                g0 = 0.0
                for t in range(i, s0_i - 1, -1):
                    g0 = float(rn_np[t]) + gamma * g0
                ep_adv_arr[s0_i : i + 1] = g0 - float(v_np[s0_i])
                s0_i = i + 1
        ep_adv_t = torch.tensor(ep_adv_arr, dtype=torch.float32, device=device)
        ret_z = (ep_adv_t - ep_adv_t.mean()) / ep_adv_t.std().clamp(min=1e-4)

        w_comb = torch.exp(
            (beta * adv_z.clamp(-2.5, 2.5) + ret_temp * ret_z.clamp(-2.5, 2.5)).clamp(-8.0, 8.0)
        )
        if top_percentile > 0.0:
            thresh = float(np.percentile(ep_adv_arr, top_percentile))
            w_comb = w_comb * (ep_adv_t >= thresh).float()
            if float(w_comb.sum().item()) < 1e-6:
                w_comb = torch.ones_like(w_comb)
        w_probs = (w_comb / w_comb.sum().clamp(min=1e-8)).detach()

    # 4. Train 2-hidden-layer chunked actor strictly offline via weighted regression + input noise DR
    fc1 = nn.Linear(obs_dim, actor_hidden).to(device)
    fc2 = nn.Linear(actor_hidden, actor_hidden).to(device)
    fc3 = nn.Linear(actor_hidden, k_chunk * act_dim).to(device)
    params = list(fc1.parameters()) + list(fc2.parameters()) + list(fc3.parameters())
    opt_a = torch.optim.Adam(params, lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_a, T_max=max(1, actor_steps), eta_min=1e-4
    )

    last_a_loss = 0.0
    for _ in range(actor_steps):
        bi = torch.multinomial(w_probs, bs, replacement=True)
        sb = Sn_t[bi]
        if obs_noise_std > 0.0:
            sb = sb + torch.randn_like(sb) * obs_noise_std
        h = F.relu(fc2(F.relu(fc1(sb))))
        pred = torch.tanh(fc3(h))
        loss_a = F.mse_loss(pred, AC_t[bi])
        opt_a.zero_grad()
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt_a.step()
        sched.step()
        last_a_loss = float(loss_a.item())

    uniform_scale = float(act_scale_arr[0]) if np.allclose(act_scale_arr, act_scale_arr[0]) else 1.0
    with torch.no_grad():
        policy = CompiledSkillPolicy(
            mode="continuous",
            x_mean=s_mu.squeeze(0).detach().cpu().numpy().astype(np.float32),
            x_std=s_sd.squeeze(0).detach().cpu().numpy().astype(np.float32),
            w1=fc1.weight.detach().cpu().numpy().T.astype(np.float32),
            b1=fc1.bias.detach().cpu().numpy().astype(np.float32),
            w2=fc2.weight.detach().cpu().numpy().T.astype(np.float32),
            b2=fc2.bias.detach().cpu().numpy().astype(np.float32),
            w3=fc3.weight.detach().cpu().numpy().T.astype(np.float32),
            b3=fc3.bias.detach().cpu().numpy().astype(np.float32),
            out_scale=uniform_scale,
            activation="relu",
            chunk_len=k_chunk,
        )

    sample_obs = obs_arr[0]
    t0 = time.perf_counter()
    for _ in range(500):
        policy.act(sample_obs)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 500.0

    stats = {
        "offline_transitions": int(n_total),
        "offline_episodes": int(n_episodes),
        "online_env_queries": 0,
        "chunk_len": int(k_chunk),
        "expectile": float(expectile),
        "v_loss": last_v_loss,
        "q_loss": last_q_loss,
        "actor_mse": last_a_loss,
        "total_train_s": float(time.perf_counter() - t_start),
        "ms_per_step": float(ms_per_step),
    }
    if verbose:
        print(
            f"[offline_distill/IQL-Chunk] {n_total} trans ({n_episodes} eps, online_q=0) "
            f"K={k_chunk} | actor_mse={last_a_loss:.5f} | {stats['total_train_s']:.1f}s | "
            f"{ms_per_step:.4f} ms/step",
            flush=True,
        )
    return policy, stats
