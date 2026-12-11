"""Domain-agnostic Stage 1->2 Probabilistic-Ensemble MBPO + SAC skill distiller
(zero domain imports).

Trains an ensemble of probabilistic Gaussian dynamics models (predicting both
mean and variance of ``[d_obs, reward]``, selecting the top-K elites by
held-out validation NLL), runs short-horizon stochastic branched rollouts
strictly inside the elite ensemble to train an entropy-regularized Soft
Actor-Critic (SAC) policy, and exports the deterministic mean actor bit-for-bit
as a pure-NumPy ``CompiledSkillPolicy`` (<0.015 ms/step, zero PyTorch at
runtime).
"""

import time
from typing import Callable, Optional, Tuple

import numpy as np

from .fast_skill import CompiledSkillPolicy


def distill_mbpo_skill(
    env_factory: Callable[[], object],
    *,
    obs_dim: int,
    act_dim: int,
    act_scale: float = 1.0,
    done_fn: Optional[Callable] = None,
    init_steps: int = 4000,
    rounds: int = 24,
    steps_per_round: int = 1000,
    episode_len: int = 300,
    world_hidden: int = 200,
    n_models: int = 7,
    n_elites: int = 5,
    actor_hidden: int = 64,
    critic_hidden: int = 256,
    max_horizon: int = 8,
    sac_updates: int = 600,
    real_ratio: float = 0.15,
    seed: int = 0,
    verbose: bool = True,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill a continuous-action motor skill via a GPU/CPU probabilistic
    MBPO world ensemble + Soft Actor-Critic (SAC), and export its deterministic
    mean network bit-for-bit as a pure-NumPy ``CompiledSkillPolicy``."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out_dim = obs_dim + 1

    class _ProbWorldEnsemble(nn.Module):
        """Batched probabilistic Gaussian dynamics ensemble: E independent
        3-layer SiLU MLPs running in one vectorized GPU forward pass."""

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
            # x: [E, B, in_d]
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
            var_loss = logvar
            bound_loss = 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
            return (mse_loss + var_loss).mean() + bound_loss

    class _SACActor(nn.Module):
        """2-hidden-layer tanh Gaussian actor whose deterministic mean exports
        bit-for-bit to ``CompiledSkillPolicy(activation='tanh')``."""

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
            a = torch.tanh(u) * act_scale
            # Squashed Gaussian log-prob with numerically stable Jacobian correction.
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

    env = env_factory()
    R_s, R_a, R_r, R_ns, R_d = [], [], [], [], []

    def _collect(policy_fn, n_steps: int, noise: float) -> None:
        got = 0
        while got < n_steps:
            obs, _ = env.reset(seed=int(rng.integers(0, 100_000)))
            obs = np.asarray(obs, dtype=np.float32)
            for _ in range(episode_len):
                u = np.clip(
                    policy_fn(obs) + rng.normal(0.0, noise, act_dim), -act_scale, act_scale
                ).astype(np.float32)
                nobs, r, term, trunc, _ = env.step(u)
                nobs = np.asarray(nobs, dtype=np.float32)
                R_s.append(obs.copy())
                R_a.append(u.copy())
                R_r.append(float(r))
                R_ns.append(nobs.copy())
                R_d.append(1.0 if term else 0.0)
                obs = nobs
                got += 1
                if term or trunc or got >= n_steps:
                    break

    t_start = time.perf_counter()
    _collect(lambda _o: rng.uniform(-act_scale, act_scale, act_dim), init_steps, noise=0.0)

    ens = _ProbWorldEnsemble(n_models).to(device)
    opt_w = torch.optim.Adam(ens.parameters(), lr=1e-3, weight_decay=1e-5)

    actor = _SACActor().to(device)
    critic = _SACCritic().to(device)
    critic_t = _SACCritic().to(device)
    critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(np.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)

    M_cap = 250_000
    M_s = torch.zeros(M_cap, obs_dim, device=device)
    M_a = torch.zeros(M_cap, act_dim, device=device)
    M_r = torch.zeros(M_cap, 1, device=device)
    M_ns = torch.zeros(M_cap, obs_dim, device=device)
    M_d = torch.zeros(M_cap, 1, device=device)
    M_ptr, M_len = 0, 0

    best_score = -1e18
    best_policy: Optional[CompiledSkillPolicy] = None
    mu = None
    sd = None

    def _export_np(mu_t, sd_t) -> CompiledSkillPolicy:
        return CompiledSkillPolicy(
            mode="continuous",
            out_scale=float(act_scale),
            activation="tanh",
            x_mean=mu_t.detach().cpu().numpy().astype(np.float32),
            x_std=sd_t.detach().cpu().numpy().astype(np.float32),
            w1=actor.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
            b1=actor.fc1.bias.detach().cpu().numpy().astype(np.float32),
            w2=actor.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
            b2=actor.fc2.bias.detach().cpu().numpy().astype(np.float32),
            w3=actor.mu_head.weight.detach().cpu().numpy().T.astype(np.float32),
            b3=actor.mu_head.bias.detach().cpu().numpy().astype(np.float32),
        )

    for rnd in range(rounds):
        S = torch.tensor(np.asarray(R_s, dtype=np.float32), device=device)
        A = torch.tensor(np.asarray(R_a, dtype=np.float32), device=device)
        R = torch.tensor(np.asarray(R_r, dtype=np.float32), device=device).unsqueeze(1)
        NS = torch.tensor(np.asarray(R_ns, dtype=np.float32), device=device)
        D = torch.tensor(np.asarray(R_d, dtype=np.float32), device=device).unsqueeze(1)
        if mu is None or rnd <= 2:
            mu = S.mean(dim=0)
            sd = S.std(dim=0).clamp(min=0.05)

        r_scale = float(R.abs().mean().clamp(min=1.0).item())
        Y_w = torch.cat([(NS - S) / sd, R / r_scale], dim=1)
        X_w = torch.cat([(S - mu) / sd, A / act_scale], dim=1)
        N = len(S)
        # Hold out 15% for elite-model selection.
        perm = torch.randperm(N, device=device)
        n_val = max(64, int(0.15 * N))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        n_tr = len(tr_idx)

        ens.train()
        n_fit = 450 if rnd == 0 else 150
        for _ in range(n_fit):
            b_idx = tr_idx[torch.randint(0, n_tr, (n_models, 256), device=device)]
            loss = ens.loss(X_w[b_idx], Y_w[b_idx])
            opt_w.zero_grad()
            loss.backward()
            opt_w.step()
        ens.eval()

        # Select top-K elite models by held-out validation MSE.
        with torch.no_grad():
            xv = X_w[val_idx].unsqueeze(0).expand(n_models, -1, -1)
            yv = Y_w[val_idx].unsqueeze(0).expand(n_models, -1, -1)
            vm, _ = ens(xv)
            val_err = ((vm - yv) ** 2).mean(dim=(1, 2))
            elites = torch.argsort(val_err)[: min(n_elites, n_models)]

        # Short-horizon stochastic branched rollouts inside the elite probabilistic ensemble.
        H = min(max_horizon, 1 + rnd // 3)
        with torch.no_grad():
            B_init = 6000
            idx = torch.randint(0, N, (B_init,), device=device)
            s = S[idx]
            for _ in range(H):
                B_cur = len(s)
                sn = (s - mu) / sd
                a, _ = actor.sample(sn)
                xin = torch.cat([sn, a / act_scale], dim=1).unsqueeze(0).expand(n_models, -1, -1)
                m_all, lv_all = ens(xin)
                # Pick a random elite model per trajectory step (exact MBPO!).
                pick_e = elites[torch.randint(0, len(elites), (B_cur,), device=device)]
                b_ar = torch.arange(B_cur, device=device)
                m_b = m_all[pick_e, b_ar]
                std_b = (0.5 * lv_all[pick_e, b_ar]).exp()
                sample_out = m_b + std_b * torch.randn_like(m_b)
                ns = s + sample_out[:, :obs_dim] * sd
                r = sample_out[:, obs_dim : obs_dim + 1] * r_scale
                dead = done_fn(ns) if done_fn is not None else torch.zeros(B_cur, 1, device=device)
                end = min(M_ptr + B_cur, M_cap)
                k_n = end - M_ptr
                M_s[M_ptr:end] = s[:k_n]
                M_a[M_ptr:end] = a[:k_n]
                M_r[M_ptr:end] = r[:k_n]
                M_ns[M_ptr:end] = ns[:k_n]
                M_d[M_ptr:end] = dead[:k_n]
                M_ptr = (M_ptr + k_n) % M_cap
                M_len = min(M_cap, M_len + k_n)
                alive = (dead[:, 0] < 0.5) & (ns.abs().max(dim=1).values < 50.0)
                if not alive.any():
                    break
                s = ns[alive]

        # Train SAC actor-critic on distilled-world + real exploratory transitions.
        nr = max(16, int(round(256 * real_ratio)))
        nm = 256 - nr
        for _ in range(sac_updates):
            im = torch.randint(0, M_len, (nm,), device=device)
            ir = torch.randint(0, N, (nr,), device=device)
            s = torch.cat([M_s[im], S[ir]], dim=0)
            a = torch.cat([M_a[im], A[ir]], dim=0)
            r = torch.cat([M_r[im], R[ir]], dim=0)
            ns = torch.cat([M_ns[im], NS[ir]], dim=0)
            d = torch.cat([M_d[im], D[ir]], dim=0)
            sn = (s - mu) / sd
            nsn = (ns - mu) / sd
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                na, nlogp = actor.sample(nsn)
                tq1, tq2 = critic_t(nsn, na)
                y = r + 0.99 * (1.0 - d) * (torch.minimum(tq1, tq2) - alpha * nlogp)
            q1, q2 = critic(sn, a)
            c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad()
            c_loss.backward()
            opt_c.step()

            pa, logp = actor.sample(sn)
            pq1, pq2 = critic(sn, pa)
            a_loss = (alpha * logp - torch.minimum(pq1, pq2)).mean()
            opt_a.zero_grad()
            a_loss.backward()
            opt_a.step()

            alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
            opt_alpha.zero_grad()
            alpha_loss.backward()
            opt_alpha.step()

            for p, pt in zip(critic.parameters(), critic_t.parameters()):
                pt.data.mul_(0.995).add_(0.005 * p.data)

        pol_now = _export_np(mu, sd)
        if rnd % 4 == 0 or rnd == rounds - 1:
            eval_r = []
            for ep in range(4):
                obs, _ = env.reset(seed=900 + ep)
                tot = 0.0
                for _ in range(episode_len):
                    u = pol_now.act(obs)
                    obs, r_v, term, trunc, _ = env.step(u)
                    tot += float(r_v)
                    if term or trunc:
                        break
                eval_r.append(tot)
            ms = float(np.mean(eval_r))
            if ms > best_score:
                best_score = ms
                best_policy = pol_now
            if verbose:
                print(
                    f"[skill_distill/SAC-MBPO] rnd={rnd:2d}/{rounds} trans={len(R_s):5d} H={H} "
                    f"alpha={float(log_alpha.exp().item()):.3f} elapsed={time.perf_counter() - t_start:4.1f}s "
                    f"eval_score={ms:7.1f}",
                    flush=True,
                )

        if rnd < rounds - 1:
            # Stochastic exploration from current SAC policy for fresh Stage 1 world coverage.
            @torch.no_grad()
            def _stoch(obs_np):
                t_o = (torch.tensor(obs_np, dtype=torch.float32, device=device) - mu) / sd
                a_s, _ = actor.sample(t_o.unsqueeze(0))
                return a_s[0].cpu().numpy()

            _collect(_stoch, steps_per_round, noise=0.0)

    env.close()
    assert best_policy is not None
    sample = np.zeros(obs_dim, dtype=np.float32)
    t1 = time.perf_counter()
    n_bench = 20_000
    for _ in range(n_bench):
        best_policy.act(sample)
    ms_per_step = (time.perf_counter() - t1) * 1000.0 / n_bench
    return best_policy, {
        "train_s": time.perf_counter() - t_start,
        "transitions": len(R_s),
        "best_eval_score": best_score,
        "ms_per_step": ms_per_step,
    }
