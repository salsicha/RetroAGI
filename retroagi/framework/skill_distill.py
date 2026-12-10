"""Domain-agnostic Stage 1->2 MBPO skill distiller (zero domain imports).

Trains an ensemble of dynamics world models on bounded exploratory transitions
from a continuous-action environment, runs short-horizon branched rollouts
strictly inside the distilled world ensemble to train a compact actor-critic
(TD3), and exports the actor as a pure-NumPy ``CompiledSkillPolicy`` (<0.01 ms
per step, zero PyTorch at runtime).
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
    rounds: int = 20,
    steps_per_round: int = 1000,
    episode_len: int = 250,
    world_hidden: int = 200,
    n_models: int = 5,
    actor_hidden: int = 64,
    critic_hidden: int = 256,
    max_horizon: int = 6,
    seed: int = 0,
    verbose: bool = True,
) -> Tuple[CompiledSkillPolicy, dict]:
    """Distill a continuous-action motor skill via a GPU/CPU MBPO world
    ensemble and export it as a pure-NumPy ``CompiledSkillPolicy``.

    ``done_fn(next_obs_tensor)`` optionally returns a float mask ``[B, 1]`` of
    terminal states during model rollouts (defaults to non-terminating).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    class _WorldNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim + act_dim, world_hidden),
                nn.SiLU(),
                nn.Linear(world_hidden, world_hidden),
                nn.SiLU(),
                nn.Linear(world_hidden, obs_dim + 1),
            )

        def forward(self, x):
            return self.net(x)

    class _Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(obs_dim, actor_hidden)
            self.fc2 = nn.Linear(actor_hidden, act_dim)

        def forward(self, x):
            return torch.tanh(self.fc2(torch.tanh(self.fc1(x)))) * act_scale

    class _Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.q1 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, critic_hidden),
                nn.ReLU(),
                nn.Linear(critic_hidden, critic_hidden),
                nn.ReLU(),
                nn.Linear(critic_hidden, 1),
            )
            self.q2 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, critic_hidden),
                nn.ReLU(),
                nn.Linear(critic_hidden, critic_hidden),
                nn.ReLU(),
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
                u = np.clip(policy_fn(obs) + rng.normal(0.0, noise, act_dim), -act_scale, act_scale).astype(np.float32)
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

    actor = _Actor().to(device)
    actor_t = _Actor().to(device)
    actor_t.load_state_dict(actor.state_dict())
    critic = _Critic().to(device)
    critic_t = _Critic().to(device)
    critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-3)

    models = [_WorldNet().to(device) for _ in range(n_models)]
    opt_ws = [torch.optim.Adam(m.parameters(), lr=2e-3) for m in models]

    M_cap = 180_000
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
            w2=np.zeros((0, 0), dtype=np.float32),
            b2=np.zeros((0,), dtype=np.float32),
            w3=actor.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
            b3=actor.fc2.bias.detach().cpu().numpy().astype(np.float32),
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
        n_fit = 350 if rnd == 0 else 120
        for wm, opt_w in zip(models, opt_ws):
            wm.train()
            for _ in range(n_fit):
                idx = torch.randint(0, N, (256,), device=device)
                loss = F.mse_loss(wm(X_w[idx]), Y_w[idx])
                opt_w.zero_grad()
                loss.backward()
                opt_w.step()
            wm.eval()

        H = min(max_horizon, 1 + rnd // 3)
        with torch.no_grad():
            B = 4000
            idx = torch.randint(0, N, (B,), device=device)
            s = S[idx]
            for h in range(H):
                sn = (s - mu) / sd
                a = (actor(sn) + torch.randn(B, act_dim, device=device) * (0.15 * act_scale)).clamp(-act_scale, act_scale)
                wm = models[(rnd + h) % n_models]
                out = wm(torch.cat([sn, a / act_scale], dim=1))
                ns = s + out[:, :obs_dim] * sd
                r = out[:, obs_dim : obs_dim + 1] * r_scale
                dead = done_fn(ns) if done_fn is not None else torch.zeros(B, 1, device=device)
                end = min(M_ptr + B, M_cap)
                k_n = end - M_ptr
                M_s[M_ptr:end] = s[:k_n]
                M_a[M_ptr:end] = a[:k_n]
                M_r[M_ptr:end] = r[:k_n]
                M_ns[M_ptr:end] = ns[:k_n]
                M_d[M_ptr:end] = dead[:k_n]
                M_ptr = (M_ptr + k_n) % M_cap
                M_len = min(M_cap, M_len + k_n)
                s = ns

        for it in range(500):
            nm, nr = 230, 26
            im = torch.randint(0, M_len, (nm,), device=device)
            ir = torch.randint(0, N, (nr,), device=device)
            s = torch.cat([M_s[im], S[ir]], dim=0)
            a = torch.cat([M_a[im], A[ir]], dim=0)
            r = torch.cat([M_r[im], R[ir]], dim=0)
            ns = torch.cat([M_ns[im], NS[ir]], dim=0)
            d = torch.cat([M_d[im], D[ir]], dim=0)
            sn = (s - mu) / sd
            nsn = (ns - mu) / sd
            with torch.no_grad():
                na = (actor_t(nsn) + (torch.randn_like(a) * (0.15 * act_scale)).clamp(-0.3 * act_scale, 0.3 * act_scale)).clamp(
                    -act_scale, act_scale
                )
                tq1, tq2 = critic_t(nsn, na)
                y = r + 0.99 * (1.0 - d) * torch.minimum(tq1, tq2)
            q1, q2 = critic(sn, a)
            c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad()
            c_loss.backward()
            opt_c.step()
            if it % 2 == 0:
                a_loss = -critic(sn, actor(sn))[0].mean()
                opt_a.zero_grad()
                a_loss.backward()
                opt_a.step()
                for p, pt in zip(actor.parameters(), actor_t.parameters()):
                    pt.data.mul_(0.995).add_(0.005 * p.data)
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
                    f"[skill_distill] rnd={rnd:2d}/{rounds} trans={len(R_s):5d} H={H} "
                    f"elapsed={time.perf_counter() - t_start:4.1f}s eval_score={ms:7.1f}",
                    flush=True,
                )

        if rnd < rounds - 1:
            _collect(pol_now.act, steps_per_round, noise=0.18 * act_scale)

    env.close()
    assert best_policy is not None
    # Benchmark pure-NumPy inference speed.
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
