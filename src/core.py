"""Shared components: country scenarios, differentiable crime-drug dynamics,
neural feedback policy, Gymnasium environment for PPO and sparse explicit law."""
import json, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn
from common import CFG, RES
from model import N_STEPS, UMAX, COST

KEYS9 = ["a1", "a2", "th", "beta", "gam", "lam", "d1", "d2", "rho"]
STATES = ["S", "SD", "I", "P", "R"]
UM = torch.tensor(UMAX, dtype=torch.float64)


# ----------------------------- country scenarios -----------------------------
class Countries:
    """Calibrated parameters (best fit and uncertainty ensemble) and initial state of every country."""
    def __init__(s):
        cal = RES / "calibration"
        s.T = pd.read_csv(cal / "country_parameters.csv", index_col=0)
        s.ens = json.loads((cal / "country_ensembles.json").read_text())
        s.T = s.T.loc[[c for c in s.T.index if c in s.ens]]

    def iso(s, regions=None, exclude=None):
        T = s.T
        if regions is not None: T = T[T.region.isin(regions)]
        if exclude is not None: T = T[T.region != exclude]
        return list(T.index)

    def x0(s, iso):
        x = s.T.loc[iso, [f"x_final_{e}" for e in STATES]].values.astype(float); return x / x.sum()

    def p_best(s, iso):
        return {k: float(s.T.loc[iso, k]) for k in KEYS9}

    def p_median(s, isos):
        return {k: float(s.T.loc[isos, k].median()) for k in KEYS9}

    def draw(s, rng, isos, noise_sd=None, conc=400.0):
        """One scenario: random country, member of its ensemble with log-normal noise, perturbed initial state."""
        noise_sd = CFG["training"]["parameter_noise"] if noise_sd is None else noise_sd
        c = isos[rng.integers(len(isos))]; e = s.ens[c][rng.integers(len(s.ens[c]))]
        p = {k: float(e[k] * np.exp(noise_sd * rng.standard_normal())) for k in KEYS9}
        p["a2"] = max(p["a2"], p["a1"])
        x0 = rng.dirichlet(conc * s.x0(c) + 0.05)
        return c, p, x0


# ----------------------------- differentiable dynamics -----------------------------
def step_t(x, c, P):
    """Same dynamics as model.py (u: S^D -> S; v reduces relapse and reoffending; w reduces recruitment)."""
    S, SD, I, Pr, R = x.unbind(-1); u, v, w = c.unbind(-1)
    a1, a2, th, b, g, l, d1, d2, rho = P.unbind(-1)
    e, f = 1 - w, 1 - v
    r1 = a1 * e * S * I; r2 = a2 * e * SD * I; rel = d2 * f * R; rc = rho * f * R
    return torch.stack([S - r1 - th * S * SD + d1 * R + u * SD,
                        SD - r2 + th * S * SD + rel - u * SD,
                        I + r1 + r2 - (l + b) * I + rc,
                        Pr + b * I - g * Pr,
                        R + g * Pr - d1 * R - rel + l * I - rc], -1)


def cost_t(x, c):
    k = COST
    return k["aI"] * x[..., 2] - k["aR"] * x[..., 4] + 0.5 * (k["A"] * c[..., 0] ** 2 + k["B"] * c[..., 1] ** 2 + k["C"] * c[..., 2] ** 2)


def rollout(pol, x0, P, n=N_STEPS):
    x = x0; J = 0
    for i in range(n):
        t = torch.full((x.shape[0], 1), i / n, dtype=torch.float64, device=x.device)
        c = pol(x, t); J = J + cost_t(x, c); x = step_t(x, c, P)
    return J + COST["aI"] * x[:, 2] - COST["aR"] * x[:, 4]


class Policy(nn.Module):
    """Feedback policy network 6 -> 64 -> 64 -> 3 with log-state inputs."""
    def __init__(s, h=64):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(6, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 3)).double()

    def forward(s, x, t):
        z = torch.cat([(torch.log(x.clamp_min(1e-7)) + 5) / 4, t], -1)
        return torch.sigmoid(s.net(z)) * UM.to(x.device)


def as_fn(pol):
    def f(i, x):
        with torch.no_grad():
            return pol(torch.tensor(x)[None], torch.tensor([[i / N_STEPS]], dtype=torch.float64))[0].numpy()
    return f


def batch(countries, rng, isos, B):
    Ps, X = [], []
    for _ in range(B):
        _, p, x0 = countries.draw(rng, isos); Ps.append([p[k] for k in KEYS9]); X.append(x0)
    return torch.tensor(np.array(X)), torch.tensor(np.array(Ps))


# ----------------------------- explicit law (library in log-states) -----------------------------
FEATURE_NAMES = ["lnS", "lnSD", "lnI", "lnP", "lnR", "t"]


def features_np(x, t):
    z = np.r_[np.log(np.maximum(x, 1e-7)), t]
    return np.r_[1.0, z, [z[a] * z[b] for a, b in itertools.combinations_with_replacement(range(6), 2)]]


def bib_names():
    return ["1"] + FEATURE_NAMES + [f"{FEATURE_NAMES[a]}*{FEATURE_NAMES[b]}" for a, b in itertools.combinations_with_replacement(range(6), 2)]


def features_t(x, t):
    z = torch.cat([torch.log(x.clamp_min(1e-7)), t], -1)
    cols = [torch.ones_like(t[:, 0])] + [z[:, j] for j in range(6)]
    cols += [z[:, a] * z[:, b] for a, b in itertools.combinations_with_replacement(range(6), 2)]
    return torch.stack(cols, 1)


def law_fn(XI):
    def f(i, x):
        return UMAX / (1 + np.exp(-(features_np(x, i / N_STEPS) @ XI.T)))
    return f


def law_text(XI, numbers=3):
    labels = bib_names(); out = []
    for j, cn in enumerate(["u", "v", "w"]):
        terms = [f"{c:+.{numbers}g}" + ("" if n == "1" else f"·{n}") for c, n in zip(XI[j], labels) if c != 0]
        out.append(f"{cn}(x,t) = {UMAX[j]}·σ( " + " ".join(terms) + " )")
    return out


# ----------------------------- PPO environment -----------------------------
def global_env(isos, seed=0):
    import gymnasium as gym
    from model import step, running_cost, terminal_cost

    class CrimeDrugEnv(gym.Env):
        def __init__(s):
            s.country = Countries(); s.rng = np.random.default_rng(seed)
            s.observation_space = gym.spaces.Box(-20, 5, (6,), np.float32)
            s.action_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        def obs(s): return np.append((np.log(np.maximum(s.x, 1e-7)) + 5) / 4, s.i / N_STEPS).astype(np.float32)
        def reset(s, seed=None, options=None):
            _, s.p, s.x = s.country.draw(s.rng, isos); s.i = 0; return s.obs(), {}
        def step(s, a):
            c = (np.clip(a, -1, 1) + 1) / 2 * UMAX
            r = -running_cost(s.x, c); s.x = step(s.x, c, s.p); s.i += 1
            done = s.i >= N_STEPS
            if done: r -= terminal_cost(s.x)
            return s.obs(), float(100 * r), done, False, {}       # reward scaled by 100 for PPO
    return CrimeDrugEnv()


def ppo_fn(model):
    def f(i, x):
        o = np.append((np.log(np.maximum(x, 1e-7)) + 5) / 4, i / N_STEPS).astype(np.float32)
        a, _ = model.predict(o, deterministic=True); return (np.clip(a, -1, 1) + 1) / 2 * UMAX
    return f
