"""Step 4b. Realistic out-of-sample evaluation of the trained policies (no retraining).

  (1) State consistent with parameters: a scenario starts from the final state of its own fitted trajectory
      (I0 and S^D0 re-estimated with the rates fixed for ensemble members; the draw's own values for posterior draws).
  (2) Distinct draws only.
  (3) Plausibility filter: without control, the five-year change of the prison population must lie between the
      1st and 99th percentiles of the changes observed in the panel, and I must stay below 10%.
  (4) Informed references without training: open-loop PMP and PMP-MPC with the country's MAP model, and a robust
      open loop optimised in expectation over the country's parameter uncertainty.
  (5) Noisy condition: the reference is PMP-MPC with the true parameters on the same noisy trajectory.
Two scenario sets:
  "multistart": all calibrated countries, up to 3 distinct members of each country's multi-start ensemble;
  "mcmc":       twelve case-study countries, N_POST draws of their posterior.
"""
import os, sys, json, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from scipy.optimize import least_squares
from common import CFG, RES, PANEL, log_msg, summary
from model import simulate, pmp_solve, N_STEPS
import core as M
import step2_calibration as E2

QUICK = "--quick" in sys.argv
N_ENS, N_POST, I_MAX = 3, 20, 0.10
NOISE = CFG["evaluation"]["state_noise"]
OUT_SUBDIR = RES / "training"; OUT = RES / "evaluation_realistic"; OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "evaluation.log"
PAN = pd.read_csv(PANEL / "panel_country_year.csv")
MCMC_COUNTRIES = ["MAR", "FRA", "USA", "BRA", "ZAF", "IND", "JPN", "MEX", "TUN", "DEU", "AUS", "COL"]


# ----------------------------- empirical plausibility filter -----------------------------
def growth_limits():
    r = []
    for _, d in PAN.dropna(subset=["prison_rate"]).groupby("iso3"):
        s = d[d.prison_rate > 0].set_index("year").prison_rate
        for a in s.index:
            if a + 5 in s.index: r.append(s[a + 5] / s[a])
    r = np.array(r); return float(np.percentile(r, 1)), float(np.percentile(r, 99)), len(r)


def data_cfg(iso):
    d = PAN[PAN.iso3 == iso].dropna(subset=["prison_rate"]).sort_values("year"); d = d[d.prison_rate > 0]
    pc = d.cannabis_prev.mean() if "cannabis_prev" in d else np.nan
    sd_c = float(np.clip(pc / 100, 0.005, 0.25)) if np.isfinite(pc) else E2.C["sd_target"]
    return d.year.values.astype(int), d.prison_rate.values * 1e-5, sd_c


def final_state(iso, p, I0, SD0):
    n_years, obs, _ = data_cfg(iso)
    xs = E2.trajectory(np.array([p[k] for k in E2.KEYS]), I0, SD0, obs[0], 12 * (n_years[-1] - n_years[0]))
    return xs[-1] / xs[-1].sum(), float(xs[:, 2].max())


def refit_x0(iso, p, I0, SD0):
    """Ensemble member: I0 and S^D0 re-estimated with the rates fixed (same residuals as step 2)."""
    n_years, obs, sd_c = data_cfg(iso); zp = np.log([p[k] for k in E2.KEYS])
    s = least_squares(lambda z: E2.residuals(np.r_[zp, z], n_years, obs, sd_c), np.log([I0, SD0]),
                      bounds=(np.full(2, -12), np.full(2, np.log(0.95))), max_nfev=200)
    return final_state(iso, p, *np.exp(s.x))


def plausible(p, x0, limits):
    xs, _, _ = simulate(lambda i, x: np.zeros(3), p, x0)
    g = xs[-1, 3] / xs[0, 3]
    return bool(limits[0] <= g <= limits[1] and xs[:, 2].max() <= I_MAX), float(g), float(xs[:, 2].max())


# ----------------------------- informed references (no training) -----------------------------
def mpc_fn(p_model, iters=300, tol=1e-7):
    state = {"C": None}
    def f(i, x):
        n = N_STEPS - i
        C0 = None if state["C"] is None else np.vstack([state["C"][1:], state["C"][-1:]])[:n]
        C, *_ = pmp_solve(p_model, x, n, iters=iters, tol=tol, C0=C0); state["C"] = C; return C[0]
    return f


def robust_open_loop(p_list, x0, iters=150):
    """Schedule c_0..c_{N-1} minimising the expected J over the country's parameter sets (gradient descent)."""
    P = torch.tensor([[p[k] for k in M.KEYS9] for p in p_list], dtype=torch.float64)
    X0 = torch.tensor(np.tile(x0, (len(p_list), 1)), dtype=torch.float64)
    Z = torch.full((N_STEPS, 3), -2.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([Z], lr=0.1)
    for _ in range(iters):
        C = torch.sigmoid(Z) * M.UM
        J = M.rollout(lambda x, t: C[int(round(t[0, 0].item() * N_STEPS))].expand(x.shape[0], 3), X0, P).mean()
        opt.zero_grad(); J.backward(); opt.step()
    Cf = (torch.sigmoid(Z) * M.UM).detach().numpy()
    return lambda i, x: Cf[i]


# ----------------------------- scenarios -----------------------------
def country_scenarios(iso, countries, limits):
    out = []
    reg = countries.T.loc[iso, "region"]
    # (a) multi-start ensemble: distinct members
    seen, members = set(), []
    for e in countries.ens[iso]:
        key = tuple(np.round([e[k] for k in M.KEYS9], 8))
        if key not in seen: seen.add(key); members.append(e)
    for k, e in enumerate(members[:N_ENS]):
        x0, _ = refit_x0(iso, e, countries.T.loc[iso, "I0"], countries.T.loc[iso, "SD0"])
        ok, g, im = plausible(e, x0, limits)
        out.append(dict(set="multistart", iso3=iso, region=reg, draw=k, p=e, x0=x0, plausible=ok, growth5=g, Imax0=im))
    # (b) MCMC posterior
    if iso in MCMC_COUNTRIES and (RES / "calibration_bayes" / f"posterior_{iso}.npz").exists():
        z = np.load(RES / "calibration_bayes" / f"posterior_{iso}.npz")
        flat = z["chain"].reshape(-1, z["chain"].shape[-1]).astype(float)
        rng = np.random.default_rng(zlib.crc32(iso.encode()) + 11)
        for k, j in enumerate(rng.choice(len(flat), N_POST, replace=False)):
            v = np.exp(flat[j]); p = dict(zip(M.KEYS9, v[:9].tolist())); p["a2"] = max(p["a2"], p["a1"])
            x0, _ = final_state(iso, p, v[9], v[10])
            ok, g, im = plausible(p, x0, limits)
            out.append(dict(set="mcmc", iso3=iso, region=reg, draw=k, p=p, x0=x0, plausible=ok, growth5=g, Imax0=im))
    return out


def methods(fold, countries, iso, x0, post=None):
    tr = countries.iso(exclude=fold); pm = countries.p_median(tr); pc = countries.p_best(iso)
    out = {}
    C_med, *_ = pmp_solve(pm, x0); out["PMP median (OL)"] = lambda: (lambda i, x: C_med[i])
    out["PMP-MPC median"] = lambda: mpc_fn(pm)
    C_cal, *_ = pmp_solve(pc, x0); out["PMP country (OL)"] = lambda: (lambda i, x: C_cal[i])
    out["PMP-MPC country"] = lambda: mpc_fn(pc)
    uncert = post if post is not None else countries.ens[iso]
    rob = robust_open_loop(uncert, x0); out["Robust OL country"] = lambda: rob
    for g in CFG["training"]["seeds"]:
        pol = M.Policy(); pol.load_state_dict(torch.load(OUT_SUBDIR / fold / f"dl_g{g}.pt")); fn = M.as_fn(pol)
        out[f"DL g{g}"] = (lambda fn=fn: fn)
    from stable_baselines3 import PPO
    fp = M.ppo_fn(PPO.load(OUT_SUBDIR / fold / "ppo_g0.zip", device="cpu")); out["PPO"] = (lambda fn=fp: fn)
    fl = M.law_fn(np.load(OUT_SUBDIR / fold / "law_thr0.3.npy")); out["Explicit law"] = (lambda fn=fl: fn)
    out["No control"] = lambda: (lambda i, x: np.zeros(3))
    return out


def evaluate(sc):
    torch.set_num_threads(1)
    countries = M.Countries(); iso, p, x0 = sc["iso3"], sc["p"], sc["x0"]
    post = None
    if sc["set"] == "mcmc":                        # country uncertainty = 32 other posterior draws
        z = np.load(RES / "calibration_bayes" / f"posterior_{iso}.npz")
        flat = np.exp(z["chain"].reshape(-1, z["chain"].shape[-1]).astype(float))
        rng = np.random.default_rng(zlib.crc32(iso.encode()) + 99)
        post = [dict(zip(M.KEYS9, v[:9].tolist())) for v in flat[rng.choice(len(flat), 32, replace=False)]]
    meth = methods(sc["region"], countries, iso, x0, post)
    _, _, J_or, *_ = pmp_solve(p, x0)
    lines = []
    for cond, noise_sd in [("exact", None), ("noisy", NOISE)]:
        seed_id = 1000 + sc["draw"]
        ref = J_or
        if noise_sd is not None:                      # noisy reference: MPC with the true parameters, same noise
            _, _, ref = simulate(mpc_fn(p), p, x0, noise=noise_sd, rng=np.random.default_rng(seed_id))
        for item_name, mk in meth.items():
            fn = mk(); t0 = time.time()
            xs, cs, J = simulate(fn, p, x0, noise=noise_sd, rng=np.random.default_rng(seed_id))
            ms = 1000 * (time.time() - t0) / N_STEPS
            lines.append(dict(set=sc["set"], iso3=iso, region=sc["region"], draw=sc["draw"], condition=cond,
                               method=item_name, J=J, J_ref=ref, Imax=xs[:, 2].max(), Icum=xs[:, 2].sum(), ms=ms,
                               u_mean=cs[:, 0].mean(), v_mean=cs[:, 1].mean(), w_mean=cs[:, 2].mean()))
    d = pd.DataFrame(lines)
    J0 = d[d.method == "No control"].set_index("condition").J
    d["J_none"] = d.condition.map(J0)
    return d


if __name__ == "__main__":
    countries = M.Countries(); limits = growth_limits()
    log_msg(f"five-year prison growth bounds (1st-99th percentile, {limits[2]} pairs): {limits[0]:.3f} - {limits[1]:.3f}", LOG)
    isos = countries.iso()
    if QUICK: isos = [i for i in ["MAR", "FRA", "BFA", "ROU", "USA"] if i in isos][:4]
    with Pool(min(os.cpu_count(), 14)) as pool:
        S = sum(pool.starmap(country_scenarios, [(i, countries, limits) for i in isos]), [])
    T = pd.DataFrame([{k: v for k, v in s.items() if k not in ("p", "x0")} | {f"x0_{e}": s["x0"][j] for j, e in enumerate(M.STATES)}
                      | {k: s["p"][k] for k in M.KEYS9} for s in S])
    T.to_csv(OUT / "scenarios.csv", index=False)
    keep = [s for s in S if s["plausible"]]
    json.dump(dict(growth5_low=limits[0], growth5_high=limits[1], n_pairs=limits[2], I_max=I_MAX,
                   n_scenarios=len(S), n_plausible=len(keep),
                   per_set={j: [int((T.set == j).sum()), int(((T.set == j) & T.plausible).sum())] for j in T.set.unique()}),
              open(OUT / "filter.json", "w"), indent=1)
    log_msg(f"scenarios: {len(S)} built, {len(keep)} plausible", LOG)
    pieces = []
    with Pool(min(os.cpu_count(), 14)) as pool:
        for k, d in enumerate(pool.imap_unordered(evaluate, keep)):
            pieces.append(d)
            if k % 20 == 0: log_msg(f"  {k + 1}/{len(keep)}", LOG)
    D = pd.concat(pieces, ignore_index=True)
    D["seed"] = D.method.str.extract(r"g(\d)$")[0]
    D["method"] = D.method.str.replace(r" g\d$", "", regex=True)
    D["regret"] = D.J - D.J_ref
    D["attainable_gain"] = D.J_none - D.J_ref
    D["relative_regret"] = np.where(D.attainable_gain >= 0.01 * D.J_none, D.regret / D.attainable_gain, np.nan)
    D["worse_than_none"] = (D.J - D.J_none) > 0.01 * D.J_none
    D.to_csv(OUT / "episodes.csv", index=False)
    lines = []
    for (scen_set, cond), G in D.groupby(["set", "condition"]):
        lines.append(f"--- {scen_set} / {cond}: {G.iso3.nunique()} countries, {len(G[G.method == 'No control'])} scenarios")
        for m, g in sorted(G.groupby("method"), key=lambda t: t[1].regret.mean()):
            lines.append(f"{m:24s} regret {g.regret.mean():.4f}  median rel. {np.nanmedian(g.relative_regret):.3f}  "
                          f"worse than no control {100 * g.worse_than_none.mean():.1f}%  {g.ms.mean():.2f} ms")
    summary("Step 4b: realistic out-of-sample evaluation", lines)
    with open(LOG, "a", encoding="utf-8") as f: f.write("\n".join(lines) + "\n")
