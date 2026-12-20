"""Step 4. Naive out-of-sample evaluation (held-out region), kept to quantify the effect of inconsistent initial states.

Each scenario takes the true parameters from a member of the country's ensemble but starts from the final state of the
best fit; step 4b shows that this creates artificial crime explosions. Outputs of this step are also used for the
learning curves and the seed reproducibility figures.
Methods: PMP oracle (true parameters, J*), open-loop PMP and PMP-MPC with the median parameters of the training
countries, open-loop PMP with the country's best fit, differentiable policy (3 seeds), PPO, explicit law (threshold 0.3)
and no control. Exact dynamics and 3% multiplicative log-normal state noise.
Metrics: J, regret J - J*, efficiency 100 (J0 - J)/(J0 - J*) when J0 - J* >= 1% of J0, CVaR95 of the regret,
peak and cumulative I, Pontryagin KKT residual, computing time per decision.

Usage: python step4_naive_evaluation.py [--quick] [--no-mpc]
"""
import os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from common import CFG, RES, log_msg, summary, bootstrap_ic
from model import simulate, pmp_solve, kkt_residual, N_STEPS
import core as M

QUICK = "--quick" in sys.argv; NO_MPC = "--no-mpc" in sys.argv
EV = CFG["evaluation"]; OUT_SUBDIR = RES / "training"; OUT = RES / "evaluation"; LOG = OUT / "evaluation.log"


def mpc_fn(p_model):
    state = {"C": None}
    def f(i, x):
        n = N_STEPS - i
        C0 = None if state["C"] is None else np.vstack([state["C"][1:], state["C"][-1:]])[:n]
        C, *_ = pmp_solve(p_model, x, n, iters=300, tol=1e-7, C0=C0); state["C"] = C; return C[0]
    return f


def methods(fold, countries, iso):
    tr = countries.iso(exclude=fold); pm = countries.p_median(tr); x0 = countries.x0(iso)
    out = {}
    C_med, *_ = pmp_solve(pm, x0); out["PMP median (OL)"] = lambda: (lambda i, x: C_med[i])
    C_cal, *_ = pmp_solve(countries.p_best(iso), x0); out["PMP calibrated (OL)"] = lambda: (lambda i, x: C_cal[i])
    if not NO_MPC: out["PMP-MPC median"] = lambda: mpc_fn(pm)
    for g in CFG["training"]["seeds"]:
        f = OUT_SUBDIR / fold / f"dl_g{g}.pt"
        if f.exists():
            pol = M.Policy(); pol.load_state_dict(torch.load(f)); fn = M.as_fn(pol)
            out[f"DL g{g}"] = (lambda fn=fn: fn)
    f = OUT_SUBDIR / fold / "ppo_g0.zip"
    if f.exists():
        from stable_baselines3 import PPO
        fn = M.ppo_fn(PPO.load(f, device="cpu")); out["PPO"] = (lambda fn=fn: fn)
    f = OUT_SUBDIR / fold / "law_thr0.3.npy"
    if f.exists():
        fn = M.law_fn(np.load(f)); out["Explicit law"] = (lambda fn=fn: fn)
    out["No control"] = lambda: (lambda i, x: np.zeros(3))
    return out


def evaluate_country(args):
    fold, iso = args
    torch.set_num_threads(1)
    countries = M.Countries(); rng = np.random.default_rng(zlib.crc32(iso.encode()) + 7)
    meth = methods(fold, countries, iso); lines = []
    ens = countries.ens[iso]
    for k in range(1 if QUICK else EV["draws_per_country"]):
        p = dict(ens[rng.integers(len(ens))]); x0 = countries.x0(iso)
        C_or, _, J_or, *_ = pmp_solve(p, x0)
        for cond, noise_sd in [("exact", None), ("noisy", EV["state_noise"])]:
            seed_id = 1000 + k
            for item_name, mk in meth.items():
                fn = mk(); t0 = time.time()
                xs, cs, J = simulate(fn, p, x0, noise=noise_sd, rng=np.random.default_rng(seed_id))
                ms = 1000 * (time.time() - t0) / N_STEPS
                lines.append(dict(fold=fold, iso3=iso, region=countries.T.loc[iso, "region"], draw=k, condition=cond,
                                   method=item_name, J=J, J_oracle=J_or, Imax=xs[:, 2].max(), Icum=xs[:, 2].sum(),
                                   ms=ms, kkt=kkt_residual(cs, p, x0) if noise_sd is None else np.nan))
    d = pd.DataFrame(lines)
    J0 = d[d.method == "No control"].set_index(["draw", "condition"]).J
    d["J_none"] = [J0[(t, c)] for t, c in zip(d.draw, d.condition)]
    return d


if __name__ == "__main__":
    countries = M.Countries()
    folds = ["Africa"] if QUICK else CFG["validation"]["regions"]
    tasks = [(fold, iso) for fold in folds for iso in countries.iso(regions=[fold])]
    if QUICK: tasks = tasks[:6]
    log_msg(f"evaluation: {len(tasks)} out-of-sample countries", LOG)
    pieces = []
    with Pool(min(14, os.cpu_count())) as pool:
        for k, d in enumerate(pool.imap_unordered(evaluate_country, tasks)):
            pieces.append(d)
            if k % 10 == 0: log_msg(f"  {k + 1}/{len(tasks)}", LOG)
    D = pd.concat(pieces, ignore_index=True)
    D["regret"] = D.J - D.J_oracle
    D["efficiency"] = 100 * (D.J_none - D.J) / (D.J_none - D.J_oracle)
    # efficiency is defined only when optimal control gains at least 1% of J0 (otherwise the denominator is ~0)
    D["relative_margin"] = (D.J_none - D.J_oracle) / D.J_none.abs()
    D.loc[D.relative_margin < 0.01, "efficiency"] = np.nan
    # the 3 seeds of the differentiable policy are pooled under "DL" (seed variability is kept separately)
    D["seed"] = D.method.str.extract(r"g(\d)$")[0]
    D["method"] = D.method.str.replace(r" g\d$", "", regex=True)
    D.to_csv(OUT / "episodes.csv", index=False)

    def synthesis(G):
        r = G.regret.values; q = np.quantile(r, 0.95); lo, hi = bootstrap_ic(r, EV["bootstrap"])
        e = G.efficiency.values; elo, ehi = bootstrap_ic(e, EV["bootstrap"])
        return pd.Series(dict(n=len(G), J=G.J.mean(), regret=r.mean(), regret_ci_low=lo, regret_ci_high=hi,
                              cvar95=r[r >= q].mean(), efficiency=np.nanmedian(e), efficiency_mean=np.nanmean(e), n_eff=int(np.isfinite(e).sum()),
                              eff_ci_low=elo, eff_ci_high=ehi, eff_p05=np.nanpercentile(e, 5),
                              Imax=G.Imax.mean(), Icum=G.Icum.mean(), kkt=G.kkt.median(), ms=G.ms.mean()))
    S = D.groupby(["condition", "method"]).apply(synthesis).reset_index()
    S.to_csv(OUT / "synthesis.csv", index=False)
    SR = D.groupby(["condition", "region", "method"]).apply(synthesis).reset_index()
    SR.to_csv(OUT / "synthesis_by_region.csv", index=False)
    lines = []
    for cond in ["exact", "noisy"]:
        lines.append(f"--- condition {cond}")
        for _, r in S[S.condition == cond].sort_values("regret").iterrows():
            lines.append(f"{r.method:20s} regret {r.regret:.4f} [{r.regret_ci_low:.4f}, {r.regret_ci_high:.4f}]  "
                          f"CVaR95 {r.cvar95:.4f}  median eff. {r.efficiency:.1f}%  KKT {r.kkt:.3g}  {r.ms:.3f} ms")
    summary("Step 4: naive out-of-sample evaluation", lines)
