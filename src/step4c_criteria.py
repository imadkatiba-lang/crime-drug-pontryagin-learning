"""Step 4c. Additional criterion measurements (no retraining).

  (a) Generalisation: policies of the "all" fold (country seen in training) against leave-one-region-out policies
      (country never seen), on the same posterior scenarios.
  (b) Country-specific offline cost: time of one PMP solve and of the robust open loop (32 posterior draws).
  (c) Data efficiency: share of the final improvement of the differentiable policy reached after 50 epochs.
"""
import os
import time
import zlib
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from common import CFG, RES, log_msg, summary
from model import simulate, pmp_solve
import core as M
import step4b_evaluation as E4

OUT = RES / "evaluation_realistic"; OUT_SUBDIR = RES / "training"; LOG = OUT / "criteria.log"


def evaluate(sc):
    torch.set_num_threads(1)
    countries = M.Countries(); iso = sc["iso3"]
    p = {k: sc[k] for k in M.KEYS9}; x0 = np.array([sc[f"x0_{e}"] for e in M.STATES])
    z = np.load(RES / "calibration_bayes" / f"posterior_{iso}.npz")
    flat = np.exp(z["chain"].reshape(-1, z["chain"].shape[-1]).astype(float))
    rng = np.random.default_rng(zlib.crc32(iso.encode()) + 99)
    post = [dict(zip(M.KEYS9, v[:9].tolist())) for v in flat[rng.choice(len(flat), 32, replace=False)]]
    t0 = time.perf_counter(); pmp_solve(countries.p_best(iso), x0); t_pmp = time.perf_counter() - t0
    t0 = time.perf_counter(); E4.robust_open_loop(post, x0); t_rob = time.perf_counter() - t0
    _, _, J_or, *_ = pmp_solve(p, x0)
    _, _, J0 = simulate(lambda i, x: np.zeros(3), p, x0)
    out = []
    from stable_baselines3 import PPO
    for fold, item_name in [("all", "seen"), (sc["region"], "unseen")]:
        fns = {}
        for g in CFG["training"]["seeds"]:
            pol = M.Policy(); pol.load_state_dict(torch.load(OUT_SUBDIR / fold / f"dl_g{g}.pt")); fns[f"DL g{g}"] = M.as_fn(pol)
        fns["PPO"] = M.ppo_fn(PPO.load(OUT_SUBDIR / fold / "ppo_g0.zip", device="cpu"))
        fns["Explicit law"] = M.law_fn(np.load(OUT_SUBDIR / fold / "law_thr0.3.npy"))
        for m, fn in fns.items():
            _, _, J = simulate(fn, p, x0)
            out.append(dict(iso3=iso, draw=sc["draw"], seen_country=item_name, method=m.split(" g")[0], J=J, J_ref=J_or,
                            J_none=J0, t_pmp_s=t_pmp, t_robust_s=t_rob))
    return pd.DataFrame(out)


if __name__ == "__main__":
    T = pd.read_csv(OUT / "scenarios.csv")
    S = T[(T.set == "mcmc") & T.plausible].to_dict("records")
    log_msg(f"criteria: {len(S)} posterior scenarios", LOG)
    with Pool(min(os.cpu_count(), 14)) as pool:
        D = pd.concat(pool.map(evaluate, S), ignore_index=True)
    D["regret"] = D.J - D.J_ref
    D.to_csv(OUT / "criteria_generalisation.csv", index=False)
    # data efficiency: learning curves of the differentiable policy
    L = []
    for fold in sorted(os.listdir(OUT_SUBDIR)):
        for g in CFG["training"]["seeds"]:
            f = OUT_SUBDIR / fold / f"curve_dl_g{g}.csv"
            if f.exists():
                c = pd.read_csv(f); j0, jf = c.J_validation.iloc[0], c.J_validation.min()
                j50 = c.loc[c.epoch == 50, "J_validation"].iloc[0]
                L.append(dict(fold=fold, seed=g, frac50=(j0 - j50) / (j0 - jf)))
    pd.DataFrame(L).to_csv(OUT / "criteria_data.csv", index=False)
    lines = [f"{m:14s} {v:8s} regret {g.regret.mean():.4f}" for (m, v), g in D.groupby(["method", "seen_country"])]
    lines += [f"PMP country: {D.t_pmp_s.mean():.2f} s; robust: {D.t_robust_s.mean():.2f} s",
               f"DL: {100 * pd.DataFrame(L).frac50.mean():.1f}% of the improvement after 50 epochs"]
    summary("Step 4c: criterion measurements", lines)
    with open(LOG, "a", encoding="utf-8") as f: f.write("\n".join(lines) + "\n")
