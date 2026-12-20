"""Step 2. Country-by-country calibration of the crime-drug model (monthly step, as in the control problem).

For every retained country: least squares on log P(t) (prison rate), soft constraints on the mean drug-use fraction
and on the four-year return-to-prison probability, weak prior around nominal values and constraint a2 >= a1.
The objective is a negative log-posterior, so its minimiser is the MAP estimate. Multiple starts; all solutions
within 10% of the best cost form the country's multi-start ensemble, used for training and evaluation.

Usage: python step2_calibration.py [--quick]   (--quick: 12 countries, for testing)
"""
import json, sys, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from common import CFG, PANEL, RES, log_msg, summary
from model import NOMINAL

C = CFG["calibration"]
KEYS = ["a1", "a2", "th", "beta", "gam", "lam", "d1", "d2", "rho"]
PRIOR = np.array([NOMINAL[k] for k in KEYS[:8]] + [0.01])
OUT = RES / "calibration"


def n_mc_steps(x, p):
    """One uncontrolled monthly step (same dynamics as model.py, with reoffending rho)."""
    S, SD, I, P, R = x
    a1, a2, th, b, g, l, d1, d2, rho = p
    rel = d2 * R; rc = rho * R
    return np.array([S - a1 * S * I - th * S * SD + d1 * R,
                     SD - a2 * SD * I + th * S * SD + rel,
                     I + a1 * S * I + a2 * SD * I - (l + b) * I + rc,
                     P + b * I - g * P,
                     R + g * P - d1 * R - rel + l * I - rc])


def unpack(z):
    e = np.exp(z); return e[:9], e[9], e[10]


def trajectory(p, I0, SD0, P0, n_months):
    R0 = 0.005
    x = np.array([1 - SD0 - I0 - P0 - R0, SD0, I0, P0, R0]); xs = np.empty((n_months + 1, 5)); xs[0] = x
    for k in range(n_months):
        x = np.maximum(n_mc_steps(x, p), 1e-12); xs[k + 1] = x
    return xs


def recid4(p, x):
    S, SD, I, P, R = x; a1, a2, th, b, g, l, d1, d2, rho = p
    M = np.array([[1 - a1 * I - th * SD, th * SD, a1 * I, 0, 0], [0, 1 - a2 * I, a2 * I, 0, 0],
                  [0, 0, 1 - b - l, b, l], [0, 0, 0, 1, 0], [d1, d2, rho, 0, 1 - d1 - d2 - rho]])
    v = np.array([0, 0, 0, 0, 1.0])
    for _ in range(48): v = np.clip(v @ M, 0, 1)
    return v[3]


def residuals(z, n_years, obs, sd_c):
    p, I0, SD0 = unpack(z)
    xs = trajectory(p, I0, SD0, obs[0], 12 * (n_years[-1] - n_years[0]))
    Pm = xs[12 * (n_years - n_years[0]), 3]
    r = list((np.log(Pm) - np.log(obs)) / C["log_prison_sd"])
    r.append((xs[:, 1].mean() - sd_c) / C["sd_tolerance"])
    r.append((recid4(p, xs[-1]) - C["recid4_target"]) / C["recid4_tolerance"])
    r.append(10 * max(0.0, np.log(p[0] / p[1])))
    r.append(10 * max(0.0, xs[:, 1:].sum(1).max() - 0.5))          # S must remain the largest compartment
    r += list((z[:9] - np.log(PRIOR)) / C["prior_log_sd"])
    return np.array(r)


def calibrate(args):
    iso, n_years, obs, sd_c = args
    rng = np.random.default_rng(zlib.crc32(iso.encode()))     # reproducible seed per country
    sols = []
    for k in range(C["n_starts"]):
        z0 = np.r_[np.log(PRIOR) + rng.normal(0, 0.5, 9), np.log([0.01, sd_c]) + rng.normal(0, 0.4, 2)]
        z0 = np.clip(z0, -11.5, np.log(0.9))
        try:
            s = least_squares(residuals, z0, args=(n_years, obs, sd_c), bounds=(np.full(11, -12), np.full(11, np.log(0.95))),
                              max_nfev=400)
            sols.append((s.cost, s.x))
        except Exception:
            continue
    if not sols:
        return iso, None
    sols.sort(key=lambda t: t[0]); best_c, best_z = sols[0]
    ens = [z for c, z in sols if c <= 1.10 * best_c + 1e-9]
    p, I0, SD0 = unpack(best_z)
    xs = trajectory(p, I0, SD0, obs[0], 12 * (n_years[-1] - n_years[0]))
    Pm = xs[12 * (n_years - n_years[0]), 3]
    out = dict(iso3=iso, **dict(zip(KEYS, p)), I0=I0, SD0=SD0, cost_value=best_c, n_points=len(n_years),
               rmse_log_prison=float(np.sqrt(np.mean((np.log(Pm) - np.log(obs)) ** 2))),
               r2_log=float(1 - np.sum((np.log(Pm) - np.log(obs)) ** 2) / max(np.sum((np.log(obs) - np.log(obs).mean()) ** 2), 1e-12)),
               sd_mean=float(xs[:, 1].mean()), sd_target=sd_c, recid4=float(recid4(p, xs[-1])), I_mean=float(xs[:, 2].mean()),
               end_year=int(n_years[-1]), ensemble_size=len(ens),
               **{f"x_final_{n}": float(v) for n, v in zip(["S", "SD", "I", "P", "R"], xs[-1] / xs[-1].sum())})
    ensemble = [dict(zip(KEYS, np.exp(z[:9]).tolist())) for z in ens]
    return iso, (out, ensemble)


if __name__ == "__main__":
    pan = pd.read_csv(PANEL / "panel_country_year.csv"); ret = pd.read_csv(PANEL / "retained_countries.csv", index_col=0)
    if "--quick" in sys.argv:
        ret = ret.loc[[c for c in ["MAR", "FRA", "USA", "BRA", "ZAF", "IND", "JPN", "MEX", "EGY", "DEU", "AUS", "COL"] if c in ret.index]]
    tasks = []
    for iso in ret.index:
        d = pan[pan.iso3 == iso].dropna(subset=["prison_rate"]).sort_values("year")
        d = d[d.prison_rate > 0]
        # S^D target: national annual cannabis prevalence (WDR 2026) when available, otherwise the UNODC global mean
        pc = d.cannabis_prev.mean() if 'cannabis_prev' in d else np.nan
        sd_c = float(np.clip(pc / 100, 0.005, 0.25)) if np.isfinite(pc) else C['sd_target']
        tasks.append((iso, d.year.values.astype(int), d.prison_rate.values * 1e-5, sd_c))
    log_msg(f"calibrating {len(tasks)} countries, {C['n_starts']} starts each, {C['n_processes']} processes",
            OUT / "calibration.log")
    lines, ensembles = [], {}
    with Pool(C["n_processes"]) as pool:
        for k, (iso, r) in enumerate(pool.imap_unordered(calibrate, tasks)):
            if r is None:
                log_msg(f"  {iso}: failed", OUT / "calibration.log"); continue
            out, ens = r; out.update(country=ret.loc[iso, "country"], region=ret.loc[iso, "region"])
            lines.append(out); ensembles[iso] = ens
            if k % 10 == 0:
                log_msg(f"  {k + 1}/{len(tasks)} {iso} rmse_log={out['rmse_log_prison']:.3f}", OUT / "calibration.log")
    T = pd.DataFrame(lines).set_index("iso3").sort_index(); T.to_csv(OUT / "country_parameters.csv")
    (OUT / "country_ensembles.json").write_text(json.dumps(ensembles), encoding="utf-8")
    hom = pan.groupby("iso3").homicide_rate.mean()
    from scipy.stats import spearmanr
    v = T.join(hom).dropna(subset=["homicide_rate"])
    rho_s, p_s = spearmanr(v.I_mean, v.homicide_rate) if len(v) > 5 else (np.nan, np.nan)
    overview = dict(country=len(T), rmse_log_median=float(T.rmse_log_prison.median()),
                 r2_log_median=float(T.r2_log.median()), share_r2_above_05=float((T.r2_log > 0.5).mean()),
                 spearman_I_homicide=float(rho_s), p_value=float(p_s),
                 parameters_median={k: float(T[k].median()) for k in KEYS},
                 parameters_iqr={k: [float(T[k].quantile(.25)), float(T[k].quantile(.75))] for k in KEYS})
    (RES / "step2_summary.json").write_text(json.dumps(overview, indent=1, ensure_ascii=False), encoding="utf-8")
    summary("Step 2: country calibration", [f"{len(T)} countries calibrated",
           f"median RMSE log(prison): {overview['rmse_log_median']:.3f}  ;  median R2: {overview['r2_log_median']:.2f}",
           f"share of countries with R2 > 0.5: {100 * overview['share_r2_above_05']:.0f}%",
           f"external check: Spearman(model I, UNODC homicide) = {rho_s:.2f} (p = {p_s:.3g})",
           "Morocco: " + (str(T.loc['MAR', ['rmse_log_prison', 'sd_mean', 'recid4']].round(3).to_dict()) if 'MAR' in T.index else "absent")])
