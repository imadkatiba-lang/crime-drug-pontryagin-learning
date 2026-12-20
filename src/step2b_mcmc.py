"""Step 2b. Bayesian calibration (MCMC) of the crime-drug model for the twelve case-study countries.

Posterior log p(z | data) = -1/2 sum_k r_k(z)^2 with the same residuals as step 2 (log P(t), drug-use fraction,
four-year return to prison, a2 >= a1, S majority class, log-normal priors); step 2 gives its mode (MAP).
Sampler: adaptive Metropolis (Haario et al., 2001) with independent chains started from overdispersed points around
the MAP; proposal covariance and scale are adapted during burn-in only and then kept fixed (homogeneous chain).
The log-posterior is compiled with numba and checked against the Python implementation for every country.
Morocco: the likelihood also uses national series
  - four-year return-to-prison rate (DGAPR, 0.246, sd 0.03) instead of the global target (0.35 +/- 0.12);
  - drug-arrest counts (DGSN, 2022-2025): log A_t = log kappa + log sum_{months of t} beta*I + eps, eps ~ N(0, 0.10^2),
    with an unknown scale kappa (flat prior on log kappa), so that only the time profile of beta*I is constrained.
Diagnostics: split R-hat over the chains, ESS = N / tau (integrated autocorrelation time), 95% posterior predictive
coverage of log P(t), share of the multi-start ensemble inside the 95% posterior intervals.

Usage: python step2b_mcmc.py [--quick] [--countries MAR,FRA] [--steps N] [--burnin N] [--thin N] [--out DIR]
Countries whose R-hat exceeds 1.05 are re-run with longer chains, for example
  python step2b_mcmc.py --countries DEU,AUS --steps 30000000 --burnin 5000000 --thin 2500
and the results are merged into the existing CSV files.
"""
import os, sys, json, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
import emcee
from common import PROJECT, PANEL, RES, log_msg, summary
import step2_calibration as E2

QUICK = "--quick" in sys.argv
COUNTRIES = ["MAR", "FRA", "USA", "BRA", "ZAF", "IND", "JPN", "MEX", "TUN", "DEU", "AUS", "COL"]
CHAINS, N_STEPS_MC, BURNIN = (4, 200_000, 50_000) if QUICK else (8, 6_000_000, 1_000_000)   # per chain
def _arg(item_name, default_value):
    return sys.argv[sys.argv.index(item_name) + 1] if item_name in sys.argv else default_value
N_STEPS_MC = int(_arg("--steps", N_STEPS_MC)); BURNIN = int(_arg("--burnin", BURNIN))
ALL_COUNTRIES = list(COUNTRIES)
if "--countries" in sys.argv: COUNTRIES = _arg("--countries", "").split(",")
THIN = int(_arg("--thin", 50 if QUICK else 500))   # keep one iteration every THIN
OUT = RES / _arg("--out", "calibration_bayes"); OUT.mkdir(parents=True, exist_ok=True); LOG = OUT / "mcmc.log"
LABELS = E2.KEYS + ["I0", "SD0"]
REC_MAR, REC_MAR_SD = 0.246, 0.03                     # DGAPR (2023): 75.4% not returned to prison within 4 years
ARR = pd.read_csv(PROJECT / "data" / "raw" / "police_dgsn.csv").dropna(subset=["drug_arrests"])
SD_ARR = 0.10


def data_cfg(iso):
    pan = pd.read_csv(PANEL / "panel_country_year.csv")
    d = pan[pan.iso3 == iso].dropna(subset=["prison_rate"]).sort_values("year"); d = d[d.prison_rate > 0]
    pc = d.cannabis_prev.mean() if "cannabis_prev" in d else np.nan
    sd_c = float(np.clip(pc / 100, 0.005, 0.25)) if np.isfinite(pc) else E2.C["sd_target"]
    return d.year.values.astype(int), d.prison_rate.values * 1e-5, sd_c


def full_residuals(z, iso, n_years, obs, sd_c):
    """Residuals of step 2 (plus national series for Morocco). z = 11 log parameters (plus log kappa for Morocco)."""
    n = len(obs)
    r = E2.residuals(z[:11], n_years, obs, sd_c)
    if iso != "MAR":
        return r
    p, I0, SD0 = E2.unpack(z[:11])
    end = max(n_years[-1], int(ARR.year.max()))
    xs = E2.trajectory(p, I0, SD0, obs[0], 12 * (end - n_years[0]) + 12)
    rec = E2.recid4(p, xs[12 * (n_years[-1] - n_years[0])])
    r[n + 1] = (rec - REC_MAR) / REC_MAR_SD
    flows = []
    for a in ARR.year.values:
        k0 = 12 * (int(a) - n_years[0]); flows.append(np.sum(p[3] * xs[k0:k0 + 12, 2]))
    ra = (z[11] + np.log(flows) - np.log(ARR.drug_arrests.values)) / SD_ARR
    return np.r_[r, ra]


def log_post(z, iso, n_years, obs, sd_c):
    if np.any(z[:11] < -12) or np.any(z[:11] > np.log(0.95)):
        return -np.inf
    r = full_residuals(z, iso, n_years, obs, sd_c)
    v = -0.5 * float(r @ r)
    return v if np.isfinite(v) else -np.inf


# ---------- vectorised version over walkers (same residuals) ----------
def _traj_vec(p, I0, SD0, P0, n_months):
    """p (9, W), I0, SD0 (W,) -> xs (n_months+1, 5, W)."""
    W = p.shape[1]; R0 = np.full(W, 0.005); P0 = np.full(W, P0)
    x = np.array([1 - SD0 - I0 - P0 - R0, SD0, I0, P0, R0]); xs = np.empty((n_months + 1, 5, W)); xs[0] = x
    for k in range(n_months):
        x = np.maximum(E2.n_mc_steps(x, p), 1e-12); xs[k + 1] = x
    return xs


def _rec_vec(p, x):
    S, SD, I, P, R = x; a1, a2, th, b, g, l, d1, d2, rho = p; W = p.shape[1]; z = np.zeros(W); o = np.ones(W)
    M = np.array([[1 - a1 * I - th * SD, th * SD, a1 * I, z, z], [z, 1 - a2 * I, a2 * I, z, z],
                  [z, z, 1 - b - l, b, l], [z, z, z, o, z], [d1, d2, rho, z, 1 - d1 - d2 - rho]]).transpose(2, 0, 1)
    v = np.zeros((W, 5)); v[:, 4] = 1.0
    for _ in range(48): v = np.clip(np.einsum("wi,wij->wj", v, M), 0, 1)
    return v[:, 3]


def log_post_vec(Z, iso, n_years, obs, sd_c):
    """Z (W, nd) -> log p (W,). Equal to log_post evaluated walker by walker."""
    Z = np.atleast_2d(Z); W = Z.shape[0]; out = np.full(W, -np.inf)
    ok = ~(np.any(Z[:, :11] < -12, 1) | np.any(Z[:, :11] > np.log(0.95), 1))
    if not ok.any(): return out
    z = Z[ok]; e = np.exp(z[:, :11]).T; p, I0, SD0 = e[:9], e[9], e[10]; C = E2.C
    n = len(obs); end = max(n_years[-1], int(ARR.year.max())) if iso == "MAR" else n_years[-1]
    xs = _traj_vec(p, I0, SD0, obs[0], 12 * (end - n_years[0]) + (12 if iso == "MAR" else 0))
    xo = xs[:12 * (n_years[-1] - n_years[0]) + 1]
    r = [((np.log(xo[12 * (n_years - n_years[0]), 3]) - np.log(obs)[:, None]) / C["log_prison_sd"])]
    r.append(((xo[:, 1].mean(0) - sd_c) / C["sd_tolerance"])[None])
    rec = _rec_vec(p, xo[-1])
    r.append((((rec - REC_MAR) / REC_MAR_SD) if iso == "MAR" else ((rec - C["recid4_target"]) / C["recid4_tolerance"]))[None])
    r.append((10 * np.maximum(0.0, np.log(p[0] / p[1])))[None])
    r.append((10 * np.maximum(0.0, xo[:, 1:].sum(1).max(0) - 0.5))[None])
    r.append((z[:, :9].T - np.log(E2.PRIOR)[:, None]) / C["prior_log_sd"])
    if iso == "MAR":
        flows = np.array([np.sum(p[3] * xs[12 * (int(a) - n_years[0]):12 * (int(a) - n_years[0]) + 12, 2], 0) for a in ARR.year.values])
        r.append((z[:, 11][None] + np.log(flows) - np.log(ARR.drug_arrests.values)[:, None]) / SD_ARR)
    v = -0.5 * np.sum(np.concatenate(r, 0) ** 2, 0)
    out[ok] = np.where(np.isfinite(v), v, -np.inf)
    return out


# ---------- compiled kernel (numba): same residuals as full_residuals ----------
try:
    from numba import njit
except ImportError:                                    # without numba: fall back to the Python version
    njit = None


def _kernel(z, month_obs, log_obs, sd_c, n_months, n_final, prior_log, cst, mar, month_arr, log_arr):
    sig, sd_tol, rec_target, rec_tol, pr_sd, sd_arr = cst[0], cst[1], cst[2], cst[3], cst[4], cst[5]
    for j in range(11):
        if z[j] < -12.0 or z[j] > np.log(0.95):
            return -np.inf
    a1 = np.exp(z[0]); a2 = np.exp(z[1]); th = np.exp(z[2]); b = np.exp(z[3]); g = np.exp(z[4])
    l = np.exp(z[5]); d1 = np.exp(z[6]); d2 = np.exp(z[7]); rho = np.exp(z[8]); I0 = np.exp(z[9]); SD0 = np.exp(z[10])
    P0 = np.exp(log_obs[0]); R = 0.005
    S = 1 - SD0 - I0 - P0 - R; SD = SD0; I = I0; P = P0
    tot = 0.0; sum_sd = SD; max_non_s = SD + I + P + R; io = 0; ia = 0; flows = 0.0
    xS = S; xSD = SD; xI = I; xP = P; xR = R
    if month_obs[0] == 0:
        d = (np.log(P) - log_obs[0]) / sig; tot += d * d; io = 1
    for k in range(n_final):
        if mar and ia < month_arr.shape[0] and k >= month_arr[ia]:
            flows += b * I
        rel = d2 * R; rc = rho * R
        nS = S - a1 * S * I - th * S * SD + d1 * R
        nSD = SD - a2 * SD * I + th * S * SD + rel
        nI = I + a1 * S * I + a2 * SD * I - (l + b) * I + rc
        nP = P + b * I - g * P
        nR = R + g * P - d1 * R - rel + l * I - rc
        S = max(nS, 1e-12); SD = max(nSD, 1e-12); I = max(nI, 1e-12); P = max(nP, 1e-12); R = max(nR, 1e-12)
        if mar and ia < month_arr.shape[0] and k + 1 == month_arr[ia] + 12:
            d = (z[11] + np.log(flows) - log_arr[ia]) / sd_arr; tot += d * d; ia += 1; flows = 0.0
        if k + 1 <= n_months:
            sum_sd += SD; m = SD + I + P + R
            if m > max_non_s: max_non_s = m
            if io < month_obs.shape[0] and k + 1 == month_obs[io]:
                d = (np.log(P) - log_obs[io]) / sig; tot += d * d; io += 1
            if k + 1 == n_months:
                xS = S; xSD = SD; xI = I; xP = P; xR = R
    d = (sum_sd / (n_months + 1) - sd_c) / sd_tol; tot += d * d
    # four-year return to prison: individual chain starting from R, frozen at the final observed state
    v0 = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 1.0
    for _ in range(48):
        w0 = v0 * (1 - a1 * xI - th * xSD) + v4 * d1
        w1 = v0 * th * xSD + v1 * (1 - a2 * xI) + v4 * d2
        w2 = v0 * a1 * xI + v1 * a2 * xI + v2 * (1 - b - l) + v4 * rho
        w3 = v2 * b + v3
        w4 = v2 * l + v4 * (1 - d1 - d2 - rho)
        v0 = min(max(w0, 0.0), 1.0); v1 = min(max(w1, 0.0), 1.0); v2 = min(max(w2, 0.0), 1.0)
        v3 = min(max(w3, 0.0), 1.0); v4 = min(max(w4, 0.0), 1.0)
    d = (v3 - rec_target) / rec_tol; tot += d * d
    d = 10 * max(0.0, np.log(a1 / a2)); tot += d * d
    d = 10 * max(0.0, max_non_s - 0.5); tot += d * d
    for j in range(9):
        d = (z[j] - prior_log[j]) / pr_sd; tot += d * d
    v = -0.5 * tot
    return v if np.isfinite(v) else -np.inf


if njit is not None:
    _kernel = njit(cache=True)(_kernel)


def prepare(iso, n_years, obs, sd_c):
    """Fixed kernel arguments for one country."""
    C = E2.C; mar = iso == "MAR"
    n_months = 12 * (int(n_years[-1]) - int(n_years[0])); n_final = (12 * (max(int(n_years[-1]), int(ARR.year.max())) - int(n_years[0])) + 12) if mar else n_months
    cst = np.array([C["log_prison_sd"], C["sd_tolerance"], REC_MAR if mar else C["recid4_target"],
                    REC_MAR_SD if mar else C["recid4_tolerance"], C["prior_log_sd"], SD_ARR], float)
    month_arr = (12 * (ARR.year.values.astype(int) - int(n_years[0]))).astype(np.int64) if mar else np.zeros(0, np.int64)
    log_arr = np.log(ARR.drug_arrests.values.astype(float)) if mar else np.zeros(0)
    return ((12 * (n_years - n_years[0])).astype(np.int64), np.log(obs).astype(float), float(sd_c), n_months, n_final,
            np.log(E2.PRIOR).astype(float), cst, mar, month_arr, log_arr)


def log_post_fast(z, args):
    return _kernel(np.asarray(z, float), *args)


# ---------- adaptive Metropolis (Haario et al., 2001) with independent chains, compiled ----------
def _am_chain(z0, n_burnin, n_keep, thin, seed_id, month_obs, log_obs, sd_c, n_months, n_final, prior_log, cst, mar, month_arr, log_arr):
    """Burn-in: empirical covariance and scale are adapted (target acceptance 0.234); the proposal is then fixed
    (homogeneous Markov chain). Returns the thinned sample, log p and the acceptance rate."""
    np.random.seed(seed_id)
    d = z0.shape[0]; z = z0.copy(); lp = _kernel(z, month_obs, log_obs, sd_c, n_months, n_final, prior_log, cst, mar, month_arr, log_arr)
    L = np.eye(d) * 0.05; log_scale = np.log(2.38 / np.sqrt(d))
    avg = z.copy(); cov = np.eye(d) * 0.0025; n_cov = 1.0
    out_path = np.empty((n_keep // thin, d)); lps = np.empty(n_keep // thin); acc = 0
    for t in range(n_burnin + n_keep):
        prop = z + np.exp(log_scale) * (L @ np.random.standard_normal(d))
        lq = _kernel(prop, month_obs, log_obs, sd_c, n_months, n_final, prior_log, cst, mar, month_arr, log_arr)
        a = 1.0 if lq >= lp else np.exp(lq - lp)
        if np.random.random() < a:
            z = prop; lp = lq
            if t >= n_burnin: acc += 1
        if t < n_burnin:
            n_cov += 1.0; dz = z - avg; avg += dz / n_cov; cov += (np.outer(dz, z - avg) - cov) / n_cov
            log_scale += (a - 0.234) / (1.0 + t) ** 0.6
            if t % 500 == 499 and t > 2000:
                L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))
        else:
            k = t - n_burnin
            if k % thin == 0 and k // thin < out_path.shape[0]:
                out_path[k // thin] = z; lps[k // thin] = lp
    return out_path, lps, acc / n_keep


if njit is not None:
    _am_chain = njit(cache=True)(_am_chain)


def rhat(ch):
    """Split R-hat: ch has shape (steps, chains); each chain is split into two halves."""
    n = ch.shape[0] // 2; c = np.concatenate([ch[:n], ch[n:2 * n]], 1)
    W = c.var(0, ddof=1).mean(); B = n * c.mean(0).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def mcmc_countries(iso):
    n_years, obs, sd_c = data_cfg(iso)
    T = pd.read_csv(RES / "calibration" / "country_parameters.csv", index_col=0)
    z_map = np.log(np.r_[[T.loc[iso, k] for k in E2.KEYS], T.loc[iso, "I0"], T.loc[iso, "SD0"]])
    z_map = np.minimum(z_map, np.log(0.95) - 1e-6)
    if iso == "MAR":
        p, I0, SD0 = E2.unpack(z_map)
        xs = E2.trajectory(p, I0, SD0, obs[0], 12 * (int(ARR.year.max()) - n_years[0]) + 12)
        fl = [np.sum(p[3] * xs[12 * (int(a) - n_years[0]):12 * (int(a) - n_years[0]) + 12, 2]) for a in ARR.year.values]
        z_map = np.r_[z_map, np.mean(np.log(ARR.drug_arrests.values) - np.log(fl))]
    nd = len(z_map); rng = np.random.default_rng(zlib.crc32(iso.encode()))
    A = prepare(iso, n_years, obs, sd_c)
    assert abs(log_post_fast(z_map, A) - log_post(z_map, iso, n_years, obs, sd_c)) < 1e-8 * max(1, abs(log_post(z_map, iso, n_years, obs, sd_c)))
    t0 = time.time(); chains, lps, accs = [], [], []
    for c in range(CHAINS):                              # overdispersed starts around the MAP (sd 0.3 on the log scale)
        while True:
            z0 = z_map + 0.3 * rng.standard_normal(nd)
            if np.isfinite(log_post_fast(z0, A)): break
        out, lp, acc = _am_chain(z0, BURNIN, N_STEPS_MC - BURNIN, THIN, zlib.crc32(f"{iso}{c}".encode()) % 2**31, *A)
        chains.append(out); lps.append(lp); accs.append(acc)
    ch = np.array(chains).transpose(1, 0, 2)              # (thinned draws, chains, nd)
    tau = np.array([emcee.autocorr.integrated_time(ch[:, :, j][:, :, None], quiet=True)[0] for j in range(nd)]) * THIN  # in steps
    flat = ch.reshape(-1, nd)
    ess = ch.shape[0] * ch.shape[1] * THIN / tau
    rh = np.array([rhat(ch[:, :, j]) for j in range(nd)])
    # posterior predictive of log P(t) at the observed years (observation noise 0.08 included)
    drw = flat[rng.integers(len(flat), size=400)]; preds = []
    for z in drw:
        p, I0, SD0 = E2.unpack(z[:11]); xs = E2.trajectory(p, I0, SD0, obs[0], 12 * (n_years[-1] - n_years[0]))
        preds.append(np.log(xs[12 * (n_years - n_years[0]), 3]) + E2.C["log_prison_sd"] * rng.standard_normal(len(n_years)))
    lo, hi = np.percentile(preds, [2.5, 97.5], 0); cover = float(np.mean((np.log(obs) >= lo) & (np.log(obs) <= hi)))
    rec = np.array([E2.recid4(E2.unpack(z[:11])[0], E2.trajectory(*E2.unpack(z[:11]), obs[0], 12 * (n_years[-1] - n_years[0]))[-1]) for z in drw[:200]])
    ens = json.loads((RES / "calibration" / "country_ensembles.json").read_text())[iso]
    ql, qh = np.percentile(np.exp(flat[:, :9]), [2.5, 97.5], 0)
    inside = float(np.mean([[ql[j] <= e[k] <= qh[j] for j, k in enumerate(E2.KEYS)] for e in ens]))
    np.savez_compressed(OUT / f"posterior_{iso}.npz", chain=ch[::5].astype(np.float32), labels=np.array(LABELS + (["log_kappa"] if nd == 12 else [])),
                        lnp=np.array(lps).T[::5])   # file: one draw kept out of 5 (2,000 per chain)
    lines = []
    for j, item_name in enumerate(LABELS):
        v = np.exp(flat[:, j]); q = np.percentile(v, [2.5, 50, 97.5])
        lines.append(dict(iso3=iso, parameter=item_name, map=float(np.exp(z_map[j])), med_value=q[1], ci_low=q[0], ci_high=q[2],
                           rhat=rh[j], ess=float(ess[j]), tau=float(tau[j])))
    diag = dict(iso3=iso, chains=CHAINS, n_mc_steps=N_STEPS_MC, burnin=BURNIN, thinning=THIN, acceptance=float(np.mean(accs)),
                rhat_max=float(np.nanmax(rh)), ess_min=float(np.nanmin(ess)), tau_max=float(np.nanmax(tau)), steps_over_tau=float((N_STEPS_MC - BURNIN) / np.nanmax(tau)), coverage_95=cover, n_obs=len(n_years),
                recid4_med=float(np.median(rec)), recid4_low=float(np.percentile(rec, 2.5)), recid4_high=float(np.percentile(rec, 97.5)),
                share_ensemble_in_ci=inside, seconds=time.time() - t0)
    return iso, lines, diag


if __name__ == "__main__":
    import torch  # noqa: F401
    countries = COUNTRIES[:3] if QUICK else COUNTRIES
    log_msg(f"MCMC: {len(countries)} countries, {CHAINS} chains x {N_STEPS_MC} steps (burn-in {BURNIN}, 1 in {THIN} kept)", LOG)
    L, D = [], []
    with Pool(min(len(countries), os.cpu_count())) as pool:
        for iso, lines, diag in pool.imap_unordered(mcmc_countries, countries):
            L += lines; D.append(diag)
            log_msg(f"  {iso}: R̂max {diag['rhat_max']:.3f}  ESSmin {diag['ess_min']:.0f}  coverage {diag['coverage_95']:.2f}  "
                    f"acceptance {diag['acceptance']:.2f}  {diag['seconds']:.0f} s", LOG)
    S = pd.DataFrame(L); Dg = pd.DataFrame(D).set_index("iso3").loc[countries]
    if "--countries" in sys.argv and (OUT / "mcmc_summary.csv").exists():   # targeted re-run: replace these countries only
        S0 = pd.read_csv(OUT / "mcmc_summary.csv"); D0 = pd.read_csv(OUT / "diagnostics_mcmc.csv", index_col=0)
        S = pd.concat([S0[~S0.iso3.isin(countries)], S]); Dg = pd.concat([D0.drop(index=[p for p in countries if p in D0.index]), Dg])
        Dg = Dg.loc[[p for p in ALL_COUNTRIES if p in Dg.index]]; log_msg(f"  targeted re-run merged: {', '.join(countries)}", LOG)
    S.to_csv(OUT / "mcmc_summary.csv", index=False); Dg.to_csv(OUT / "diagnostics_mcmc.csv")
    m = Dg.loc["MAR"] if "MAR" in Dg.index else Dg.iloc[0]
    summary("Step 2b: Bayesian calibration (MCMC)", [
        f"{len(Dg)} countries; max R-hat over all parameters: {Dg.rhat_max.max():.3f}; ESS min: {Dg.ess_min.min():.0f}",
        f"median 95% predictive coverage of log P: {Dg.coverage_95.median():.2f}",
        f"share of the multi-start ensemble inside the 95% posterior interval: {Dg.share_ensemble_in_ci.median():.2f}",
        f"Morocco: posterior four-year return to prison {m.recid4_med:.3f} [{m.recid4_low:.3f}, {m.recid4_high:.3f}] (DGAPR 0.246)"])
