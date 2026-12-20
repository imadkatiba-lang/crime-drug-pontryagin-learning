"""Step 6. LaTeX tables of the article, generated from the results (no number is typed by hand).

Outputs in results/tables/: tab00 (sources), tab01 (calibration quality), tab02 (parameters), tab05 (explicit laws),
tab06 (MCMC), tab07 (identifiability), tab08 (sensitivity to a_I), eq_final_law.tex, numbers.tex (one \newcommand
per number quoted in the text) and table_numbers.csv (every printed number).
"""
import json
import numpy as np, pandas as pd
from common import CFG, RES, PROJECT, summary, bootstrap_ic
import core as M

OUT = PROJECT / "results" / "tables"; OUT.mkdir(parents=True, exist_ok=True)
EN = {"PMP calibrated (OL)": "PMP, country fit (open loop)$^\\dagger$", "PMP median (OL)": "PMP, median model (open loop)",
      "PMP-MPC median": "PMP-MPC, median model", "DL": "Differentiable policy (ours)",
      "Explicit law": "Explicit law (ours)", "PPO": "PPO (model-free RL)", "No control": "No control"}
ORDER = ["DL", "Explicit law", "PMP-MPC median", "PMP median (OL)", "PMP calibrated (OL)", "PPO", "No control"]
REG_EN = {"Africa": "Africa", "Asia": "Asia", "Europe": "Europe", "North America": "North America",
          "South America": "South America", "Oceania": "Oceania"}
STATS = []


def stat(tab, key, val): STATS.append(dict(table=tab, key=key, value=val))


def write_out(item_name, body):
    body = body.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}")
    body = body.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    (OUT / f"{item_name}.tex").write_text(body, encoding="utf-8"); print("  ", item_name)


# ---------------- Table 1: calibration quality by region ----------------
T = pd.read_csv(RES / "calibration" / "country_parameters.csv", index_col=0)
B = json.loads((RES / "step2_summary.json").read_text(encoding="utf-8"))
L = []
for r, G in T.groupby("region"):
    L.append(f"{REG_EN.get(r, r)} & {len(G)} & {G.rmse_log_prison.median():.3f} & {G.r2_log.median():.2f} & "
             f"{100 * (G.r2_log > 0.5).mean():.0f} & {100 * G.sd_mean.median():.1f} & {100 * G.recid4.median():.1f} \\\\")
    stat("tab01", f"rmse_{r}", G.rmse_log_prison.median())
L.append("\\midrule")
L.append(f"All & {len(T)} & {T.rmse_log_prison.median():.3f} & {T.r2_log.median():.2f} & {100 * (T.r2_log > 0.5).mean():.0f} & "
         f"{100 * T.sd_mean.median():.1f} & {100 * T.recid4.median():.1f} \\\\")
m = T.loc["MAR"]
for k, v in [("country", len(T)), ("rmse_median", T.rmse_log_prison.median()), ("r2_median", T.r2_log.median()),
             ("recid4_median", T.recid4.median()), ("MAR_rmse", m.rmse_log_prison), ("MAR_recid4", m.recid4)]:
    stat("tab01", k, v)
write_out("tab01_calibration", r"""\begin{table}[t]
\centering
\caption{Country-by-country calibration of the crime-drug model on prison-population series (2000-2024).
RMSE and $R^2$ are computed on $\log P(t)$; $\bar S^D$ is the mean modelled share of problem drug users and
$r_4$ the modelled four-year return-to-prison probability (medians over countries).}
\label{tab:calibration}
\begin{tabular}{lrrrrrr}
\toprule
Region & Countries & RMSE$_{\log P}$ & $R^2_{\log P}$ & $R^2>0.5$ (\%) & $\bar S^D$ (\%) & $r_4$ (\%) \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------- Table 2: calibrated parameters (median and IQR) ----------------
SYM = {"a1": r"$\alpha_1$", "a2": r"$\alpha_2$", "th": r"$\theta$", "beta": r"$\beta$", "gam": r"$\gamma$",
       "lam": r"$\lambda$", "d1": r"$\delta_1$", "d2": r"$\delta_2$", "rho": r"$\rho$"}
DESC = {"a1": "recruitment of susceptibles into crime", "a2": "recruitment of drug users into crime",
        "th": "initiation into problem drug use", "beta": "incarceration rate", "gam": "release rate",
        "lam": "spontaneous desistance", "d1": "return of rehabilitated to $S$", "d2": "relapse into drug use",
        "rho": "direct reoffending $R\\to I$ (added)"}
L = []
for k in M.KEYS9:
    q1, q2, q3 = T[k].quantile([.25, .5, .75])
    L.append(f"{SYM[k]} & {DESC[k]} & {q2:.4f} & [{q1:.4f}, {q3:.4f}] \\\\"); stat("tab02", f"{k}_median", q2)
write_out("tab02_parameters", r"""\begin{table}[t]
\centering
\caption{Calibrated monthly rates across the """ + str(len(T)) + r""" countries (median and inter-quartile range).}
\label{tab:parameters}
\begin{tabular}{llrr}
\toprule
Symbol & Meaning & Median & IQR \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------- Table 3 (naive evaluation) ----------------
S = pd.read_csv(RES / "evaluation" / "synthesis.csv")
EP = pd.read_csv(RES / "evaluation" / "episodes.csv")
WORSE = (EP.assign(worse=EP.J > EP.J_none + 1e-12).groupby(["condition", "method"]).worse.mean() * 100)
S["worse"] = [WORSE[(c, m)] for c, m in zip(S.condition, S.method)]
L = []
for cond, title in [("exact", "Exact dynamics"), ("noisy", "3\\,\\% multiplicative state noise")]:
    L.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for meth in ORDER:
        r = S[(S.condition == cond) & (S.method == meth)]
        if r.empty: continue
        r = r.iloc[0]
        kkt = "n/a" if not np.isfinite(r.kkt) else f"{r.kkt:.2g}"
        L.append(f"{EN[meth]} & {r.regret:.3f} & [{r.regret_ci_low:.3f}, {r.regret_ci_high:.3f}] & {r.cvar95:.2f} & "
                 f"{r.efficiency:.1f} & {r.worse:.1f} & {kkt} & {r.ms:.3f} \\\\")
        for c in ["regret", "regret_ci_low", "regret_ci_high", "cvar95", "efficiency", "worse", "kkt", "ms"]:
            stat("tab03", f"{cond}_{meth}_{c}", r[c])
    L.append("\\midrule")
L = L[:-1]
n_ep = int(S[(S.condition == "exact") & (S.method == "No control")].n.iloc[0])
write_out("tab03_naive_synthesis", r"""\begin{table*}[t]
\centering
\caption{Out-of-sample evaluation (leave-one-region-out; """ + str(n_ep) + r""" country scenarios per method and
condition, 3 seeds $\times$ """ + str(n_ep) + r""" for the differentiable policy). Regret $J-J^\ast$ with 95\,\% bootstrap confidence interval over scenarios (2\,000 resamples),
CVaR$_{95}$ of the regret, median efficiency $100\,(J_0-J)/(J_0-J^\ast)$ (scenarios where $J_0-J^\ast\geq0.01\,J_0$),
share of scenarios worse than no control ($J>J_0$), median KKT residual of
Pontryagin's conditions and computing time per decision. $^\dagger$Knows the calibrated parameters of the evaluated
country (informed reference, not available to the learned policies).}
\label{tab:synthesis}
\small
\begin{tabular}{lrcrrrrr}
\toprule
Method & Regret & 95\,\% CI & CVaR$_{95}$ & Eff. med. (\%) & $J>J_0$ (\%) & KKT & ms/decision \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------- Table 4 (naive evaluation) ----------------
E = pd.read_csv(RES / "evaluation" / "episodes.csv")
key = ["fold", "iso3", "draw", "condition"]
ref = E[E.method == "DL"].groupby(key).regret.mean()
L = []
for cond, title in [("exact", "Exact"), ("noisy", "Noisy")]:
    for meth in ORDER[1:-1]:
        x = E[(E.method == meth) & (E.condition == cond)].groupby(key).regret.mean()
        d = (x - ref.reindex(x.index)).dropna().values
        lo, hi = bootstrap_ic(d, CFG["evaluation"]["bootstrap"])
        wins = 100 * (d > 0).mean()
        L.append(f"{title} & {EN[meth]} & {d.mean():+.3f} & [{lo:+.3f}, {hi:+.3f}] & {wins:.0f} \\\\")
        stat("tab04", f"{cond}_{meth}_diff", d.mean()); stat("tab04", f"{cond}_{meth}_share_DL_best", wins)
    L.append("\\midrule")
L = L[:-1]
write_out("tab04_naive_paired", r"""\begin{table}[t]
\centering
\caption{Paired regret differences, method minus differentiable policy (same country, draw and noise seed).
Positive values favour the differentiable policy; last column: share of scenarios it wins.}
\label{tab:paired}
\small
\begin{tabular}{llrcr}
\toprule
Condition & Method & $\Delta$ regret & 95\,\% CI & Policy wins (\%) \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------- Table 5: extracted explicit laws ----------------
L = []
for fold in CFG["validation"]["regions"] + ["all"]:
    f = RES / "training" / fold / "law_summary.json"
    if not f.exists(): continue
    d = json.loads(f.read_text(encoding="utf-8"))
    a, b = d["0.3"], d["0.1"]
    item_name = "All countries (final law)" if fold == "all" else f"{fold} held out"
    L.append(f"{item_name} & {a['terms']} & {a['J_validation']:.3f} & {b['terms']} & {b['J_validation']:.3f} \\\\")
    stat("tab05", f"{fold}_terms_0.3", a["terms"]); stat("tab05", f"{fold}_J_0.3", a["J_validation"])
dl = {}
for fold in CFG["validation"]["regions"] + ["all"]:
    f = RES / "training" / fold / "curve_dl_g0.csv"
    if f.exists(): dl[fold] = pd.read_csv(f).J_validation.iloc[-1]
end = json.loads((RES / "training" / "all" / "law_summary.json").read_text(encoding="utf-8"))["0.3"]["formula"]


def tex_formula(s):
    s = s.replace("·σ(", r"\,\sigma\big(").replace(" )", r"\big)").replace("·", r"\,").replace("*", r"\,")
    for a, b in [("lnSD", r"\ln S^D"), ("lnS", r"\ln S"), ("lnI", r"\ln I"), ("lnP", r"\ln P"), ("lnR", r"\ln R")]:
        s = s.replace(a, b)
    return s.replace("u(x,t) =", "u =").replace("v(x,t) =", "v =").replace("w(x,t) =", "w =")


eqs = " \\\\\n".join(tex_formula(s) for s in end)
write_out("tab05_laws", r"""\begin{table}[t]
\centering
\caption{Explicit feedback laws extracted from the differentiable policy (sequential thresholded least squares on a
quadratic library in $(\ln S,\ln S^D,\ln I,\ln P,\ln R,t)$, then gradient refinement). $J_{\mathrm{val}}$: mean cost on
the held-out region (lower is better).}
\label{tab:laws}
\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{Threshold 0.3} & \multicolumn{2}{c}{Threshold 0.1} \\
Fold & Terms & $J_{\mathrm{val}}$ & Terms & $J_{\mathrm{val}}$ \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
(OUT / "eq_final_law.tex").write_text("\\begin{align}\n" + eqs.replace("=", "&=", 3) + "\n\\end{align}\n", encoding="utf-8")

# ---------------- Table 0: data sources ----------------
QC = json.loads((RES / "step1_qc.json").read_text(encoding="utf-8")); tr = QC["fill_rate"]
SRC = [("Prison population rate (per 100\\,000)", "World Prison Brief (ICPR) via Our World in Data; UNODC UN-CTS ``persons held''", "prison_rate", "Calibration target $P(t)$"),
       ("Intentional homicide rate", "UNODC (via OWID and dataUNODC)", "homicide_rate", "External validation only"),
       ("Share of prisoners held for drug offences", "UNODC UN-CTS", "drug_share", "Descriptive"),
       ("Annual cannabis prevalence (15-64)", "World Drug Report 2026, statistical annex", "cannabis_prev", "Target for $\\bar S^D$"),
       ("Arrests for drug possession", "UNODC UN-CTS / WDR 2026", "arrested_drug_possession_per100k", "Descriptive"),
       ("Population, GDP per capita (PPP), unemployment, urbanisation, Gini", "World Bank WDI", "NY.GDP.PCAP.PP.KD", "Covariates (descriptive)")]
L = [f"{a} & {b} & {100 * tr[c]:.1f} & {d} \\\\" for a, b, c, d in SRC]
L.append("Morocco: drug arrests 2022-2025, recidivism (4 years) & DGSN \\citep{DGSN}; DGAPR \\citep{DGAPR} & n/a & Bayesian likelihood (Morocco) \\\\")
write_out("tab00_sources", r"""\begin{table}[t]
\centering
\caption{Data sources of the country-year panel (""" + str(QC["panel_countries"]) + r""" countries, """ + str(QC["panel_rows"]) + r""" country-years, 2000-2024). Fill rate: share of panel rows with a value.}
\label{tab:sources}
\small
\begin{tabular}{p{4.2cm}p{5.2cm}rp{3.2cm}}
\toprule
Variable & Source & Fill (\%) & Use \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------- Table 6: Bayesian calibration ----------------
MC = RES / "calibration_bayes"
Dg = pd.read_csv(MC / "diagnostics_mcmc.csv", index_col=0); Sm = pd.read_csv(MC / "mcmc_summary.csv")
L = []
for iso, d in sorted(Dg.iterrows(), key=lambda t: T.loc[t[0], "country"] if t[0] in T.index else t[0]):
    item_name = T.loc[iso, "country"] if iso in T.index else iso
    L.append(f"{item_name} & {int(d.n_obs)} & {d.n_mc_steps / 1e6:.0f}\\,M & {d.rhat_max:.3f} & {d.ess_min:.0f} & {d.acceptance:.2f} & {100 * d.coverage_95:.0f} & "
             f"{100 * d.recid4_med:.1f} [{100 * d.recid4_low:.1f}, {100 * d.recid4_high:.1f}] & {100 * d.share_ensemble_in_ci:.0f} \\\\")
write_out("tab06_mcmc", r"""\begin{table*}[t]
\centering
\caption{Bayesian calibration (adaptive Metropolis, """ + f"{int(Dg.chains.iloc[0])} independent chains per country; chain length in steps, of which 1/6 burn-in" + r"""). $\hat R_{\max}$: largest split-$\hat R$ over the parameters;
ESS$_{\min}$: smallest effective sample size; coverage: share of observed $\log P(t)$ inside the 95\,\% posterior predictive band;
$r_4$: posterior four-year return-to-prison probability (median and 95\,\% interval); last column: share of the multi-start
ensemble values inside the 95\,\% posterior intervals. For the one country with national auxiliary series (Morocco), drug arrests and the national recidivism rate also enter the likelihood.}
\label{tab:mcmc}
\small
\begin{tabular}{lrrrrrrcr}
\toprule
Country & Years & Length & $\hat R_{\max}$ & ESS$_{\min}$ & Accept. & Coverage (\%) & $r_4$ (\%) & In CI (\%) \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
SmM = Sm[Sm.iso3 == "MAR"].set_index("parameter")
# width of the 95% posterior interval divided by that of the prior (log-normal, sd prior_log_sd): < 1 = learned from the data
Sm["width"] = np.log(Sm.ci_high / Sm.ci_low) / (2 * 1.96 * CFG["calibration"]["prior_log_sd"])
WIDTH = Sm.pivot(index="iso3", columns="parameter", values="width")
for k in M.KEYS9: stat("tab07", f"median_width_{k}", float(WIDTH[k].median()))
L = []
for k in M.KEYS9:
    c = WIDTH[k]
    L.append(f"{SYM[k]} & {DESC[k]} & {c.median():.2f} & [{c.min():.2f}, {c.max():.2f}] & {int((c < 0.5).sum())} & {int((c > 0.8).sum())} \\\\")
write_out("tab07_identifiability", r"""\begin{table}[t]
\centering
\caption{What the prison series identifies: width of the 95\,\% posterior credible interval of each monthly rate, on the log
scale, divided by that of the prior, over the """ + str(len(WIDTH)) + r""" countries calibrated by MCMC (median and range). Values
well below one indicate a rate learned from the data; values close to one, a rate informed mainly by the prior. The last two
columns count the countries where the ratio is below 0.5 and above 0.8.}
\label{tab:identif}
\small
\begin{adjustbox}{max width=\columnwidth}
\begin{tabular}{llrcrr}
\toprule
Rate & Meaning & Width & Range & $<0.5$ & $>0.8$ \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ---------------- Table 8: sensitivity to the weight a_I ----------------
SE = pd.read_csv(RES / "sensitivity_aI.csv")
CASES = ["MAR", "FRA", "USA", "BRA", "ZAF", "IND", "JPN", "MEX", "TUN", "DEU", "AUS", "COL"]   # case-study countries (MCMC)
L = []
for aI, G in SE.groupby("aI"):
    L.append(f"{aI:g} & {100 * G.drop_I.median():.1f} & [{100 * G.drop_I.quantile(.25):.1f}, {100 * G.drop_I.quantile(.75):.1f}] & "
             f"{100 * G.gain.median():.1f} & {G.u.mean():.3f} & {G.v.mean():.3f} & {G.w.mean():.3f} & {100 * G[G.iso3.isin(CASES)].drop_I.median():.1f} \\\\")
write_out("tab08_sensitivity", r"""\begin{table}[t]
\centering
\caption{Sensitivity of the PMP optimum (MAP parameters of each of the """ + str(SE.iso3.nunique()) + r""" countries) to the weight $a_I$:
reduction of the cumulative offending fraction with respect to no control (median and IQR), relative cost reduction
$(J_0-J^\ast)/J_0$, mean controls, and median reduction over the twelve case-study countries.}
\label{tab:sensitivity}
\small
\begin{tabular}{rrcrrrrr}
\toprule
$a_I$ & $\Delta I$ (\%) & IQR & Gain (\%) & $\bar u$ & $\bar v$ & $\bar w$ & Case studies $\Delta I$ (\%) \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------- numbers.tex: macros quoted in the text ----------------
MAC = {}
def mac(item_name, val, fmt):
    MAC[item_name] = (fmt.format(val) if not isinstance(val, str) else val); stat("numbers", item_name, val)
CODE = {"DL": "Dl", "Explicit law": "Law", "PMP-MPC median": "Mpc", "PMP median (OL)": "Pmed",
        "PMP calibrated (OL)": "Pcal", "PPO": "Ppo", "No control": "None"}
CC = {"exact": "P", "noisy": "B"}
for _, r in S.iterrows():
    c = CODE[r.method] + CC[r.condition]
    mac("Reg" + c, r.regret, "{:.3f}"); mac("RegLo" + c, r.regret_ci_low, "{:.3f}"); mac("RegHi" + c, r.regret_ci_high, "{:.3f}")
    mac("Cvar" + c, r.cvar95, "{:.2f}"); mac("Eff" + c, r.efficiency, "{:.1f}"); mac("EffQ" + c, r.eff_p05, "{:.1f}")
    mac("Ms" + c, r.ms, "{:.2f}"); mac("Worse" + c, r.worse, "{:.1f}"); mac("Icum" + c, r.Icum, "{:.3f}"); mac("Imax" + c, 100 * r.Imax, "{:.2f}")
    if np.isfinite(r.kkt): mac("Kkt" + c, r.kkt, "{:.2g}")
for cond in ["exact", "noisy"]:
    for meth in ORDER[1:-1]:
        x = E[(E.method == meth) & (E.condition == cond)].groupby(key).regret.mean()
        d = (x - ref.reindex(x.index)).dropna().values; lo, hi = bootstrap_ic(d, CFG["evaluation"]["bootstrap"])
        c = CODE[meth] + CC[cond]
        mac("Diff" + c, d.mean(), "{:+.3f}"); mac("DiffLo" + c, lo, "{:+.3f}"); mac("DiffHi" + c, hi, "{:+.3f}")
        mac("Win" + c, 100 * (d > 0).mean(), "{:.0f}")
ratio_I = S.set_index(["condition", "method"]).Icum
mac("DropIDlP", 100 * (1 - ratio_I[("exact", "DL")] / ratio_I[("exact", "No control")]), "{:.0f}")
mac("DropILawP", 100 * (1 - ratio_I[("exact", "Explicit law")] / ratio_I[("exact", "No control")]), "{:.0f}")
mac("DropIPcalP", 100 * (1 - ratio_I[("exact", "PMP calibrated (OL)")] / ratio_I[("exact", "No control")]), "{:.0f}")
mac("DropIPpoP", 100 * (1 - ratio_I[("exact", "PPO")] / ratio_I[("exact", "No control")]), "{:.0f}")
mac("NScen", n_ep, "{:d}"); mac("NScenDl", 3 * n_ep, "{:,d}")
mac("RatioMs", S[(S.method == "PMP-MPC median") & (S.condition == "exact")].ms.iloc[0] /
    S[(S.method == "DL") & (S.condition == "exact")].ms.iloc[0], "{:.0f}")
# regions
SR = pd.read_csv(RES / "evaluation" / "synthesis_by_region.csv")
g = SR[(SR.condition == "exact") & (SR.method == "DL")].set_index("region").efficiency
mac("EffDlRegMin", g.min(), "{:.1f}"); mac("EffDlRegMinName", g.idxmin(), "{}"); mac("EffDlRegMax", g.max(), "{:.1f}"); mac("EffDlRegMaxName", g.idxmax(), "{}")
gb = SR[(SR.condition == "noisy") & (SR.method == "DL")].set_index("region").efficiency
mac("EffDlRegMinB", gb.min(), "{:.1f}"); mac("EffDlRegMaxB", gb.max(), "{:.1f}")
gb = SR[(SR.condition == "exact")].pivot(index="region", columns="method", values="regret")
mac("RegionsDlBeats", int(sum((gb["DL"] < gb[m]).all() for m in ["PMP-MPC median", "PPO"]) * 0 + ((gb["DL"] < gb["PMP-MPC median"]) & (gb["DL"] < gb["PPO"])).sum()), "{:d}")
# laws and seeds
ter, gaps, disp = [], [], []
for fold in CFG["validation"]["regions"] + ["all"]:
    if not (RES / "training" / fold / "law_summary.json").exists(): continue   # fold not trained (--quick)
    d = json.loads((RES / "training" / fold / "law_summary.json").read_text(encoding="utf-8"))
    jv = [pd.read_csv(RES / "training" / fold / f"curve_dl_g{g_}.csv").J_validation.iloc[-1] for g_ in CFG["training"]["seeds"]]
    ter.append(d["0.3"]["terms"]); gaps.append(100 * (d["0.3"]["J_validation"] - np.mean(jv)) / abs(np.mean(jv)))
    disp.append(100 * (max(jv) - min(jv)) / abs(np.mean(jv)))
mac("LawTermsMin", min(ter), "{:d}"); mac("LawTermsMax", max(ter), "{:d}"); mac("LawFinalTerms", ter[-1], "{:d}")
mac("LawGapMed", float(np.median(gaps[:-1])), "{:.1f}"); mac("LawGapMax", float(np.max(gaps[:-1])), "{:.1f}")
mac("SeedsSpreadMax", float(np.max(disp)), "{:.1f}")
# final law evaluated at typical states (I = 1% and 0.1%, other states at their country medians)
XI = np.load(RES / "training" / "all" / "law_thr0.3.npy"); fl = M.law_fn(XI)
xm = np.array([T[f"x_final_{e}"].median() for e in ["S", "SD", "I", "P", "R"]])
for I_, item_name in [(0.01, "One"), (0.001, "Thousand")]:
    x = xm.copy(); x[2] = I_; x = x / x.sum(); c = fl(30, x)
    mac(f"LawU{item_name}", c[0], "{:.3f}"); mac(f"LawV{item_name}", c[1], "{:.2g}"); mac(f"LawW{item_name}", c[2], "{:.3f}")
mac("Rmed", 100 * xm[4], "{:.2f}")
# Morocco (figure 8)
SF = pd.read_csv(PROJECT / "figures" / "figure_numbers.csv")
for k, item_name in [("J_morocco_PMP oracle", "JMarOracle"), ("J_morocco_DL", "JMarDl"), ("J_morocco_Explicit law", "JMarLaw"),
               ("J_morocco_PPO", "JMarPpo"), ("J_morocco_No control", "JMarNone")]:
    v = SF[SF.key == k].value
    if len(v): mac(item_name, float(v.iloc[0]), "{:.3f}")
# calibration, properties, MCMC
mac("NCountries", len(T), "{:d}"); mac("RMSEmed", T.rmse_log_prison.median(), "{:.3f}"); mac("RtwoMed", T.r2_log.median(), "{:.2f}")
mac("ShareRtwo", 100 * (T.r2_log > 0.5).mean(), "{:.0f}"); mac("Spearman", B["spearman_I_homicide"], "{:.2f}"); mac("SpearmanP", B["p_value"], "{:.3f}")
mac("MARrmse", m.rmse_log_prison, "{:.3f}"); mac("MARrec", 100 * m.recid4, "{:.1f}"); mac("RecMed", 100 * T.recid4.median(), "{:.1f}")
PR = json.loads((RES / "model_properties.json").read_text(encoding="utf-8"))
mac("RzeroMed", PR["R0_E0_median"], "{:.2f}"); mac("RzeroQa", PR["R0_E0_q25"], "{:.2f}"); mac("RzeroQb", PR["R0_E0_q75"], "{:.2f}")
mac("RzeroShare", 100 * PR["R0_E0_share_above1"], "{:.0f}"); mac("RzeroDMed", PR["R0_E1_median"], "{:.2f}"); mac("RzeroDShare", 100 * PR["R0_E1_share_above1"], "{:.0f}")
mac("RzeroMAR", PR["R0_E0_MAR"], "{:.2f}"); mac("RzeroDMAR", PR["R0_E1_MAR"], "{:.2f}"); mac("PosShare", 100 * PR["share_positivity_condition"], "{:.0f}")
mac("NEns", PR["n_parameter_sets_tested"], "{:d}"); mac("StateMin", PR["min_simulated_state"], "{:.1e}"); mac("ThetaMed", PR["theta_median"], "{:.3f}")
for k, item_name in [(1, "One"), (10, "Ten"), (100, "Hundred")]:
    mac(f"SensI{item_name}", 100 * PR[f"sens_aI{k}_drop_I_med"], "{:.0f}"); mac(f"SensMAR{item_name}", 100 * PR[f"sens_aI{k}_MAR_drop_I"], "{:.0f}")
    mac(f"SensGain{item_name}", 100 * PR[f"sens_aI{k}_gain_med"], "{:.0f}")
mac("McmcCountries", len(Dg), "{:d}"); mac("McmcRhatMax", Dg.rhat_max.max(), "{:.3f}"); mac("McmcEssMin", Dg.ess_min.min(), "{:.0f}")
mac("McmcCov", 100 * Dg.coverage_95.median(), "{:.0f}"); mac("McmcEnsWithin", 100 * Dg.share_ensemble_in_ci.median(), "{:.0f}")
mac("McmcRecMAR", 100 * Dg.loc["MAR"].recid4_med, "{:.1f}"); mac("McmcRecMARlo", 100 * Dg.loc["MAR"].recid4_low, "{:.1f}")
mac("McmcRecMARhi", 100 * Dg.loc["MAR"].recid4_high, "{:.1f}")
base = Dg[Dg.n_mc_steps == Dg.n_mc_steps.min()].iloc[0]
mac("McmcSteps", int(base.n_mc_steps), "{:,d}"); mac("McmcChains", int(base.chains), "{:d}"); mac("McmcBurn", int(base.burnin), "{:,d}")
mac("McmcThin", int(base.thinning), "{:d}"); mac("McmcNLong", int((Dg.n_mc_steps > base.n_mc_steps).sum()), "{:d}")
for k, named in [("th", "Th"), ("gam", "Gam"), ("rho", "Rho"), ("beta", "Beta"), ("a1", "Alphaone"), ("a2", "Alphatwo"), ("lam", "Lam"), ("d1", "Deltaone"), ("d2", "Deltatwo")]:
    mac(f"Width{named}", WIDTH[k].median(), "{:.2f}"); mac(f"Width{named}MAR", WIDTH.loc["MAR", k], "{:.2f}")
mac("McmcNConv", int((Dg.rhat_max < 1.05).sum()), "{:d}"); mac("McmcRhatMaxConv", Dg.rhat_max[Dg.rhat_max < 1.05].max(), "{:.3f}")
(OUT / "numbers.tex").write_text("% Generated by step6_tables.py; do not edit by hand\n" +
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n", encoding="utf-8")
pd.DataFrame(STATS).to_csv(OUT / "table_numbers.csv", index=False)
summary("Step 6: tables", [f"{len(list(OUT.glob('*.tex')))} .tex files in {OUT}",
                              f"{len(STATS)} numbers in table_numbers.csv", "final law:"] + end)
