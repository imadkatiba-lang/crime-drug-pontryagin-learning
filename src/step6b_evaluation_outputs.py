"""Step 6b. Figures, tables and numbers of the realistic evaluation.

Input: results/evaluation_realistic/episodes.csv, scenarios.csv, filter.json
Outputs: figures fig05 to fig09 and figS1; tables tab03, tab04, tab09; numbers_evaluation.tex; evaluation_numbers.csv.
Confidence intervals: bootstrap over countries (draws of one country are not independent), 2,000 resamples.
"""
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from common import CFG, RES, FIG, PROJECT, summary
from model import simulate, pmp_solve, N_STEPS
import core as M
import step4b_evaluation as E4

SRC = RES / "evaluation_realistic"; TAB = PROJECT / "results" / "tables"
DPI = CFG["figures"]["dpi"]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "figure.dpi": 150})
ORDER = ["DL", "Explicit law", "PPO", "PMP median (OL)", "PMP-MPC median",
         "PMP country (OL)", "PMP-MPC country", "Robust OL country", "No control"]
EN = {"DL": "Differentiable policy (ours)", "Explicit law": "Explicit law (ours)", "PPO": "PPO (model-free RL)",
      "PMP median (OL)": "PMP, median model (open loop)", "PMP-MPC median": "PMP-MPC, median model",
      "PMP country (OL)": "PMP, country model (open loop)$^\\dagger$", "PMP-MPC country": "PMP-MPC, country model$^\\dagger$",
      "Robust OL country": "Robust open loop, country uncertainty$^\\dagger$", "No control": "No control"}
ENF = {k: v.replace("$^\\dagger$", " †") for k, v in EN.items()}
COLORS = {"DL": "#003f5c", "Explicit law": "#2a9d8f", "PPO": "#ffa600", "PMP median (OL)": "#bc5090",
        "PMP-MPC median": "#ef5675", "PMP country (OL)": "#7a5195", "PMP-MPC country": "#58508d", "Robust OL country": "#8a8a3a",
        "No control": "#9e9e9e", "PMP oracle": "#222222"}
CODE = {"DL": "Dl", "Explicit law": "Law", "PPO": "Ppo", "PMP median (OL)": "Pmed", "PMP-MPC median": "Mpc",
        "PMP country (OL)": "Pcal", "PMP-MPC country": "Mpcp", "Robust OL country": "Rob", "No control": "None"}
SET_CODE = {"mcmc": "M", "multistart": "G"}; COND_CODE = {"exact": "P", "noisy": "B"}
COUNTRY_NAME = {"MAR": "Morocco", "FRA": "France", "USA": "United States", "BRA": "Brazil", "ZAF": "South Africa", "IND": "India",
            "JPN": "Japan", "MEX": "Mexico", "TUN": "Tunisia", "DEU": "Germany", "AUS": "Australia", "COL": "Colombia"}
MAC, STATS = {}, []


def mac(item_name, val, fmt="{:.3f}"):
    s = fmt.format(val) if not isinstance(val, str) else val
    MAC[item_name] = s; STATS.append(dict(key=item_name, value=s))


def save_fig(fig, item_name):
    for ext in CFG["figures"]["formats"]:
        fig.savefig(FIG / f"{item_name}.{ext}", dpi=DPI)
    plt.close(fig); print("  ", item_name)


def boot_countries(G, col, f=np.mean, n=2000, seed=0):
    """95% confidence interval by resampling countries (statistic f over the episodes of the drawn countries)."""
    by_country = {k: g[col].values for k, g in G.groupby("iso3")}; keys = list(by_country)
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        v = np.concatenate([by_country[keys[j]] for j in rng.integers(len(keys), size=len(keys))]); v = v[np.isfinite(v)]
        out.append(f(v))
    return np.percentile(out, [2.5, 97.5])


D = pd.read_csv(SRC / "episodes.csv"); F = json.loads((SRC / "filter.json").read_text())
SC = pd.read_csv(SRC / "scenarios.csv")
# differentiable policy: mean of the 3 seeds per scenario for paired comparisons (seed spread in Fig. S1)
K = ["set", "iso3", "draw", "condition", "method"]
A = D.groupby(K, as_index=False).agg(region=("region", "first"), J=("J", "mean"), J_ref=("J_ref", "first"),
                                     J_none=("J_none", "first"), Icum=("Icum", "mean"), Imax=("Imax", "mean"), ms=("ms", "mean"),
                                     u=("u_mean", "mean"), v=("v_mean", "mean"), w=("w_mean", "mean"))
A["regret"] = A.J - A.J_ref; A["gain"] = A.J_none - A.J_ref
A["rel"] = np.where(A.gain >= 0.01 * A.J_none, A.regret / A.gain, np.nan)
A["worse"] = (A.J - A.J_none) > 0.01 * A.J_none
I0 = A[A.method == "No control"].set_index(["set", "iso3", "draw", "condition"]).Icum
A["dropI"] = 100 * (1 - A.Icum / A.set_index(["set", "iso3", "draw", "condition"]).index.map(I0).values)

# ---------------- filter numbers ----------------
mac("VGrowthLow", F["growth5_low"], "{:.2f}"); mac("VGrowthHigh", F["growth5_high"], "{:.2f}")
mac("VNPairs", f"{F['n_pairs']:,}", "{}"); mac("VNScenTot", F["n_scenarios"], "{:d}"); mac("VNScenPl", F["n_plausible"], "{:d}")
for j, (n, k) in F["per_set"].items():
    mac(f"VNScen{SET_CODE[j]}", k, "{:d}"); mac(f"VNScenAv{SET_CODE[j]}", n, "{:d}")
    mac(f"VNCountries{SET_CODE[j]}", A[(A.set == j)].iso3.nunique(), "{:d}")
# naive protocol: peak I without control when the initial state does not belong to the draw
old = pd.read_csv(RES / "evaluation" / "episodes.csv"); o = old[(old.condition == "exact") & (old.method == "No control")]
mac("VOldImaxTen", 100 * (o.Imax > 0.10).mean(), "{:.1f}"); mac("VOldImaxMax", 100 * o.Imax.max(), "{:.0f}")
g = SC[SC.plausible]; mac("VNewImaxMax", 100 * g.Imax0.max(), "{:.1f}"); mac("VExplRemoved", 100 * (~SC.plausible).mean(), "{:.0f}")

# ---------------- Table 3: synthesis ----------------
L = []
for scen_set, set_title_text in [("mcmc", f"Posterior scenarios, {MAC['VNCountriesM']} case-study countries ({MAC['VNScenM']} scenarios)"),
                       ("multistart", f"Multi-start scenarios, {MAC['VNCountriesG']} countries ({MAC['VNScenG']} scenarios)")]:
    for cond, tc in [("exact", "exact dynamics"), ("noisy", "3\\,\\% state noise")]:
        L.append(f"\\midrule\n\\multicolumn{{8}}{{l}}{{\\textit{{{set_title_text}, {tc}}}}} \\\\")
        G = A[(A.set == scen_set) & (A.condition == cond)]
        for m in ORDER:
            g = G[G.method == m]
            lo, hi = boot_countries(g, "regret"); q = np.quantile(g.regret, 0.95); cv = g.regret[g.regret >= q].mean()
            rm = np.nanmedian(g.rel); dI = g.dropI.median(); pi = 100 * g.worse.mean()
            c = f"V{CODE[m]}{SET_CODE[scen_set]}{COND_CODE[cond]}"
            mac(f"{c}Reg", g.regret.mean()); mac(f"{c}RegLo", lo); mac(f"{c}RegHi", hi); mac(f"{c}Rel", 100 * rm, "{:.1f}")
            mac(f"{c}Cvar", cv); mac(f"{c}Worse", pi, "{:.1f}"); mac(f"{c}DropI", dI, "{:.1f}"); mac(f"{c}Ms", g.ms.mean(), "{:.2f}")
            L.append(f"{EN[m]} & {g.regret.mean():.3f} & [{lo:.3f}, {hi:.3f}] & {cv:.2f} & "
                     f"{'n/a' if m == 'No control' else f'{100 * rm:.1f}'} & {pi:.1f} & {dI:.1f} & {g.ms.mean():.2f} \\\\")
(TAB / "tab03_synthesis.tex").write_text(r"""\begin{table*}[t]
\centering
\caption{Pontryagin methods and learned policies on countries never seen in training: the adjoint-trained policy matches
the country-informed Pontryagin methods and outperforms all uninformed ones. Out-of-sample evaluation on realistic scenarios (leave-one-region-out; models trained once, not retrained).
Regret $J-J_{\mathrm{ref}}$ ($J_{\mathrm{ref}}$: PMP optimum with the true parameters, or PMP-MPC with the true parameters on the
same noisy trajectory) with 95\,\% confidence interval obtained by resampling countries; CVaR$_{95}$ of the regret;
median relative regret $(J-J_{\mathrm{ref}})/(J_0-J_{\mathrm{ref}})$ (scenarios where the attainable gain is at least 1\,\% of $J_0$);
share of scenarios more than 1\,\% worse than no control; median reduction of the cumulative offending fraction; computing time per
decision. The differentiable policy is averaged over its three seeds. $^\dagger$Uses the calibrated model or posterior of the
evaluated country, which the learned policies never see.}
\label{tab:synthesis}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lrcrrrrr}
\toprule
Method & Regret & 95\,\% CI & CVaR$_{95}$ & Rel. regret med. (\%) & $J>J_0$ (\%) & $\Delta I$ med. (\%) & ms/decision \\
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
""", encoding="utf-8")

# ---------------- Table 4: paired differences ----------------
L = []
for scen_set in ["mcmc", "multistart"]:
    G = A[(A.set == scen_set) & (A.condition == "exact")]
    W = G.pivot_table(index=["iso3", "draw"], columns="method", values="regret").reset_index()
    for m in ORDER:
        if m in ("DL", "No control"): continue
        W["d"] = W[m] - W["DL"]; lo, hi = boot_countries(W, "d"); win = 100 * (W.d > 1e-9).mean()
        c = f"V{CODE[m]}{SET_CODE[scen_set]}"
        mac(f"{c}Diff", W.d.mean(), "{:+.3f}"); mac(f"{c}DiffLo", lo, "{:+.3f}"); mac(f"{c}DiffHi", hi, "{:+.3f}"); mac(f"{c}Win", win, "{:.0f}")
        sig = "" if lo <= 0 <= hi else "$^\\ast$"
        L.append(f"{'Posterior' if scen_set == 'mcmc' else 'Multi-start'} & {EN[m]} & {W.d.mean():+.3f}{sig} & [{lo:+.3f}, {hi:+.3f}] & {win:.0f} \\\\")
    L.append("\\midrule")
(TAB / "tab04_paired.tex").write_text(r"""\begin{table}[t]
\centering
\caption{Paired regret differences under exact dynamics, method minus differentiable policy (same country, draw and seed),
with 95\,\% confidence intervals obtained by resampling countries ($^\ast$: interval excludes zero). Positive values favour the
differentiable policy; last column: share of scenarios in which it is strictly better.}
\label{tab:paired}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llrcr}
\toprule
Scenarios & Method & $\Delta$ regret & 95\,\% CI & Policy better (\%) \\
\midrule
""" + "\n".join(L[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""", encoding="utf-8")

# ---------------- Table 9: case studies (12 countries, posterior) ----------------
CASES = ["DL", "Explicit law", "PPO", "PMP-MPC median", "PMP-MPC country", "Robust OL country"]
L = []; G = A[(A.set == "mcmc") & (A.condition == "exact")]; case_stats = []
_n = G[G.method == "No control"]
CASE_ORDER = sorted([i for i in E4.MCMC_COUNTRIES if i in set(_n.iso3)],      # countries sorted by decreasing attainable gain
                   key=lambda i: -np.median((_n[_n.iso3 == i].gain / _n[_n.iso3 == i].J_none)))
for iso in CASE_ORDER:
    g = G[G.iso3 == iso]
    if g.empty: continue
    no_ctrl = g[g.method == "No control"]; gain = 100 * np.median(no_ctrl.gain / no_ctrl.J_none)
    ior = 100 * (1 - g[g.method == "PMP-MPC country"].Icum.values / no_ctrl.Icum.values)   # reference: country model
    vals = [np.nanmedian(g[g.method == m].rel) * 100 for m in CASES]
    best = int(np.nanargmin(vals))
    cell = [(f"\\textbf{{{v:.0f}}}" if k == best else f"{v:.0f}") for k, v in enumerate(vals)]
    L.append(f"{COUNTRY_NAME[iso]} & {len(no_ctrl)} & {gain:.1f} & " + " & ".join(cell) + " \\\\")
    case_stats.append(dict(iso3=iso, n=len(no_ctrl), gain=gain, **{m: v for m, v in zip(CASES, vals)}))
    mac(f"VCase{iso}Gain", gain, "{:.1f}"); mac(f"VCase{iso}N", len(no_ctrl), "{:d}")
    for m, v in zip(CASES, vals): mac(f"VCase{iso}{CODE[m]}", v, "{:.0f}")
CS = pd.DataFrame(case_stats); CS.to_csv(SRC / "case_studies.csv", index=False)
mac("VCaseDlBeatsMpcMed", int((CS["DL"] < CS["PMP-MPC median"]).sum()), "{:d}")
mac("VCaseDlBeatsPpo", int((CS["DL"] < CS["PPO"]).sum()), "{:d}")
mac("VCaseDlBeatsLaw", int((CS["DL"] < CS["Explicit law"]).sum()), "{:d}")
mac("VCaseDlBeatsMpcp", int((CS["DL"] < CS["PMP-MPC country"]).sum()), "{:d}")
mac("VCaseDlBeatsRob", int((CS["DL"] < CS["Robust OL country"]).sum()), "{:d}")
mac("VCaseN", len(CS), "{:d}")
mac("VCaseGainMin", CS.gain.min(), "{:.1f}"); mac("VCaseGainMax", CS.gain.max(), "{:.1f}")
mac("VCaseGainMinName", COUNTRY_NAME[CS.iso3[CS.gain.idxmin()]], "{}"); mac("VCaseGainMaxName", COUNTRY_NAME[CS.iso3[CS.gain.idxmax()]], "{}")
(TAB / "tab09_case_studies.tex").write_text(r"""\begin{table*}[t]
\centering
\caption{Case studies: the twelve countries calibrated by MCMC, evaluated on draws of their posterior (exact dynamics), ordered by attainable gain.
Gain: median attainable reduction of the cost, $(J_0-J^\ast)/J_0$. Other columns: median relative regret
$(J-J^\ast)/(J_0-J^\ast)$ in \% (0: optimal; 100: no better than no control; above 100: worse than no control); best value in bold.
$^\dagger$Uses the posterior of the evaluated country.}
\label{tab:cases}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lrrrrrrrr}
\toprule
Country & Draws & Gain (\%) & Differentiable & Explicit law & PPO & PMP-MPC median & PMP-MPC country$^\dagger$ & Robust OL$^\dagger$ \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
""", encoding="utf-8")

# ---------------- other numbers ----------------
G = A[(A.set == "mcmc") & (A.condition == "exact")]
no_ctrl = G[G.method == "No control"]
mac("VGainMedM", 100 * np.median(no_ctrl.gain / no_ctrl.J_none), "{:.1f}")
mac("VGainMedG", 100 * np.median(A[(A.set == "multistart") & (A.condition == "exact") & (A.method == "No control")].eval("gain/J_none")), "{:.1f}")
dl = G[G.method == "DL"].copy(); dl["gr"] = dl.gain / dl.J_none
mac("VWorseDlGainLow", 100 * dl[dl.gr < 0.05].worse.mean(), "{:.0f}"); mac("VWorseDlGainHigh", 100 * dl[dl.gr >= 0.10].worse.mean(), "{:.0f}")
mac("VShareGainLow", 100 * (dl.gr < 0.05).mean(), "{:.0f}")
for m in ["DL", "PMP-MPC country", "Explicit law", "PPO"]:
    g = G[G.method == m]; mac(f"V{CODE[m]}MU", g.u.mean(), "{:.3f}"); mac(f"V{CODE[m]}MV", g.v.mean(), "{:.3f}"); mac(f"V{CODE[m]}MW", g.w.mean(), "{:.3f}")
og = A[(A.set == "mcmc") & (A.condition == "exact")]
ms_dl = A[A.method == "DL"].ms.mean(); ms_mpc = A[A.method == "PMP-MPC country"].ms.mean()
mac("VRatioMs", ms_mpc / ms_dl, "{:.0f}")
gr = D[(D.method.str.startswith("DL")) & (D.condition == "exact")].groupby(["set", "seed"]).regret.mean()
mac("VSeedsSpread", 100 * (gr.groupby(level=0).max() / gr.groupby(level=0).min() - 1).max(), "{:.0f}")

# ---------------- Figures ----------------
FIG.mkdir(exist_ok=True)
MF = [m for m in ORDER if m != "No control"]
# Fig. 5: mean regret
fig, axs = plt.subplots(2, 1, figsize=(6.6, 6.6))
for a, scen_set, lt in zip(axs, ["mcmc", "multistart"], ["a", "b"]):
    G = A[(A.set == scen_set) & (A.condition == "exact")]
    for k, m in enumerate(MF):
        g = G[G.method == m]; v = g.regret.mean(); lo, hi = boot_countries(g, "regret")
        a.barh(k, v, color=COLORS[m]); a.plot([lo, hi], [k, k], color="k", lw=1)
    a.set_yticks(range(len(MF)), [ENF[m] for m in MF]); a.invert_yaxis(); a.set_xlabel("Mean regret J − J* (95% CI over countries)")
    a.set_title(f"({lt}) " + ("Posterior scenarios, 12 case-study countries" if scen_set == "mcmc" else f"Multi-start scenarios, {MAC['VNCountriesG']} countries"))
fig.tight_layout(); save_fig(fig, "fig05_regret")
# Fig. 6: distribution of the relative regret
fig, axs = plt.subplots(2, 1, figsize=(6.6, 6.6))
for a, scen_set, lt in zip(axs, ["mcmc", "multistart"], ["a", "b"]):
    G = A[(A.set == scen_set) & (A.condition == "exact")]
    data = [np.clip(G[G.method == m].rel.dropna().values * 100, -50, 300) for m in MF]
    bp = a.boxplot(data, orientation="horizontal", widths=0.6, showfliers=False, patch_artist=True)
    for p_, m in zip(bp["boxes"], MF): p_.set_facecolor(COLORS[m]); p_.set_alpha(0.75)
    a.axvline(100, color="#9e9e9e", ls="--", lw=0.8); a.axvline(0, color="k", lw=0.6)
    a.set_yticks(range(1, len(MF) + 1), [ENF[m] for m in MF]); a.invert_yaxis()
    a.set_xlabel("Relative regret (%)  (0 = optimal, 100 = no control)")
    a.set_title(f"({lt}) " + ("Posterior scenarios" if scen_set == "mcmc" else "Multi-start scenarios"))
fig.tight_layout(); save_fig(fig, "fig06_relative_regret")
# Fig. 7: case studies
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for k, m in enumerate(CASES):
    ax.plot(np.arange(len(CS)) + (k - 2.5) * 0.1, np.clip(CS[m].values, -20, 250), "o", ms=4.5, color=COLORS[m], label=ENF[m])
ax.axhline(100, color="#9e9e9e", ls="--", lw=0.8); ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(CS)), [COUNTRY_NAME[i] for i in CS.iso3], rotation=35, ha="right")
ax.set_ylabel("Median relative regret (%)"); ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3)); ax.set_title("Case studies: twelve countries, posterior draws")
fig.tight_layout(); save_fig(fig, "fig07_case_studies")
# Fig. 8: trajectories of four countries (median posterior draw)
countries = M.Countries(); S4 = [i for i in ["COL", "TUN", "FRA", "USA"] if (RES / "calibration_bayes" / f"posterior_{i}.npz").exists()]   # two large and two small attainable gains
fig, axs = plt.subplots(4, 2, figsize=(6.6, 9.4)); axs = axs.T   # one row per country: I (left), u (right)
for j, iso in enumerate(S4):
    sc = [s for s in E4.country_scenarios(iso, countries, (F["growth5_low"], F["growth5_high"])) if s["set"] == "mcmc" and s["plausible"]]
    gains = []
    for s in sc:
        J0 = simulate(lambda i, x: np.zeros(3), s["p"], s["x0"])[2]; gains.append(J0)
    s = sc[int(np.argsort(gains)[len(gains) // 2])]
    fold = countries.T.loc[iso, "region"]; meth = E4.methods(fold, countries, iso, s["x0"])
    C_or, *_ = pmp_solve(s["p"], s["x0"])
    traj = {"PMP oracle": lambda i, x: C_or[i], "DL": meth["DL g0"](), "PMP-MPC country": meth["PMP-MPC country"](),
            "PPO": meth["PPO"](), "No control": meth["No control"]()}
    for m, fn in traj.items():
        xs, cs, J = simulate(fn, s["p"], s["x0"])
        lab = ENF.get(m, m)
        axs[0, j].plot(np.arange(N_STEPS + 1), 100 * xs[:, 2], color=COLORS[m], lw=1.3, label=lab)
        if m != "No control": axs[1, j].step(np.arange(N_STEPS), cs[:, 0], where="post", color=COLORS[m], lw=1.2)
        mac(f"VTraj{iso}{CODE.get(m, 'Oracle')}", J, "{:.4f}")
    axs[0, j].set_title(f"({'aceg'[j]}) {COUNTRY_NAME[iso]}: offending fraction I (%)", fontsize=8)
    axs[1, j].set_title(f"({'bdfh'[j]}) {COUNTRY_NAME[iso]}: treatment u(t)", fontsize=8)
    if j == 3: axs[0, j].set_xlabel("Month"); axs[1, j].set_xlabel("Month")
    axs[1, j].set_ylim(-0.01, 0.31)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(); save_fig(fig, "fig08_country_trajectories")
# Fig. 9: over-intervention by attainable gain
fig, ax = plt.subplots(figsize=(6.6, 3.8))
G = A[(A.condition == "exact")].copy(); G["gr"] = 100 * G.gain / G.J_none
bins = [0, 1, 2.5, 5, 10, 20, 100]; pct = np.arange(len(bins) - 1)
for m in ["DL", "Explicit law", "PPO", "PMP-MPC median", "PMP-MPC country", "Robust OL country"]:
    g = G[G.method == m]; y = g.groupby(pd.cut(g.gr, bins), observed=False).worse.mean() * 100
    ax.plot(pct, y.values, "o-", color=COLORS[m], lw=1.2, ms=3.5, label=ENF[m])
ax.set_xticks(pct, [f"{bins[k]}-{bins[k + 1]}" for k in range(len(bins) - 1)]); ax.set_xlabel("Attainable gain (J0 − J*)/J0 (%)")
ax.set_ylabel("Scenarios worse than no control (%)"); ax.legend(fontsize=7); ax.set_title("Over-intervention in low-crime scenarios (both scenario sets)")
fig.tight_layout(); save_fig(fig, "fig09_over_intervention")
# Fig. S1: seeds
g = D[(D.method.str.startswith("DL")) & (D.condition == "exact")].groupby(["set", "region", "seed"]).regret.mean().reset_index()
regs = sorted(g.region.unique()); fig, ax = plt.subplots(figsize=(6.6, 3.2))
for k, scen_set in enumerate(["mcmc", "multistart"]):
    for j, r in enumerate(regs):
        v = g[(g.set == scen_set) & (g.region == r)].regret.values
        ax.plot(np.full(len(v), j + 0.15 * (2 * k - 1)), v, "o" if k == 0 else "s", ms=4, color=COLORS["DL"] if k == 0 else COLORS["PPO"],
                label=("Posterior scenarios" if scen_set == "mcmc" else "Multi-start scenarios") if j == 0 else None)
ax.set_xticks(range(len(regs)), regs); ax.set_ylabel("Mean regret per seed"); ax.legend(fontsize=7)
ax.set_title("Seed-to-seed reproducibility of the differentiable policy"); save_fig(fig, "figS1_seed_reproducibility")

# quantified gains: relative reduction of the mean regret, decision time
GM = A[(A.set == "mcmc") & (A.condition == "exact")].groupby("method").regret.mean()
for a_, b_, item_name in [("DL", "PMP-MPC median", "VBenefitDlMpc"), ("DL", "PMP median (OL)", "VBenefitDlPmed"),
                    ("DL", "PPO", "VBenefitDlPpo"), ("DL", "Explicit law", "VBenefitDlLaw")]:
    mac(item_name, 100 * (1 - GM[a_] / GM[b_]), "{:.0f}")
mac("VPpoVsNone", 100 * (1 - GM["PPO"] / GM["No control"]), "{:.0f}")
mac("VDlVsNone", 100 * (1 - GM["DL"] / GM["No control"]), "{:.0f}")
mac("VMsDlAll", A[A.method == "DL"].ms.mean(), "{:.2f}"); mac("VMsMpcpAll", A[A.method == "PMP-MPC country"].ms.mean(), "{:.1f}")
mac("VMsPpoAll", A[A.method == "PPO"].ms.mean(), "{:.2f}")
(TAB / "numbers_evaluation.tex").write_text("% Generated by step6b_evaluation_outputs.py; do not edit by hand\n" +
                                     "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n", encoding="utf-8")
pd.DataFrame(STATS).to_csv(TAB / "evaluation_numbers.csv", index=False)
summary("Step 6b: evaluation figures, tables and numbers", [f"{len(MAC)} macros in numbers_evaluation.tex"])
