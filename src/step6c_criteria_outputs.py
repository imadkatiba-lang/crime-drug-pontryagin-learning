"""Step 6c. Criterion-by-criterion comparison of the methods (Table 10).

Inputs: evaluation_realistic/episodes.csv, criteria_generalisation.csv, criteria_data.csv, criteria.log, training.log.
Outputs: results/tables/tab10_criteria.tex and numbers_criteria.tex.
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
from common import RES, PROJECT, summary
import types
B = types.SimpleNamespace()               # header of step 6b: same labels, colours, bootstrap and table A (seed-averaged)
exec(Path(__file__).with_name("step6b_evaluation_outputs.py").read_text(encoding="utf-8").split("# ---------------- filter numbers")[0], B.__dict__)

SRC = RES / "evaluation_realistic"; TAB = PROJECT / "results" / "tables"
A = B.A[B.A.set == "mcmc"]
P = A[A.condition == "exact"]; Bn = A[A.condition == "noisy"]
G = pd.read_csv(SRC / "criteria_generalisation.csv").groupby(["iso3", "draw", "seen_country", "method"], as_index=False).mean(numeric_only=True)
D = pd.read_csv(SRC / "criteria_data.csv")
log = (RES / "training" / "training.log").read_text(encoding="utf-8")
t_dl = [float(x) for x in re.findall(r"DL .*?'seconds': ([\d.]+)", log)]
t_ppo = [float(x) for x in re.findall(r"PPO .*?'seconds': ([\d.]+)", log)]
t_mcmc = [float(x) for x in re.findall(r"acceptance [\d.]+\s+(\d+) s", (RES / "logs" / "step2b_mcmc.log").read_text(encoding="utf-8"))]
GEN = {"DL": "DL", "PPO": "PPO", "Explicit law": "Explicit law"}
n_dl = 6 * 64 + 64 + 64 * 64 + 64 + 64 * 3 + 3
MAC = {}
def mac(k, v, f="{:.0f}"): MAC[k] = f.format(v) if not isinstance(v, str) else v

# ----------------------------- quantities per method -----------------------------
L = {}
for m in B.ORDER:
    p, b = P[P.method == m], Bn[Bn.method == m]
    d = dict(reg=p.regret.mean(), ci=B.boot_countries(p, "regret"), rel=100 * np.nanmedian(p.rel),
             worse=100 * p.worse.mean(), cvar=p.regret[p.regret >= np.quantile(p.regret, 0.95)].mean(),
             noise=100 * (b.regret.mean() / p.regret.mean() - 1), ms=p.ms.mean())
    if m in GEN:
        g = G[G.method == GEN[m]].pivot_table(index=["iso3", "draw"], columns="seen_country", values="regret")
        d["gen"] = 100 * (g["unseen"].mean() / g["seen"].mean() - 1)
    L[m] = d
t_pmp = G.t_pmp_s.mean(); t_rob = G.t_robust_s.mean()
INFO = {  # information on the evaluated country, model gradient, loop, offline cost per new country, training cost, size
    "DL": ("none", "yes (adjoint)", "closed", "0", f"{np.mean(t_dl) / 60:.0f} min $\\times$ 3 seeds", f"{n_dl:,} weights".replace(",", "\\,")),
    "Explicit law": ("none", "via DL", "closed", "0", "DL + 4 min", "9 terms"),
    "PPO": ("none", "no", "closed", "0", f"{np.mean(t_ppo) / 60:.1f} min", f"{n_dl + 3:,} weights".replace(",", "\\,")),
    "PMP median (OL)": ("pooled model", "yes (adjoint)", "open", f"{t_pmp:.2f} s", "n/a", "180 values"),
    "PMP-MPC median": ("pooled model", "yes (adjoint)", "closed", "n/a", "n/a", "model + solver"),
    "PMP country (OL)": ("MAP calibration", "yes (adjoint)", "open", f"calib. + {t_pmp:.2f} s", "n/a", "180 values"),
    "PMP-MPC country": ("MAP calibration", "yes (adjoint)", "closed", "calib.", "n/a", "model + solver"),
    "Robust OL country": ("posterior (MCMC)", "yes (adjoint)", "open", f"{np.median(t_mcmc) / 60:.0f} min + {t_rob:.1f} s", "n/a", "180 values"),
}

# ----------------------------- table (portrait, two panels) -----------------------------
SHORT = {"DL": "Differentiable policy", "Explicit law": "Explicit law", "PPO": "PPO",
         "PMP median (OL)": "PMP, pooled model", "PMP-MPC median": "PMP-MPC, pooled model",
         "PMP country (OL)": "PMP, country model$^\\dagger$", "PMP-MPC country": "PMP-MPC, country model$^\\dagger$",
         "Robust OL country": "Robust open loop$^\\dagger$"}
GRAD = {"yes (adjoint)": "adjoint", "via DL": "via DL", "no": "no"}
INFOC = {"none": "none", "pooled model": "pooled", "MAP calibration": "calibration", "posterior (MCMC)": "posterior"}
f = lambda v, k=3: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{k}f}"
la, lb = [], []
for m in [x for x in B.ORDER if x != "No control"]:
    d, (inf, grad, ol, off, tr, n_size) = L[m], INFO[m]
    la.append(" & ".join([SHORT[m], INFOC[inf], GRAD[grad], ol, tr.replace(" $\\times$ 3 seeds", " (×3)").replace("$\\times$", "×"),
                          off.replace("calib.", "calibration"), f(d["ms"], 2), n_size]) + r" \\")
    lb.append(" & ".join([SHORT[m], f(d["reg"]), f(d["rel"], 1), f(d["worse"], 1), f(d["cvar"], 2), f"{d['noise']:+.0f}",
                          f"{d['gen']:+.0f}" if "gen" in d else "n/a"]) + r" \\")
tex = r"""\begin{table}[!tbp]
\centering
\caption{What each control method needs and delivers. Only the adjoint-trained policy needs neither country information
nor online optimisation while matching the country-informed Pontryagin methods; model-free RL shares its requirements but not
its performance. (a) Information: what must be known about the evaluated country (pooled: one median model for all
countries). Gradient: use of the model's derivatives. Training: one-off offline cost on CPU, shared by all countries (the
differentiable policy uses $9.2\times10^{7}$ simulated transitions per seed, PPO $6\times10^{5}$). Per new country: offline
cost before the first decision (posterior: median MCMC time per country). ms: computing time per monthly decision. Size:
what has to be stored to apply the method. (b) 219 posterior scenarios of the twelve case-study countries, exact dynamics
(as in Table~\ref{tab:synthesis}). CVaR$_{95}$: mean regret beyond its 95th percentile. Noise: change of the mean regret
under 3\,\% state noise. Unseen: change of the mean regret when the evaluated country's region is excluded from training
instead of included, on the same scenarios. $^\dagger$Uses the evaluated country's calibrated model or posterior.}
\label{tab:criteria}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lllllrrl}
\multicolumn{8}{l}{\textit{(a) Requirements and computing cost}} \\
\toprule
Method & Information & Gradient & Loop & Training & Per new country & ms & Size \\
\midrule
""" + "\n".join(la) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}

\vspace{0.8em}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lrrrrrr}
\multicolumn{7}{l}{\textit{(b) Performance, robustness and generalisation}} \\
\toprule
Method & Regret & Rel.\ regret med.\ (\%) & $J>J_0$ (\%) & CVaR$_{95}$ & Noise (\%) & Unseen (\%) \\
\midrule
""" + "\n".join(lb) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
(TAB / "tab10_criteria.tex").write_text(tex, encoding="utf-8")

# ----------------------------- numbers -----------------------------
R = {m: L[m]["reg"] for m in L}
mac("VInfoGapPmp", 100 * (R["PMP median (OL)"] - R["DL"]) / (R["PMP median (OL)"] - R["PMP country (OL)"]))
mac("VInfoGapMpc", 100 * (R["PMP-MPC median"] - R["DL"]) / (R["PMP-MPC median"] - R["PMP-MPC country"]))
mac("VGenDlAbs", L["DL"]["gen"]); mac("VGenDl", L["DL"]["gen"], "{:+.0f}"); mac("VGenPpo", L["PPO"]["gen"], "{:+.0f}"); mac("VGenLaw", L["Explicit law"]["gen"], "{:+.0f}"); mac("VGenLawAbs", L["Explicit law"]["gen"])
for m, c in [("DL", "Dl"), ("PPO", "Ppo"), ("Explicit law", "Law"), ("PMP country (OL)", "Pcal"), ("PMP-MPC country", "Mpcp"),
             ("Robust OL country", "Rob"), ("PMP median (OL)", "Pmed"), ("PMP-MPC median", "Mpc")]:
    mac(f"VNoise{c}", L[m]["noise"], "{:+.0f}"); mac(f"VCvar{c}", L[m]["cvar"], "{:.2f}")
mac("VTimePmp", t_pmp, "{:.2f}"); mac("VTimeRob", t_rob, "{:.1f}"); mac("VTimeMcmc", np.median(t_mcmc) / 60, "{:.0f}")
mac("VTimeDl", np.mean(t_dl) / 60, "{:.0f}"); mac("VTimePpo", np.mean(t_ppo) / 60, "{:.1f}")
mac("VTransDl", "9.2\\times10^{7}"); mac("VTransPpo", "6\\times10^{5}"); mac("VTransDlFive", "1.5\\times10^{6}")
mac("VFracFive", 100 * D.frac50.mean()); mac("VFracFiveMin", 100 * D.frac50.min())
mac("VNWeights", f"{n_dl:,}".replace(",", "\\,"))
(TAB / "numbers_criteria.tex").write_text("% Generated by step6c_criteria_outputs.py\n" + "\n".join(
    f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n", encoding="utf-8")

summary("Step 6c: criteria", [f"{k} = {v}" for k, v in MAC.items()] + [f"{m}: {d}" for m, d in L.items()])
