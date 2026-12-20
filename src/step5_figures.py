"""Step 5. Figures 1 to 4 of the article (PNG and vector PDF) in figures/, with figures/figure_numbers.csv
listing every number shown in the figures.

Fig. 1  Global data: latest prison rate and leave-one-region-out folds
Fig. 2  Calibration fit: modelled versus observed prison population, one country per region
Fig. 3  (a) Distribution of the calibrated parameters (b) external check against UNODC homicide rates
Fig. 4  Learning curves (cost on the held-out region), 6 folds x 3 seeds
The model diagram (Fig. 0) and the workflow are drawn by diagrams.py; Figs. 5 to 9 and S1 by step6b.
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from common import CFG, PANEL, RES, FIG, summary
import core as M

DPI = CFG["figures"]["dpi"]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "figure.dpi": 150})
COLORS = {"PMP oracle": "#222222", "PMP calibrated (OL)": "#7a5195", "PMP median (OL)": "#bc5090", "PMP-MPC median": "#ef5675",
        "DL": "#003f5c", "Explicit law": "#2a9d8f", "PPO": "#ffa600", "No control": "#9e9e9e"}
EN = {"PMP calibrated (OL)": "PMP, country fit (open loop)", "PMP median (OL)": "PMP, median model (open loop)",
      "PMP-MPC median": "PMP-MPC, median model", "DL": "Differentiable policy (ours)",
      "Explicit law": "Explicit law (ours)", "PPO": "PPO (model-free RL)", "No control": "No control",
      "PMP oracle": "PMP oracle"}
COND_EN = {"exact": "Exact dynamics", "noisy": "3% state noise"}
STATS = []


def stat(fig, key, val): STATS.append(dict(figure=fig, key=key, value=val))


def title(ax, letter, txt): ax.set_title(f"({letter}) {txt}", loc="center")


def save_fig(fig, item_name):
    for ext in CFG["figures"]["formats"]:
        fig.savefig(FIG / f"{item_name}.{ext}", dpi=DPI)
    plt.close(fig); print("  ", item_name)


pan = pd.read_csv(PANEL / "panel_country_year.csv"); countries = M.Countries(); T = countries.T
ep = pd.read_csv(RES / "evaluation" / "episodes.csv"); S = pd.read_csv(RES / "evaluation" / "synthesis.csv")
SR = pd.read_csv(RES / "evaluation" / "synthesis_by_region.csv")
METH = [m for m in ["DL", "Explicit law", "PMP-MPC median", "PMP calibrated (OL)", "PMP median (OL)", "PPO", "No control"]
        if m in set(S.method)]


# ---------------- Fig. 1: world map ----------------
try:
    import cartopy.crs as ccrs, cartopy.io.shapereader as shpreader
    last_obs = pan.dropna(subset=["prison_rate"]).sort_values("year").groupby("iso3").last()
    fig = plt.figure(figsize=(6.6, 7.8))      # two maps of the same size: fixed axes positions
    axs = [fig.add_axes([0.02, 0.60, 0.96, 0.37], projection=ccrs.Robinson()),
           fig.add_axes([0.02, 0.09, 0.96, 0.37], projection=ccrs.Robinson())]
    cax = fig.add_axes([0.25, 0.575, 0.50, 0.013])
    shp = shpreader.Reader(shpreader.natural_earth("110m", "cultural", "admin_0_countries"))
    cmap = plt.get_cmap("viridis"); norm = mpl.colors.LogNorm(30, 700)
    regs = CFG["validation"]["regions"]; cr = dict(zip(regs, plt.get_cmap("Set2").colors))
    for rec in shp.records():
        iso = rec.attributes.get("ADM0_A3"); geo = rec.geometry
        if iso in last_obs.index:
            axs[0].add_geometries([geo], ccrs.PlateCarree(), facecolor=cmap(norm(last_obs.loc[iso, "prison_rate"])), edgecolor="w", lw=0.2)
        else:
            axs[0].add_geometries([geo], ccrs.PlateCarree(), facecolor="#eeeeee", edgecolor="w", lw=0.2)
        fc = cr.get(T.loc[iso, "region"]) if iso in T.index else "#eeeeee"
        axs[1].add_geometries([geo], ccrs.PlateCarree(), facecolor=fc, edgecolor="w", lw=0.2)
    for ax in axs: ax.set_global(); ax.spines["geo"].set_linewidth(0.3)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal",
                      label="Prisoners per 100,000 (latest year)")
    cb.ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    cb.set_ticks([30, 50, 100, 200, 400, 700]); cb.set_ticklabels(["30", "50", "100", "200", "400", "700"])
    axs[1].legend(handles=[mpl.patches.Patch(color=cr[r], label=f"{r} ({(T.region == r).sum()})") for r in regs],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    title(axs[0], "a", "Prison population rate (WPB / UNODC)"); title(axs[1], "b", "Calibrated countries and validation folds")
    stat("fig01", "calibrated_countries", len(T)); stat("fig01", "panel_countries", pan.iso3.nunique())
    save_fig(fig, "fig01_global_data")
except Exception as e:
    print("   fig01 skipped:", e)

# ---------------- Fig. 2: calibration fit ----------------
import step2_calibration as E2
selection = [c for c in ["AUS", "BRA", "FRA", "IND", "USA", "ZAF"] if c in T.index][:6]   # one country per region
fig, axs = plt.subplots(3, 2, figsize=(6.6, 7.6)); axs = axs.ravel()
for k, iso in enumerate(selection):
    d = pan[(pan.iso3 == iso)].dropna(subset=["prison_rate"]).sort_values("year")
    p = np.array([T.loc[iso, kk] for kk in E2.KEYS]); n_years = d.year.values
    xs = E2.trajectory(p, T.loc[iso, "I0"], T.loc[iso, "SD0"], d.prison_rate.values[0] * 1e-5, 12 * (n_years[-1] - n_years[0]))
    tm = n_years[0] + np.arange(len(xs)) / 12
    axs[k].plot(tm, xs[:, 3] * 1e5, color=COLORS["DL"], lw=1.4, label="Model")
    for src, mk in [("WPB/OWID", "o"), ("UNODC", "s")]:
        q = d[d.prison_source == src]; axs[k].plot(q.year, q.prison_rate, mk, ms=3.5, mfc="w", color="k", label=f"Observed ({src})")
    title(axs[k], "abcdef"[k], f"{T.loc[iso, 'country']} (RMSE log = {T.loc[iso, 'rmse_log_prison']:.3f})")
    axs[k].set_ylabel("Prisoners per 100,000") if k % 2 == 0 else None
    stat("fig02", f"rmse_log_{iso}", T.loc[iso, "rmse_log_prison"])
axs[0].legend(loc="best", fontsize=7); fig.tight_layout(); save_fig(fig, "fig02_calibration_fit")

# ---------------- Fig. 3: parameters and external check ----------------
from scipy.stats import spearmanr
fig, axs = plt.subplots(2, 1, figsize=(6.6, 7.2))
labels = {"a1": "α₁", "a2": "α₂", "th": "θ", "beta": "β", "gam": "γ", "lam": "λ", "d1": "δ₁", "d2": "δ₂", "rho": "ρ"}
vals = [np.log10(T[k].values) for k in E2.KEYS]
vp = axs[0].violinplot(vals, showmedians=True, widths=0.8)
for b in vp["bodies"]: b.set_facecolor(COLORS["DL"]); b.set_alpha(0.35)
axs[0].set_xticks(range(1, 10), [labels[k] for k in E2.KEYS]); axs[0].set_ylabel("log₁₀ monthly rate")
title(axs[0], "a", f"Calibrated parameters across {len(T)} countries")
hom = pan.groupby("iso3").homicide_rate.mean(); v = T.join(hom).dropna(subset=["homicide_rate"])
rs, ps = spearmanr(v.I_mean, v.homicide_rate)
for r, c in zip(CFG["validation"]["regions"], plt.get_cmap("Set2").colors):
    q = v[v.region == r]; axs[1].scatter(q.I_mean * 100, q.homicide_rate, s=10, color=c, label=r, alpha=0.85)
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("Model offending fraction I (%)")
axs[1].set_ylabel("UNODC homicide rate per 100,000"); axs[1].legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.13), handletextpad=0.2, columnspacing=0.8)
title(axs[1], "b", f"External check: Spearman ρ = {rs:.2f} (p = {ps:.2g})")
stat("fig03", "spearman_I_homicide", rs); stat("fig03", "p_value", ps)
fig.tight_layout(); save_fig(fig, "fig03_parameters_validation")

# ---------------- Fig. 4: learning curves ----------------
regs = CFG["validation"]["regions"]
fig, axs = plt.subplots(3, 2, figsize=(6.6, 7.2), sharex=True); axs = axs.ravel()
for k, r in enumerate(regs):
    for g in CFG["training"]["seeds"]:
        f = RES / "training" / r / f"curve_dl_g{g}.csv"
        if f.exists():
            c = pd.read_csv(f); axs[k].plot(c.epoch, c.J_validation, color=COLORS["DL"], alpha=0.4 + 0.2 * g, lw=1,
                                             label=f"seed {g}")
    title(axs[k], "abcdef"[k], f"Held-out: {r}"); axs[k].set_xlabel("Epoch") if k >= 4 else None
    axs[k].set_ylabel("Mean cost J (held-out)") if k % 2 == 0 else None
axs[0].legend(fontsize=7); fig.tight_layout(); save_fig(fig, "fig04_learning_curves")

pd.DataFrame(STATS).to_csv(FIG / "figure_numbers.csv", index=False)
summary("Step 5: figures", [f"{len(list(FIG.glob('*.png')))} figures PNG ({DPI} dpi) + PDF in {FIG}",
                             f"{len(STATS)} numbers in figure_numbers.csv"])
