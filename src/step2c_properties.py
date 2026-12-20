"""Step 2c. Mathematical properties of the calibrated model (without control).

- Reproduction number of crime at the crime-free states E0 = (1,0,0,0,0) and E1 = (0,1,0,0,0):
  R0 = a/(lambda+beta) * (d1+d2+rho)/(d1+d2), a = a1 (E0) or a2 (E1); checked numerically against the spectral radius
  of F (I-T)^(-1) and the equivalence R0 < 1 <=> rho(T+F) < 1.
- Sufficient positivity condition and check on all uncontrolled and maximally controlled trajectories of the ensembles.
- Treatment threshold u > theta for S^D to decrease near E0.
- Sensitivity of the PMP optimum to the cost weight a_I in {1, 10, 100} with the MAP parameters of every country.
"""
import json
import numpy as np, pandas as pd
from common import RES, summary
import model
from model import simulate, pmp_solve, UMAX
import core as M


def r0(p, a):
    return a / (p["lam"] + p["beta"]) * (p["d1"] + p["d2"] + p["rho"]) / (p["d1"] + p["d2"])


def matrices(p, a):
    T = np.array([[1 - p["lam"] - p["beta"], 0, p["rho"]], [p["beta"], 1 - p["gam"], 0],
                  [p["lam"], p["gam"], 1 - p["d1"] - p["d2"] - p["rho"]]])
    F = np.zeros((3, 3)); F[0, 0] = a
    return T, F


if __name__ == "__main__":
    countries = M.Countries(); T = countries.T
    R0, R0D, gap, coh = [], [], 0.0, []
    for iso in countries.iso():
        p = countries.p_best(iso)
        for a, L in ((p["a1"], R0), (p["a2"], R0D)):
            Tm, F = matrices(p, a); ng = max(abs(np.linalg.eigvals(F @ np.linalg.inv(np.eye(3) - Tm))))
            r = r0(p, a); L.append(r); gap = max(gap, abs(ng - r))
            coh.append((max(abs(np.linalg.eigvals(Tm + F))) < 1) == (r < 1))
    R0, R0D = np.array(R0), np.array(R0D)
    pos = ((T.a1 + T.th <= 1) & (T.a2 + UMAX[0] <= 1) & (T.lam + T.beta <= 1) & (T.gam <= 1) & (T.d1 + T.d2 + T.rho <= 1))
    mn, n_ens = 1.0, 0
    for iso in countries.iso():
        for e in countries.ens[iso]:
            for c in (np.zeros(3), UMAX):
                xs, _, _ = simulate(lambda i, x, c=c: c, e, countries.x0(iso)); mn = min(mn, float(xs.min()))
            n_ens += 1
    iM = countries.iso().index("MAR"); pM = countries.p_best("MAR")
    out = dict(country=len(R0), R0_E0_median=float(np.median(R0)), R0_E0_q25=float(np.percentile(R0, 25)),
               R0_E0_q75=float(np.percentile(R0, 75)), R0_E0_share_above1=float((R0 > 1).mean()),
               R0_E1_median=float(np.median(R0D)), R0_E1_share_above1=float((R0D > 1).mean()),
               R0_E0_MAR=float(R0[iM]), R0_E1_MAR=float(R0D[iM]), formula_numeric_gap=float(gap),
               stability_consistency=float(np.mean(coh)), share_positivity_condition=float(pos.mean()),
               n_parameter_sets_tested=n_ens, min_simulated_state=mn, theta_median=float(T.th.median()),
               theta_MAR=float(pM["th"]), share_theta_above_umax=float((T.th > UMAX[0]).mean()))
    sens = []
    aI0 = model.COST["aI"]
    for aI in (1.0, 10.0, 100.0):
        model.COST["aI"] = aI
        for iso in countries.iso():
            p = countries.p_best(iso); x0 = countries.x0(iso)
            C, xs, J, *_ = pmp_solve(p, x0); xs0, _, J0 = simulate(lambda i, x: np.zeros(3), p, x0)
            sens.append(dict(aI=aI, iso3=iso, drop_I=1 - xs[:, 2].sum() / xs0[:, 2].sum(), gain=(J0 - J) / J0,
                             u=C[:, 0].mean(), v=C[:, 1].mean(), w=C[:, 2].mean(), I_final_over_I0=xs[-1, 2] / xs[0, 2]))
    model.COST["aI"] = aI0
    sens = pd.DataFrame(sens); sens.to_csv(RES / "sensitivity_aI.csv", index=False)
    for aI, G in sens.groupby("aI"):
        k = int(aI)
        out[f"sens_aI{k}_drop_I_med"] = float(G.drop_I.median()); out[f"sens_aI{k}_drop_I_q25"] = float(G.drop_I.quantile(.25))
        out[f"sens_aI{k}_drop_I_q75"] = float(G.drop_I.quantile(.75)); out[f"sens_aI{k}_gain_med"] = float(G.gain.median())
        out[f"sens_aI{k}_u"] = float(G.u.mean()); out[f"sens_aI{k}_v"] = float(G.v.mean()); out[f"sens_aI{k}_w"] = float(G.w.mean())
        out[f"sens_aI{k}_MAR_drop_I"] = float(G[G.iso3 == "MAR"].drop_I.iloc[0])
    (RES / "model_properties.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    summary("Step 2c: model properties", [f"{k}: {v:.4g}" for k, v in out.items()])
