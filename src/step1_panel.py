"""Step 1. Country-year panel and quality control.

Prison rate: World Prison Brief (via Our World in Data) as the main series; UNODC "Persons held, Total" fills
missing years only when both sources agree on common years (|median log ratio| < 0.15).
Homicide rate (UNODC via OWID), share of prisoners held for drug offences (UNODC UN-CTS), World Bank covariates.
"""
import json, re, unicodedata
import numpy as np, pandas as pd
from common import CFG, RAW, WB, PANEL, RES, summary

A0, A1 = CFG["data"]["years"]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"[^a-z]", "", s)


# manual matches for UNODC country names that differ from OWID / World Bank
MANUAL = {"unitedkingdomofgreatbritainandnorthernireland": "GBR", "unitedstatesofamerica": "USA",
          "iran": "IRN", "russianfederation": "RUS", "republicofkorea": "KOR", "republicofmoldova": "MDA",
          "turkiye": "TUR", "venezuela": "VEN", "bolivia": "BOL", "unitedrepublicoftanzania": "TZA",
          "vietnam": "VNM", "laopeoplesdemocraticrepublic": "LAO", "syrianarabrepublic": "SYR",
          "democraticrepublicofthecongo": "COD", "congo": "COG", "cotedivoire": "CIV", "czechia": "CZE",
          "northmacedonia": "MKD", "stateofpalestine": "PSE", "hongkongchina": "HKG", "macaochina": "MAC",
          "kosovounderunscrres": "XKX", "kosovo": "XKX", "micronesia": "FSM", "saintkittsandnevis": "KNA",
          "saintlucia": "LCA", "saintvincentandthegrenadines": "VCT", "bruneidarussalam": "BRN",
          "caboverde": "CPV", "eswatini": "SWZ", "netherlands": "NLD", "gambia": "GMB", "bahamas": "BHS"}


def name_table(owid, wb):
    t = {norm(e): c for e, c in zip(owid.Entity, owid.Code) if isinstance(c, str) and len(c) == 3}
    t.update({norm(p): c for p, c in zip(wb.country, wb.iso3)})
    t.update(MANUAL)
    return t


def unodc_long(logfile, plaus_filter, labels):
    d = pd.read_csv(RAW / logfile, encoding="utf-8-sig")
    d = d.rename(columns={d.columns[0]: "Country/ territory"})          # the header row depends on the export
    d.columns = [c.strip() for c in d.columns]
    for k, v in plaus_filter.items():
        d = d[d[k] == v]
    n_years = [c for c in d.columns if c.isdigit()]
    d = d.melt(id_vars=["Country/ territory"], value_vars=n_years, var_name="year", value_name="v").dropna(subset=["v"])
    d["iso3"] = d["Country/ territory"].map(lambda s: labels.get(norm(s)))
    lost = sorted(d.loc[d.iso3.isna(), "Country/ territory"].unique())
    d = d.dropna(subset=["iso3"]); d["year"] = d.year.astype(int); d["v"] = pd.to_numeric(d.v, errors="coerce")
    return d.groupby(["iso3", "year"]).v.mean().rename(None), lost


if __name__ == "__main__":
    pr = pd.read_csv(RAW / "owid_prison-population-rate.csv")
    pr = pr[pr.Code.str.fullmatch(r"[A-Z]{3}", na=False)]
    hom = pd.read_csv(RAW / "owid_homicide-rate-unodc.csv")
    hom = hom[hom.Code.str.fullmatch(r"[A-Z]{3}", na=False)]
    pop = pd.read_csv(WB / "SP.POP.TOTL.csv")
    labels = name_table(pd.concat([pr[["Entity", "Code"]], hom[["Entity", "Code"]]]), pop)

    region = dict(zip(pr.Code, pr["World region according to OWID"]))
    region.update({c: r for c, r in zip(hom.Code, hom["World region according to OWID"]) if c not in region})
    country_name = dict(zip(pr.Code, pr.Entity)); country_name.update({c: e for c, e in zip(hom.Code, hom.Entity) if c not in country_name})

    owid_p = pr.set_index(["Code", "Year"])["Prison population rate"]; owid_p.index.names = ["iso3", "year"]
    un_tot, lost1 = unodc_long("unodc_prison-held_Rate.csv",
                                 {"Indicator": "Persons held", "Breakdown": "Total", "Category": "Total", "Sex": "Total"}, labels)
    un_drg, _ = unodc_long("unodc_prison-held_Rate.csv",
                           {"Indicator": "Persons held", "Category": "Acts involving controlled psycho-active substances",
                            "Sex": "Total"}, labels)

    # prison series: OWID first, UNODC when concordant
    lines, qc_merge = [], {"concordant": 0, "discordant": 0, "unodc_only": 0}
    for iso in sorted(set(owid_p.index.get_level_values(0)) | set(un_tot.index.get_level_values(0))):
        a = owid_p.get(iso, pd.Series(dtype=float)); b = un_tot.get(iso, pd.Series(dtype=float))
        a = a[(a.index >= A0) & (a.index <= A1)]; b = b[(b.index >= A0) & (b.index <= A1)]
        common = a.index.intersection(b.index)
        ok = len(a) == 0 or (len(common) >= 2 and abs(np.median(np.log(a[common] / b[common]))) < 0.15)
        if len(a) == 0: qc_merge["unodc_only"] += 1
        elif ok: qc_merge["concordant"] += 1
        else: qc_merge["discordant"] += 1
        for y in sorted(set(a.index) | (set(b.index) if ok else set())):
            src = "WPB/OWID" if y in a.index else "UNODC"
            lines.append(dict(iso3=iso, year=y, prison_rate=float(a[y] if y in a.index else b[y]), prison_source=src))
    P = pd.DataFrame(lines)

    H = hom.rename(columns={"Code": "iso3", "Year": "year", "Homicide rate per 100,000 population": "homicide_rate"})
    P = P.merge(H[["iso3", "year", "homicide_rate"]], on=["iso3", "year"], how="left")
    D = (un_drg / un_tot).rename("drug_share").reset_index()
    P = P.merge(D, on=["iso3", "year"], how="left")
    for code in CFG["data"]["world_bank"]:
        w = pd.read_csv(WB / f"{code}.csv")[["iso3", "year", "value"]].rename(columns={"value": code})
        P = P.merge(w, on=["iso3", "year"], how="left")
    # UNODC panel (World Drug Report 2026, UN-CTS): cannabis prevalence, share of prisoners held for drug offences
    fc = PANEL.parent / "unodc_panel" / "global_panel.csv"
    if fc.exists():
        G = pd.read_csv(fc).rename(columns={"Iso3_code": "iso3", "Year": "year"})
        G = G[["iso3", "year", "cannabis_prev", "held_drug_share", "arrested_drug_possession_per100k"]]
        P = P.merge(G, on=["iso3", "year"], how="left")
        P["drug_share"] = P.drug_share.fillna(P.pop("held_drug_share"))
    else:
        P["cannabis_prev"] = np.nan; P["arrested_drug_possession_per100k"] = np.nan
    P["country"] = P.iso3.map(country_name); P["region"] = P.iso3.map(region)
    P = P[P.drug_share.isna() | (P.drug_share <= 1)]
    P = P[["iso3", "country", "region", "year", "prison_rate", "prison_source", "homicide_rate", "drug_share",
           "cannabis_prev", "arrested_drug_possession_per100k"]
          + list(CFG["data"]["world_bank"])].sort_values(["iso3", "year"])
    P.to_csv(PANEL / "panel_country_year.csv", index=False)

    g = P.groupby("iso3")
    R = pd.DataFrame(dict(country=g.country.first(), region=g.region.first(), n_points=g.prison_rate.count(),
                          first_year=g.year.min(), last_year=g.year.max(),
                          prison_mean=g.prison_rate.mean(), homicide_mean=g.homicide_rate.mean(),
                          drug_share_moy=g.drug_share.mean(), cannabis_prev_mean=g.cannabis_prev.mean(), pop_2023=g["SP.POP.TOTL"].last()))
    R = R[(R.n_points >= CFG["data"]["min_points_per_country"]) & R.region.isin(CFG["validation"]["regions"])]
    R.to_csv(PANEL / "retained_countries.csv")

    qc = dict(panel_rows=len(P), panel_countries=int(P.iso3.nunique()), retained_countries=len(R),
              countries_per_region=R.region.value_counts().to_dict(), merge_prison=qc_merge,
              unmatched_unodc_names=lost1,
              fill_rate={c: round(float(P[c].notna().mean()), 3) for c in P.columns[4:]},
              morocco=P[P.iso3 == "MAR"][["year", "prison_rate", "homicide_rate"]].to_dict("records"))
    (RES / "step1_qc.json").write_text(json.dumps(qc, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    summary("Step 1: country-year panel", [f"{len(P)} country-year rows, {P.iso3.nunique()} countries",
           f"{len(R)} retained countries (>= {CFG['data']['min_points_per_country']} prison points, OWID regions)",
           f"by region: {R.region.value_counts().to_dict()}", f"prison merge: {qc_merge}",
           f"unmatched UNODC names: {len(lost1)}"])
