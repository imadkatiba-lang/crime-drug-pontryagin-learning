"""Step 1a. Country-year panel of UNODC drug indicators.

Inputs (data/raw): UN-CTS prison file (persons held, by selected crime), UN-CTS access and
functioning of justice file (persons arrested), World Drug Report 2026 statistical annex,
table 1.2 (past-year prevalence of drug use in the general population, national data),
and the World Bank population series (data/world_bank/SP.POP.TOTL.csv).
Output: data/unodc_panel/global_panel.csv with, for each country and year, the share of
prisoners held for drug offences, persons arrested for drug possession per 100,000 and the
past-year prevalence of each drug (percent of the population aged 15-64).
"""
import numpy as np, pandas as pd
from common import PROJECT, RAW, WB, summary

OUT = PROJECT / "data" / "unodc_panel"
OUT.mkdir(parents=True, exist_ok=True)


def wide_to_long(path):
    """UNODC Data Portal csv (one column per year) to long format."""
    d = pd.read_csv(path, encoding="utf-8-sig")
    years = [c for c in d.columns if c.isdigit()]
    d = d.melt(id_vars=[c for c in d.columns if c not in years], value_vars=years, var_name="Year", value_name="VALUE")
    return d.dropna(subset=["VALUE"]).assign(Year=lambda x: x.Year.astype(int))


def pick(d, name, key, **filters):
    m = np.ones(len(d), bool)
    for k, v in filters.items():
        m &= (d[k] == v).values
    s = d[m].groupby([key, "Year"])["VALUE"].first(); s.name = name
    return s


# Prisons: persons held, total and for drug possession or trafficking
p = wide_to_long(RAW / "unodc_prison-held_Coun.csv")
p = p[(p.Sex == "Total") & (p.Age == "Total")]
p = p.rename(columns={p.columns[0]: "Country"})
prison = pd.concat([pick(p, "prison_held", "Country", Indicator="Persons held", Breakdown="Total"),
                    pick(p, "held_drug_possession", "Country", Indicator="Persons held", Breakdown="by selected crime",
                         Category="Drug possession"),
                    pick(p, "held_drug_trafficking", "Country", Indicator="Persons held", Breakdown="by selected crime",
                         Category="Drug trafficking")], axis=1).reset_index()

# Criminal justice: persons arrested for drug possession
j = pd.read_excel(RAW / "unodc_cts_access_and_functioning_of_justice.xlsx", header=2)
j = j[(j["Unit of measurement"] == "Counts") & (j.Sex == "Total") & (j.Age == "Total")]
arrests = pick(j, "arrested_drug_possession", "Iso3_code", Indicator="Persons arrested/cautioned/suspected",
               Dimension="by selected crime", Category="Drug possession").reset_index()

# Country names to ISO3 codes, taken from the UN-CTS files themselves
iso = pd.concat([pd.read_excel(RAW / f, header=2)[["Country", "Iso3_code"]] for f in
                 ["unodc_cts_access_and_functioning_of_justice.xlsx", "unodc_cts_violent_and_sexual_crime.xlsx"]])
name2iso = iso.drop_duplicates("Country").set_index("Country")["Iso3_code"].to_dict()
prison["Iso3_code"] = prison.Country.map(name2iso)
prison = prison.dropna(subset=["Iso3_code"]).drop(columns="Country")

# World Drug Report 2026, table 1.2: past-year prevalence, general population
book = pd.ExcelFile(RAW / "wdr2026" / "1.2_prevalence_national.xlsx"); rows = []
for sheet in book.sheet_names:
    d = book.parse(sheet, header=2).iloc[:, 1:]; d.columns = [str(c).strip() for c in d.columns]
    if "Country/Territory" not in d:
        continue
    if "Best" not in d and "Total" in d:
        d["Best"] = d["Total"]
    if "Best" not in d:
        continue
    d["Country/Territory"] = d["Country/Territory"].ffill()
    d = d[pd.to_numeric(d["Best"], errors="coerce").notna() & pd.to_numeric(d["Year"], errors="coerce").notna()]
    rows.append(pd.DataFrame({"Country": d["Country/Territory"], "Year": d["Year"].astype(int),
                              "drug": sheet.strip().lower(), "prevalence_pct": d["Best"].astype(float)}))
prev = pd.concat(rows); prev["Iso3_code"] = prev.Country.map(name2iso)
prev = (prev.dropna(subset=["Iso3_code"]).groupby(["Iso3_code", "Year", "drug"])["prevalence_pct"].mean()
        .unstack("drug").rename(columns=lambda c: c.replace(" ", "_") + "_prev").reset_index())

# Merge and normalise by population
panel = prison.merge(arrests, on=["Iso3_code", "Year"], how="outer").merge(prev, on=["Iso3_code", "Year"], how="outer")
pop = pd.read_csv(WB / "SP.POP.TOTL.csv").rename(columns={"iso3": "Iso3_code", "year": "Year", "value": "population"})
panel = panel.merge(pop[["Iso3_code", "Year", "population"]], on=["Iso3_code", "Year"], how="left")
panel["arrested_drug_possession_per100k"] = panel.arrested_drug_possession / panel.population * 1e5
drug_held = panel.held_drug_possession.fillna(0) + panel.held_drug_trafficking.fillna(0)
panel["held_drug_share"] = drug_held.replace(0, np.nan) / panel.prison_held
panel = panel[panel.Iso3_code.str.len() == 3].sort_values(["Iso3_code", "Year"])
panel.to_csv(OUT / "global_panel.csv", index=False)

summary("UNODC panel", [f"{len(panel)} country-years, {panel.Iso3_code.nunique()} countries",
                        f"drug share of prisoners: {panel.held_drug_share.notna().sum()} values",
                        f"cannabis prevalence: {panel.cannabis_prev.notna().sum()} values",
                        f"drug possession arrests: {panel.arrested_drug_possession_per100k.notna().sum()} values"])
