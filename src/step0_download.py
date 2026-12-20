"""Step 0. Download the public input data (re-runnable: existing files are kept).

World Bank World Development Indicators (API v2), 8 indicators, all countries, 2000-2024 -> data/world_bank/<code>.csv
Our World in Data series (World Prison Brief prison rate, UNODC homicide rate)            -> data/raw/owid_*.csv
UNODC Data Portal files (UN-CTS) and the World Drug Report 2026 annex are downloaded manually into data/raw
(see README). Output: results/step0_inventory.json
"""
import json, time
import pandas as pd, requests
from common import CFG, RAW, WB, RES, summary

HEADERS = {"User-Agent": "research-client/1.0"}
OWID = {
    "owid_homicide-rate-unodc.csv": "https://ourworldindata.org/grapher/homicide-rate-unodc.csv",
    "owid_prison-population-rate.csv": "https://ourworldindata.org/grapher/prison-population-rate.csv",
}


def get(url, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=120, **kw); r.raise_for_status(); return r
        except Exception as e:
            print(f"   attempt {attempt + 1}/4 failed: {e}"); time.sleep(3 * 2 ** attempt)
    raise RuntimeError(url)


def world_bank(code):
    out_path = WB / f"{code}.csv"
    if out_path.exists():
        return pd.read_csv(out_path)
    a0, a1 = CFG["data"]["years"]
    url = f"https://api.worldbank.org/v2/country/all/indicator/{code}"
    js = get(url, params=dict(format="json", per_page=20000, date=f"{a0}:{a1}")).json()
    lines = [dict(iso3=r["countryiso3code"], country=r["country"]["value"], year=int(r["date"]), value=r["value"])
              for r in js[1] if r["countryiso3code"]]
    df = pd.DataFrame(lines).dropna(subset=["value"]); df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    inv = {}
    for item_name, url in OWID.items():
        f = RAW / item_name
        if not f.exists():
            f.write_bytes(get(url, params={"v": 1, "csvType": "full", "useColumnShortNames": "false"}).content)
        d = pd.read_csv(f); inv[item_name] = dict(rows=len(d), countries=int(d["Code"].dropna().nunique()),
                                              years=[int(d.Year.min()), int(d.Year.max())])
    for code, desc in CFG["data"]["world_bank"].items():
        d = world_bank(code)
        inv[code] = dict(description=desc, rows=len(d), countries=int(d.iso3.nunique()),
                         years=[int(d.year.min()), int(d.year.max())])
        print(f" {code:20s} {len(d):6d} rows  {d.iso3.nunique():3d} countries/aggregates")
    for f in sorted(RAW.glob("unodc_*")):
        inv[f.name] = dict(size_kb=round(f.stat().st_size / 1024))
    (RES / "step0_inventory.json").write_text(json.dumps(inv, indent=1, ensure_ascii=False), encoding="utf-8")
    summary("Step 0: data inventory", [f"{k}: {v}" for k, v in inv.items()])
