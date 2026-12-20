# Learning feedback control from Pontryagin's principle

Code accompanying the article *Learning feedback control from Pontryagin's principle: deep and reinforcement
learning versus optimal control for a crime-drug model calibrated on 211 countries* (I. Katiba, H. Boutayeb,
H. Belmajdoub, K. Minaoui).

The pipeline calibrates a discrete-time crime-drug compartmental model (S, S^D, I, P, R) on public prison,
homicide and drug-use statistics for 211 countries, then compares six ways of choosing the treatment,
reintegration and prevention controls (u, v, w) on out-of-sample countries:

| Family | Method |
|---|---|
| Pontryagin | open-loop solution of the discrete Pontryagin conditions (pooled or country model) |
| Pontryagin | model predictive control that re-solves the Pontryagin conditions at every month |
| Pontryagin | robust open loop optimised over the posterior of the country |
| Learning | feedback policy trained through the differentiable simulator (its gradient is the Pontryagin adjoint) |
| Learning | proximal policy optimisation (PPO) with the same network and the same training countries |
| Learning | explicit feedback law extracted from the trained policy by sparse regression |

Evaluation is leave-one-region-out: a policy is never trained on the countries of the region on which it is tested.

## Repository layout

```
config.json          all settings (data years, calibration, training, evaluation, figures)
run_all.sh           runs every step in order, one log file per step in results/logs
requirements.txt     Python dependencies
src/
  model.py           crime-drug model, cost and discrete Pontryagin solver
  core.py            calibrated countries, scenario sampling, policies, PPO environment
  common.py          paths, configuration and shared helpers
  step0_download.py              World Bank and Our World in Data series
  step1a_unodc_panel.py          UNODC drug indicators per country and year
  step1_panel.py                 harmonised country-year panel and retained countries
  step2_calibration.py           country-by-country MAP calibration with multiple starts
  step2b_mcmc.py                 Bayesian calibration (adaptive Metropolis) of the case-study countries
  step2c_properties.py           reproduction numbers and sensitivity to the crime weight
  step3_training.py              differentiable policy, PPO and explicit law, per fold
  step4_naive_evaluation.py      first out-of-sample evaluation
  step4b_evaluation.py           realistic out-of-sample evaluation (plausibility filter, posterior draws)
  step4c_criteria.py             measurements for the criterion-by-criterion comparison
  step5_figures.py               Figures 1 to 4
  step6_tables.py                Tables 1 to 8 and the numbers quoted in the text
  step6b_evaluation_outputs.py   evaluation figures, Table 9 and numbers
  step6c_criteria_outputs.py     Table 10 (what each method needs and delivers)
  diagrams.py                    model diagram and workflow (editable draw.io sources)
data/
  raw/               input files (see below)
  world_bank/        written by step 0
  unodc_panel/       written by step 1a
  panel/             written by step 1
results/             calibration, posterior samples, trained policies, evaluation tables, LaTeX tables
figures/             PNG and vector PDF figures
```

## Data

All inputs are public. Files marked *manual* must be downloaded once and placed in `data/raw/` under the
names given; the others are fetched by `step0_download.py`.

| File in `data/raw/` | Source | Retrieval |
|---|---|---|
| `owid_prison-population-rate.csv` | World Prison Brief (ICPR), via Our World in Data, https://ourworldindata.org/grapher/prison-population-rate | step 0 |
| `owid_homicide-rate-unodc.csv` | UNODC intentional homicide rate, via Our World in Data, https://ourworldindata.org/grapher/homicide-rate-unodc | step 0 |
| `unodc_prison-held_Rate.csv`, `unodc_prison-held_Coun.csv` | UNODC Data Portal, https://dataunodc.un.org, dataset *Persons held* (rates and counts) | manual |
| `unodc_cts_access_and_functioning_of_justice.xlsx` | UNODC Data Portal, dataset *Access to and functioning of justice* | manual |
| `unodc_cts_violent_and_sexual_crime.xlsx` | UNODC Data Portal, dataset *Violent and sexual crime* (used for country codes) | manual |
| `wdr2026/1.2_prevalence_national.xlsx` | UNODC World Drug Report 2026, statistical annex, table 1.2, https://www.unodc.org/unodc/en/data-and-analysis/world-drug-report-2026.html | manual |
| `police_dgsn.csv` | Annual reviews of the Moroccan national police (DGSN), https://www.dgsn.gov.ma (included) | included |

The World Bank indicators listed in `config.json` (population, GDP per capita, unemployment, urbanisation, Gini,
homicide) are read from the World Development Indicators API, https://api.worldbank.org/v2, and written to
`data/world_bank/`.

## Installation

Python 3.11 or later. A CUDA GPU speeds up step 3 but is not required (set `"gpu": false` in `config.json`).

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`diagrams.py` also needs the draw.io desktop application (https://github.com/jgraph/drawio-desktop/releases),
`xvfb-run` on a headless machine, and `pdftoppm` (poppler).

## Running

```
bash run_all.sh --quick     # smoke test on a few countries, a few minutes
bash run_all.sh             # full run, 2 to 3 hours on 16 cores with a GPU
```

Each step can also be run alone from `src/`, for example `python step4b_evaluation.py`. Every step reads its
inputs from `data/` and `results/`, so it can be re-run alone once the previous steps have been run. Random seeds are fixed
in the code and in `config.json`.

## Main outputs

| Output | Content |
|---|---|
| `results/calibration/country_parameters.csv` | MAP parameters, fit and validation statistics per country |
| `results/calibration_bayes/posterior_<ISO3>.npz` | posterior samples of the twelve case-study countries |
| `results/training/<region>/` | trained policies (`dl_g*.pt`, `ppo_g*.zip`) and explicit laws for each held-out region |
| `results/evaluation_realistic/episodes.csv` | one row per scenario, condition and method (cost, regret, peak and cumulative crime, time) |
| `results/tables/` | LaTeX tables of the article and `numbers*.tex`, the numbers quoted in the text |
| `figures/` | figures of the article |

## Licence

MIT, see `LICENSE`. If you use this code, please cite the article (see `CITATION.cff`).
