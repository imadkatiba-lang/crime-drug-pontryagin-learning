"""Paths, configuration and helpers shared by all pipeline steps.

All tunable settings are read from ``config.json`` at the repository root.
"""
import json, sys, time
from pathlib import Path
import numpy as np

PIPE = Path(__file__).resolve().parent
PROJECT = PIPE.parent
sys.path.insert(0, str(PIPE))

CFG = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
RAW = PROJECT / "data" / "raw"
WB = PROJECT / "data" / "world_bank"
PANEL = PROJECT / "data" / "panel"
RES = PROJECT / "results"
FIG = PROJECT / "figures"
for d in (RAW, WB, PANEL, RES, FIG, RES / "calibration", RES / "training", RES / "evaluation"):
    d.mkdir(parents=True, exist_ok=True)

KEYS = ["a1", "a2", "th", "beta", "gam", "lam", "d1", "d2"]


def log_msg(msg, logfile=None):
    """Print a time-stamped message and append it to a log file."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile is not None:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def summary(title, lines):
    """Print a final summary block."""
    print("\n" + "=" * 70 + f"\n SUMMARY: {title}\n" + "=" * 70)
    for l in lines:
        print(" " + l)
    print("=" * 70, flush=True)


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() and CFG["training"]["gpu"] else "cpu")


def bootstrap_ic(v, n=2000, seed=0, q=(2.5, 97.5)):
    """Bootstrap 95% confidence interval of the mean (resampling countries)."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(v, (n, len(v))).mean(1)
    return tuple(np.percentile(m, q))
