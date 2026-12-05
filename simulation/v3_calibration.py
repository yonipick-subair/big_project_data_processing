"""
v3_calibration.py - Validation 3: does the personal calibration (fit_izof) find
an athlete's true optimal zone, and how many calibration sessions does it need?

Run from the repo root:
    python simulation/v3_calibration.py

Outputs:
    analysis/v3_summary.csv              median error and % failures per condition
    analysis/figures/v3_calibration.png  the two figures for the report
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # so 'ari' and 'simulation' import from the repo root

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulation.simulate import simulate_athlete
from ari.calibration import fit_izof

SEED = 42
SESSIONS = [3, 5, 8, 12, 20]       # calibration sessions per athlete
NOISES = [0.5, 1, 2, 4]            # SD of performance noise (the inverted U spans ~4 to 10)
N_ATHLETES = 500                   # synthetic athletes per condition
ERROR_OK = 0.5                     # "good enough" distance from the true optimum
FAIL_OK = 10                       # "good enough" % of athletes with no inverted U found


def run_simulation(seed=SEED):
    """One row per synthetic athlete: condition, whether a zone was found, and the error."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in SESSIONS:
        for noise in NOISES:
            for _ in range(N_ATHLETES):
                mu, x, y = simulate_athlete(rng, n, noise)
                res = fit_izof(x, y)
                rows.append({
                    "sessions": n,
                    "noise": noise,
                    "found": res is not None,
                    "error": np.nan if res is None else abs(res["optimum"] - mu),
                })
    return pd.DataFrame(rows)


def summarize(df):
    """Median error (over athletes where a zone was found) and % failures per condition."""
    return df.groupby(["noise", "sessions"]).agg(
        median_error=("error", "median"),
        pct_failed=("found", lambda f: 100 * (1 - f.mean())),
    ).reset_index()


def plot(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for noise in NOISES:
        s = summary[summary["noise"] == noise]
        axes[0].plot(s["sessions"], s["median_error"], marker="o", label=f"noise {noise}")
        axes[1].plot(s["sessions"], s["pct_failed"], marker="o", label=f"noise {noise}")
    axes[0].axhline(ERROR_OK, ls="--", c="grey")
    axes[1].axhline(FAIL_OK, ls="--", c="grey")
    axes[0].set(xlabel="calibration sessions", ylabel="median |found - true optimum|",
                title="A. Error shrinks with more sessions")
    axes[1].set(xlabel="calibration sessions", ylabel="% athletes with no inverted U found",
                title="B. Failures drop with more sessions")
    for ax in axes:
        ax.set_xticks(SESSIONS)
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def conclusion(summary):
    """For each noise level: the fewest sessions where both criteria are met."""
    lines = []
    for noise in NOISES:
        s = summary[(summary["noise"] == noise)
                    & (summary["median_error"] < ERROR_OK)
                    & (summary["pct_failed"] < FAIL_OK)]
        need = "more than 20" if s.empty else str(int(s["sessions"].min()))
        lines.append(f"noise {noise}: {need} sessions")
    return lines


if __name__ == "__main__":
    df = run_simulation()
    summary = summarize(df)
    (ROOT / "analysis").mkdir(exist_ok=True)
    summary.round(3).to_csv(ROOT / "analysis" / "v3_summary.csv", index=False)
    plot(summary, ROOT / "analysis" / "figures" / "v3_calibration.png")

    print(summary.round(2).to_string(index=False))
    print(f"\nSessions needed for median error < {ERROR_OK} and < {FAIL_OK}% failures:")
    for line in conclusion(summary):
        print("  " + line)
