"""
v3_extended.py - Validation 3 on a finer grid: how many calibration sessions
does fit_izof need to find an athlete's true optimal zone?

Same question, same simulation and same criteria as v3_calibration.py.
It uses the team's simulate_athlete and fit_izof without changing them.
What is different:
    - every number of sessions from 3 to 20 (v3_calibration.py: 3, 5, 8, 12, 20),
      so the answer can be 6 or 16 and not only a value from the coarse grid
    - 2,000 athletes per condition (v3_calibration.py: 500)
    - 5 seeds, to check that the answer is stable, plus a pooled result

Result (pooled, and the same in all 5 seeds): 5 / 6 / 8 / 16 sessions
at noise 0.5 / 1 / 2 / 4 (v3_calibration.py: 5 / 8 / 8 / 20).

Run from the repo root (720,000 simulated athletes, takes a few minutes):
    python simulation/v3_extended.py

Outputs:
    analysis/v3_extended_summary.csv       one row per seed x noise x sessions
    analysis/v3_extended_needed.csv        sessions needed, per seed and pooled
    analysis/figures/v3_extended.png       the figure for the report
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

SEEDS = [1, 2, 3, 4, 5]
SESSIONS = list(range(3, 21))      # every session count from 3 to 20
NOISES = [0.5, 1, 2, 4]            # SD of performance noise (same as v3_calibration.py)
N_ATHLETES = 2000                  # synthetic athletes per condition and seed
ERROR_OK = 0.5                     # "good enough" distance from the true optimum
FAIL_OK = 10                       # "good enough" % of athletes with no inverted U found
OUT = ROOT / "analysis"
FIG = OUT / "figures"


def run(seed):
    """One row per synthetic athlete: seed, condition, whether a zone was found, and the error."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in SESSIONS:
        for noise in NOISES:
            for _ in range(N_ATHLETES):
                mu, x, y = simulate_athlete(rng, n, noise)
                res = fit_izof(x, y)
                rows.append((seed, n, noise, res is not None,
                             np.nan if res is None else abs(res["optimum"] - mu)))
    return pd.DataFrame(rows, columns=["seed", "sessions", "noise", "found", "error"])


def summarize(df, keys):
    """Median error and % failures for each group."""
    return df.groupby(keys).agg(
        n=("found", "size"),
        median_error=("error", "median"),
        pct_failed=("found", lambda f: 100 * (1 - f.mean())),
    ).reset_index()


def needed(summary):
    """Smallest session count that meets both criteria, for each noise level (None = never)."""
    ok = summary[(summary.median_error < ERROR_OK) & (summary.pct_failed < FAIL_OK)]
    return {noise: (int(ok[ok.noise == noise].sessions.min()) if (ok.noise == noise).any() else None)
            for noise in NOISES}


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.concat([run(s) for s in SEEDS], ignore_index=True)
    assert len(df) == len(SEEDS) * len(SESSIONS) * len(NOISES) * N_ATHLETES

    per_seed = summarize(df, ["seed", "noise", "sessions"])
    pooled = summarize(df, ["noise", "sessions"])
    per_seed.round(3).to_csv(OUT / "v3_extended_summary.csv", index=False)

    need_rows = [{"seed": s, **{f"noise {k}": v for k, v in needed(per_seed[per_seed.seed == s]).items()}}
                 for s in SEEDS]
    need_rows.append({"seed": "pooled", **{f"noise {k}": v for k, v in needed(pooled).items()}})
    need = pd.DataFrame(need_rows)
    need.to_csv(OUT / "v3_extended_needed.csv", index=False)

    # figure: pooled value (line) + min-max range over the seeds (band)
    band = per_seed.groupby(["noise", "sessions"]).agg(
        e_lo=("median_error", "min"), e_hi=("median_error", "max"),
        f_lo=("pct_failed", "min"), f_hi=("pct_failed", "max")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for noise in NOISES:
        p = pooled[pooled.noise == noise]
        b = band[band.noise == noise]
        line, = axes[0].plot(p.sessions, p.median_error, marker="o", ms=3, label=f"noise {noise}")
        axes[0].fill_between(b.sessions, b.e_lo, b.e_hi, color=line.get_color(), alpha=0.2)
        axes[1].plot(p.sessions, p.pct_failed, marker="o", ms=3, color=line.get_color(), label=f"noise {noise}")
        axes[1].fill_between(b.sessions, b.f_lo, b.f_hi, color=line.get_color(), alpha=0.2)
    axes[0].axhline(ERROR_OK, ls="--", c="grey")
    axes[1].axhline(FAIL_OK, ls="--", c="grey")
    axes[0].set(xlabel="calibration sessions", ylabel="median |found - true optimum|",
                title="A. Error (line = pooled, band = range over 5 seeds)")
    axes[1].set(xlabel="calibration sessions", ylabel="% athletes with no inverted U found",
                title="B. Failures (line = pooled, band = range over 5 seeds)")
    for ax in axes:
        ax.set_xticks(SESSIONS[::2])
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "v3_extended.png", dpi=150)

    print(f"athletes simulated: {len(df):,} ({len(SEEDS)} seeds x {len(SESSIONS)} session counts x "
          f"{len(NOISES)} noise levels x {N_ATHLETES})")
    print("Sessions needed (median error < 0.5 and failures < 10%):")
    print(need.to_string(index=False))
    print("\nPooled failure % near the threshold:")
    print(pooled.pivot(index="sessions", columns="noise", values="pct_failed").round(1).to_string())
