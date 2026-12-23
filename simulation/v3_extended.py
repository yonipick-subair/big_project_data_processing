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
    - two scenarios (see SHIFTS):
        centred    the sessions are spread evenly around the true optimum, as in
                   simulate_athlete. This is the best case: in real life we do not know
                   the optimum, so we cannot spread the sessions around it.
        off-centre the true optimum is halfway between the middle and the edge of the
                   arousal range that the athlete was measured in.
    - a simple guess to compare with: the mean arousal of the sessions, which does not use
      performance at all. The calibration is useful only if its error is smaller.

Result (pooled), sessions needed at noise 0.5 / 1 / 2 / 4:
    centred     5 / 6 / 8 / 16         (v3_calibration.py: 5 / 8 / 8 / 20)
    off-centre  9 / 10 / 16 / more than 20
Single seeds differ from the pooled result by at most 1 session.
Against the simple guess: in the centred scenario the guess is already good (error 0.45 with
5 sessions), and at noise 4 the calibration is no better than it from about 15 sessions. In
the off-centre scenario the guess stays wrong (error 1.25 with any number of sessions),
while the calibration keeps improving (0.24 at noise 2 and 0.40 at noise 4 with 16 sessions).

Limits: the error is calculated only for athletes where a zone was found (the failures are
reported separately); the noise is only in the performance, not in the EEG index; the true
curve is a parabola, the same shape that fit_izof fits.

Run from the repo root (1,440,000 simulated athletes, a few minutes on 4 processes):
    python simulation/v3_extended.py

Outputs:
    analysis/v3_extended_summary.csv       one row per scenario x seed x noise x sessions
    analysis/v3_extended_needed.csv        sessions needed, per scenario and seed, and pooled
    analysis/figures/v3_extended.png       centred scenario (the figure for the report)
    analysis/figures/v3_extended_guess.png calibration vs the simple guess, both scenarios
"""
import sys
from concurrent.futures import ProcessPoolExecutor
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
HALF_RANGE = 2.5                   # sessions cover +/- 2.5 around their middle (as in simulate_athlete)
SHIFTS = {"centred": 0.0, "off-centre": HALF_RANGE / 2}   # middle of the sessions minus true optimum
N_PROCESSES = 4
OUT = ROOT / "analysis"
FIG = OUT / "figures"


def simulate_shifted(rng, n_sessions, noise, shift):
    """simulate_athlete (width = 1), but the middle of the sessions is at mu + shift.

    One direction is enough: the inverted U is symmetric, so -shift gives the same errors.
    """
    mu = rng.normal(0, 1)
    middle = mu + shift
    x = rng.uniform(middle - HALF_RANGE, middle + HALF_RANGE, n_sessions)
    y = 10 - (x - mu) ** 2 + rng.normal(0, noise, n_sessions)
    return mu, x, y


def run(job):
    """One row per synthetic athlete: whether a zone was found, its error and the guess's error."""
    scenario, seed = job
    shift = SHIFTS[scenario]
    rng = np.random.default_rng(seed)
    rows = []
    for n in SESSIONS:
        for noise in NOISES:
            for _ in range(N_ATHLETES):
                if shift == 0:
                    mu, x, y = simulate_athlete(rng, n, noise)
                else:
                    mu, x, y = simulate_shifted(rng, n, noise, shift)
                res = fit_izof(x, y)
                rows.append((scenario, seed, n, noise, res is not None,
                             np.nan if res is None else abs(res["optimum"] - mu),
                             abs(x.mean() - mu)))
    return pd.DataFrame(rows, columns=["scenario", "seed", "sessions", "noise",
                                       "found", "error", "guess_error"])


def summarize(df, keys):
    """Median error and % failures for each group."""
    return df.groupby(keys).agg(
        n=("found", "size"),
        median_error=("error", "median"),
        pct_failed=("found", lambda f: 100 * (1 - f.mean())),
        median_error_guess=("guess_error", "median"),
    ).reset_index()


def needed(summary):
    """Smallest session count that meets both criteria, for each noise level (None = never)."""
    ok = summary[(summary.median_error < ERROR_OK) & (summary.pct_failed < FAIL_OK)]
    return {noise: (int(ok[ok.noise == noise].sessions.min()) if (ok.noise == noise).any() else None)
            for noise in NOISES}


def plot_guess(pooled, path):
    """Median error of the calibration (solid) and of the simple guess (dashed)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, scenario in zip(axes, SHIFTS):
        s = pooled[pooled.scenario == scenario]
        for noise in NOISES:
            p = s[s.noise == noise]
            ax.plot(p.sessions, p.median_error, marker="o", ms=3, label=f"calibration, noise {noise}")
        # the guess does not use performance, so it is the same at every noise level: mean of the 4
        g = s.groupby("sessions").median_error_guess.mean()
        ax.plot(g.index, g.values, color="black", ls="--", lw=2, label="simple guess (mean arousal)")
        ax.axhline(ERROR_OK, ls=":", c="grey")
        ax.set(xlabel="calibration sessions", ylabel="median |found - true optimum|",
               title=f"{'A' if scenario == 'centred' else 'B'}. Sessions {scenario}")
        ax.set_xticks(SESSIONS[::2])
        ax.set_ylim(0, 1.4)            # the guess is at 1.25 in the off-centre scenario
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    jobs = [(scenario, seed) for scenario in SHIFTS for seed in SEEDS]
    with ProcessPoolExecutor(N_PROCESSES) as pool:      # each job has its own seed: order does not matter
        df = pd.concat(pool.map(run, jobs), ignore_index=True)
    assert len(df) == len(jobs) * len(SESSIONS) * len(NOISES) * N_ATHLETES

    per_seed_all = summarize(df, ["scenario", "seed", "noise", "sessions"])
    pooled_all = summarize(df, ["scenario", "noise", "sessions"])
    per_seed_all.round(3).to_csv(OUT / "v3_extended_summary.csv", index=False)

    need_rows = []
    for scenario in SHIFTS:
        tables = [(s, per_seed_all[(per_seed_all.scenario == scenario) & (per_seed_all.seed == s)])
                  for s in SEEDS] + [("pooled", pooled_all[pooled_all.scenario == scenario])]
        for name, table in tables:
            need_rows.append({"scenario": scenario, "seed": name,
                              **{f"noise {k}": f"> {SESSIONS[-1]}" if v is None else v
                                 for k, v in needed(table).items()}})
    need = pd.DataFrame(need_rows)
    need.to_csv(OUT / "v3_extended_needed.csv", index=False)
    plot_guess(pooled_all, FIG / "v3_extended_guess.png")

    # the figure for the report shows the centred scenario
    per_seed = per_seed_all[per_seed_all.scenario == "centred"]
    pooled = pooled_all[pooled_all.scenario == "centred"]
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

    print(f"athletes simulated: {len(df):,} ({len(SHIFTS)} scenarios x {len(SEEDS)} seeds x "
          f"{len(SESSIONS)} session counts x {len(NOISES)} noise levels x {N_ATHLETES})")
    print("Sessions needed (median error < 0.5 and failures < 10%):")
    print(need.to_string(index=False))
    for column in ("pct_failed", "median_error", "median_error_guess"):
        print(f"\nPooled {column}:")
        print(pooled_all.pivot(index="sessions", columns=["scenario", "noise"], values=column)
              .round(2).to_string())
