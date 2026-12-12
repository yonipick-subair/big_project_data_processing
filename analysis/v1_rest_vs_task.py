"""
v1_rest_vs_task.py - validation 1: do the markers respond to effort?

    python analysis/v1_rest_vs_task.py features.csv --label iaf

features.csv has one row per Subject x condition ('rest' / 'task') and one column per marker
(beta_alpha, engagement, fm_theta, faa). Markers missing from the file are skipped.

Per marker, per subject: difference = task - rest. Then
  - paired Wilcoxon signed-rank test (two-sided, no normality assumption),
  - dz = mean(difference) / SD(difference)   (0.2 small, 0.5 medium, 0.8 large),
  - % of subjects whose marker went up,
  - Holm correction over the markers present in the file.
For beta_alpha and engagement the test is repeated on ln(task / rest) (columns p_ln, dz_ln),
because a ratio is skewed and its raw difference may not be symmetric.

Saves analysis/v1_results_<label>.csv and analysis/figures/v1_<label>.png.
Limitation (decision 13): rest was recorded with eyes closed; eye state in the task is not reported.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
METRICS = ["beta_alpha", "engagement", "fm_theta", "faa"]   # order of the table and the figure
RATIO_METRICS = ["beta_alpha", "engagement"]                # positive ratios: ln(task / rest) is defined
UP_COLOR, DOWN_COLOR = "#1f77b4", "#d95f02"                 # blue = went up, orange = went down


def holm(p_values):
    """Holm correction: returns adjusted p-values in the original order.

    Sort the p-values, multiply the smallest by m, the next by m-1, and so on, keep the
    running maximum (so the adjusted values never decrease), and cap at 1.
    """
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def paired_values(df, metric):
    """Return a DataFrame indexed by Subject with columns 'rest' and 'task' for one marker."""
    wide = df.pivot(index="Subject", columns="condition", values=metric)
    missing = wide[["rest", "task"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{metric}: missing rest or task for {list(wide.index[missing])}")
    return wide[["rest", "task"]]


def summarize(diff):
    """Wilcoxon p, dz and % up for a vector of per-subject differences."""
    return {"p": wilcoxon(diff).pvalue,
            "dz": diff.mean() / diff.std(ddof=1),
            "pct_up": 100 * (diff > 0).mean()}


def run_validation(df):
    """Results table: one row per marker (raw difference), plus ln-ratio check for ratios."""
    rows = []
    for metric in [m for m in METRICS if m in df.columns]:
        values = paired_values(df, metric)
        diff = values["task"] - values["rest"]
        row = {"metric": metric, "n": len(diff), "mean_diff": diff.mean(), **summarize(diff)}
        if metric in RATIO_METRICS:
            ln_stats = summarize(np.log(values["task"] / values["rest"]))
            row.update(p_ln=ln_stats["p"], dz_ln=ln_stats["dz"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(table.columns.get_loc("p") + 1, "p_holm", holm(table["p"]))
    return table


def plot_slopes(df, table, path, label):
    """One panel per marker: a line from rest to task for every subject, plus the mean."""
    metrics = list(table["metric"])
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        values = paired_values(df, metric)
        for _, row in values.iterrows():
            color = UP_COLOR if row["task"] > row["rest"] else DOWN_COLOR
            ax.plot([0, 1], [row["rest"], row["task"]], color=color, alpha=0.45, lw=1)
        ax.plot([0, 1], [values["rest"].mean(), values["task"].mean()], color="black", lw=3)
        stats = table.set_index("metric").loc[metric]
        p_text = "<0.001" if stats["p_holm"] < 0.001 else f"{stats['p_holm']:.3f}"
        ax.set_title(f"{metric}\np_holm={p_text}, dz={stats['dz']:.2f}, "
                     f"up={stats['pct_up']:.0f}%", fontsize=10)
        ax.set_xticks([0, 1], ["rest", "task"])
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Validation 1 ({label} bands): each line is one subject; black = mean", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("features", help="features.csv (Subject, condition, markers...)")
    parser.add_argument("--label", default="iaf", help="name of this run, e.g. iaf or fixed")
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    table = run_validation(df)
    table.to_csv(HERE / f"v1_results_{args.label}.csv", index=False)
    (HERE / "figures").mkdir(exist_ok=True)
    plot_slopes(df, table, HERE / "figures" / f"v1_{args.label}.png", args.label)

    skipped = [m for m in METRICS if m not in df.columns]
    print(table.round(4).to_string(index=False))
    if skipped:
        print(f"\nnot in the file, skipped: {skipped} (Holm is over {len(table)} markers)")


if __name__ == "__main__":
    main()
