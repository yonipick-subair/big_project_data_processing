#!/usr/bin/env python3
"""Validation 2: EEG and performance. Requires numpy, pandas, scipy, matplotlib.
Usage: python v2_performance.py --input mock_features.csv
For real data: python v2_performance.py --input features.csv --output-dir validation2_real
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu


def main():
    parser = argparse.ArgumentParser(description="Validation 2: EEG and performance")
    parser.add_argument("--input", default="mock_features.csv")
    parser.add_argument("--output-dir", default="validation2_results")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_number = 0

    def display(value):
        print(value.to_string() if isinstance(value, pd.DataFrame) else value)

    def save_plot():
        nonlocal plot_number
        plot_number += 1
        plt.savefig(output_dir / f"plot_{plot_number:02d}.png", dpi=160, bbox_inches="tight")
        plt.close()

    # Validation 2 — Performance analysis | English learning version
    # 1. Load and prepare the data
    # Change this filename when real features are ready.
    DATA_FILE = args.input
    candidates = [Path(DATA_FILE), Path("analysis") / DATA_FILE, Path("..") / DATA_FILE, Path(__file__).resolve().parent / DATA_FILE]
    data_path = next((p for p in candidates if p.is_file()), None)
    if data_path is None:
        raise FileNotFoundError(f"Cannot find {DATA_FILE}; set DATA_FILE to the correct path.")
    df = pd.read_csv(data_path)
    print("Input:", data_path)

    rest = df[df["condition"] == "rest"].set_index("Subject")
    task = df[df["condition"] == "task"].set_index("Subject")

    # Each subject must have exactly one row per condition.
    if not rest.index.is_unique or not task.index.is_unique:
        raise ValueError("Duplicate subjects within a condition.")
    if set(rest.index) != set(task.index):
        raise ValueError("Rest and task contain different subjects.")

    # Validate assumptions required by the existing analysis.
    for frame in (rest, task):
        if not np.isfinite(frame[["beta_alpha", "engagement", "faa", "fm_theta", "n_subtractions", "count_quality"]].to_numpy(dtype=float)).all():
            raise ValueError("Missing or infinite input values.")
        if (frame[["beta_alpha", "engagement"]] <= 0).any().any():
            raise ValueError("Beta/Alpha and Engagement must be positive for the log ratio.")
    if set(task["count_quality"]) != {0, 1}:
        raise ValueError("Both performance groups (0 and 1) are required.")

    # 2. Baseline correction and subject-level table
    delta_beta_alpha = np.log(task["beta_alpha"] / rest["beta_alpha"])
    delta_engagement = np.log(task["engagement"] / rest["engagement"])
    Frontal_Alpha_Asymmetry = task["faa"] - rest["faa"]
    Frontal_Midline_Theta = task["fm_theta"] - rest["fm_theta"]

    results = pd.DataFrame({
        "delta_beta_alpha": delta_beta_alpha,
        "delta_engagement": delta_engagement,
        "Frontal_Alpha_Asymmetry": Frontal_Alpha_Asymmetry,
        "Frontal_Midline_Theta": Frontal_Midline_Theta,
        "n_subtractions": task["n_subtractions"],
        "count_quality": task["count_quality"]
    })

    display(results.head())

    print("Table shape:", results.shape)
    print("Missing values:")
    print(results.isna().sum())

    if not np.isfinite(results.to_numpy(dtype=float)).all():
        raise ValueError("Missing or infinite values in results; check the input data.")

    if (results.drop(columns="count_quality").nunique() < 2).any():
        raise ValueError("A predictor or outcome is constant; review the data.")

    # 3. Exploratory scatter plot
    plt.scatter(results["delta_beta_alpha"],results["n_subtractions"])
    plt.xlabel("delta_beta_alpha")
    plt.ylabel("n_subtractions")
    save_plot()

    # 4. Spearman correlation and permutation test
    def permutation_test(x, y):
        rho, _ = spearmanr(x, y)

        rng = np.random.default_rng(42)
        shuffled_correlations = []

        for i in range(5000):
            shuffled = rng.permutation(y)

            rho_shuffled, _ = spearmanr(x, shuffled)

            shuffled_correlations.append(rho_shuffled)

        shuffled_correlations = np.array(shuffled_correlations)

        extreme = np.abs(shuffled_correlations) >= np.abs(rho)

        count = extreme.sum()

        p_permutation = (count + 1) / (len(extreme) + 1)

        return rho, p_permutation, shuffled_correlations

    metrics = [
        "delta_beta_alpha",
        "delta_engagement",
        "Frontal_Alpha_Asymmetry",
        "Frontal_Midline_Theta"
    ]
    statistical_results = []
    permutation_distributions = {}

    for metric in metrics:
        rho, p, shuffled_correlations = permutation_test(
            results[metric],
            results["n_subtractions"]
        )

        statistical_results.append({
            "metric": metric,
            "rho": rho,
            "p_value": p
        })
        permutation_distributions[metric] = shuffled_correlations

    stats_table = pd.DataFrame(statistical_results)
    display(stats_table)

    # 5. Permutation distributions — All metrics
    for metric in metrics:

        plot_rho = stats_table.loc[
            stats_table["metric"] == metric, "rho"
        ].iloc[0]

        plt.figure()

        plt.hist(permutation_distributions[metric], bins=40)

        plt.axvline(plot_rho, color="red")
        plt.axvline(-plot_rho, color="red")

        plt.xlabel("Spearman Rho")
        plt.ylabel("Frequency")
        plt.title(f"{metric} permutation distribution ({data_path.stem})")

        save_plot()

    # 6. Holm correction
    Holm = stats_table["p_value"].sort_values()
    multipliers = np.arange(len(Holm), 0, -1)
    New_Holm = Holm* multipliers
    New_Holm = New_Holm.cummax()
    New_Holm = New_Holm.clip(upper=1)
    print(New_Holm)
    stats_table["Holm"] = New_Holm
    display(stats_table)

    # 7. Linear and quadratic regression
    def linear_regression(x, y):
        a, b = np.polyfit(x, y, 1)
        return a, b


    def quadratic_regression(x, y):
        a, b, c = np.polyfit(x, y, 2)
        return a, b, c


    regression_results = []

    y = results["n_subtractions"]

    for metric in metrics:
        x = results[metric]

        a, b = linear_regression(x, y)
        qa, qb, qc = quadratic_regression(x, y)

        regression_results.append({
            "metric": metric,
            "slope": a,
            "intercept": b,
            "quad_a": qa,
            "quad_b": qb,
            "quad_c": qc
        })

    regression_table = pd.DataFrame(regression_results)

    display(regression_table)

    # 8. Linear and quadratic regression plots
    for metric in metrics:

        x = results[metric]
        y = results["n_subtractions"]

        row = regression_table.loc[
            regression_table["metric"] == metric
        ]

        a = row["slope"].iloc[0]
        b = row["intercept"].iloc[0]

        qa = row["quad_a"].iloc[0]
        qb = row["quad_b"].iloc[0]
        qc = row["quad_c"].iloc[0]

        x_line = np.linspace(x.min(), x.max(), 100)

        y_line = a * x_line + b
        y_quad = qa * x_line**2 + qb * x_line + qc

        plt.figure()
        plt.scatter(x, y)
        plt.plot(x_line, y_line, label="Linear regression")
        plt.plot(x_line, y_quad, label="Quadratic regression")

        plt.xlabel(metric)
        plt.ylabel("n_subtractions")
        plt.title(metric)
        plt.legend()

        save_plot()

    # 9. Model evaluation — RSS
    for metric in metrics:

        x = results[metric]
        y = results["n_subtractions"]

        row = regression_table.loc[
            regression_table["metric"] == metric
        ]

        a = row["slope"].iloc[0]
        b = row["intercept"].iloc[0]

        qa = row["quad_a"].iloc[0]
        qb = row["quad_b"].iloc[0]
        qc = row["quad_c"].iloc[0]

        # Predicted performance
        y_pred_linear = a * x + b
        y_pred_quad = qa * x**2 + qb * x + qc

        # Residuals
        residuals_linear = y - y_pred_linear
        residuals_quad = y - y_pred_quad

        # RSS
        rss_linear = np.sum(residuals_linear**2)
        rss_quad = np.sum(residuals_quad**2)

        # Save RSS in the existing table
        regression_table.loc[
            regression_table["metric"] == metric, "rss_linear"
        ] = rss_linear

        regression_table.loc[
            regression_table["metric"] == metric, "rss_quad"
        ] = rss_quad

    display(regression_table)

    # 10. Model comparison — AIC
    def calculate_aic(rss, n, k):
        aic = n * np.log(rss / n) + 2 * k
        return aic


    n = len(results)

    for metric in metrics:

        row = regression_table.loc[
            regression_table["metric"] == metric
        ]

        rss_linear = row["rss_linear"].iloc[0]
        rss_quad = row["rss_quad"].iloc[0]

        aic_linear = calculate_aic(rss_linear, n, 2)
        aic_quad = calculate_aic(rss_quad, n, 3)

        regression_table.loc[
            regression_table["metric"] == metric, "aic_linear"
        ] = aic_linear

        regression_table.loc[
            regression_table["metric"] == metric, "aic_quad"
        ] = aic_quad
    regression_table["delta_aic"] = regression_table["aic_linear"] - regression_table["aic_quad"]

    display(regression_table)

    # 11. Leave-One-Out Cross-Validation
    def leave_one_out(x, y, degree):

        squared_errors = []

        for i in range(len(x)):

            x_train = np.delete(x, i)
            y_train = np.delete(y, i)

            x_test = x[i]
            y_test = y[i]

            coefficients = np.polyfit(x_train, y_train, degree)

            y_pred = np.polyval(coefficients, x_test)

            error = y_test - y_pred

            squared_errors.append(error**2)

        mse = np.mean(squared_errors)

        return mse


    y = results["n_subtractions"].to_numpy()

    for metric in metrics:

        x = results[metric].to_numpy()

        loo_linear = leave_one_out(x, y, 1)
        loo_quad = leave_one_out(x, y, 2)

        regression_table.loc[
            regression_table["metric"] == metric, "loo_linear"
        ] = loo_linear

        regression_table.loc[
            regression_table["metric"] == metric, "loo_quad"
        ] = loo_quad

    display(regression_table)

    # 12. Quadratic vertex analysis
    for metric in metrics:

        x = results[metric]

        row = regression_table.loc[
            regression_table["metric"] == metric
        ]

        qa = row["quad_a"].iloc[0]
        qb = row["quad_b"].iloc[0]

        vertex = -qb / (2 * qa) if qa != 0 else np.nan

        inside_range = x.min() <= vertex <= x.max()

        regression_table.loc[
            regression_table["metric"] == metric, "vertex"
        ] = vertex

        regression_table.loc[
            regression_table["metric"] == metric, "inside_range"
        ] = inside_range

    display(regression_table)

    # 13. Absolute vs. relative EEG measures
    task_only = task[[
        "beta_alpha",
        "engagement",
        "faa",
        "fm_theta",
        "n_subtractions"
    ]].copy()

    display(task_only)

    # 13.1 Repeat Spearman and Holm
    task_metrics = [
        "beta_alpha",
        "engagement",
        "faa",
        "fm_theta"
    ]

    task_statistical_results = []

    for metric in task_metrics:

        x = task_only[metric]
        y = task_only["n_subtractions"]

        rho, p, shuffled_correlations = permutation_test(x, y)

        task_statistical_results.append({
            "metric": metric,
            "rho": rho,
            "p_value": p
        })

    task_stats_table = pd.DataFrame(task_statistical_results)

    display(task_stats_table)

    task_Holm = task_stats_table["p_value"].sort_values()

    multipliers = np.arange(len(task_Holm), 0, -1)

    task_Holm = task_Holm * multipliers

    task_Holm = task_Holm.cummax()

    task_Holm = task_Holm.clip(upper=1)

    task_stats_table["Holm"] = task_Holm

    display(task_stats_table)

    # 13.2 Repeat regression and model evaluation
    task_regression_results = []

    y = task_only["n_subtractions"]

    for metric in task_metrics:

        x = task_only[metric]

        a, b = linear_regression(x, y)

        qa, qb, qc = quadratic_regression(x, y)

        task_regression_results.append({
            "metric": metric,
            "slope": a,
            "intercept": b,
            "quad_a": qa,
            "quad_b": qb,
            "quad_c": qc
        })

    task_regression_table = pd.DataFrame(task_regression_results)

    display(task_regression_table)

    y = task_only["n_subtractions"]

    for metric in task_metrics:

        x = task_only[metric]

        row = task_regression_table.loc[
            task_regression_table["metric"] == metric
        ]

        a = row["slope"].iloc[0]
        b = row["intercept"].iloc[0]

        qa = row["quad_a"].iloc[0]
        qb = row["quad_b"].iloc[0]
        qc = row["quad_c"].iloc[0]

        y_pred_linear = a * x + b
        y_pred_quad = qa * x**2 + qb * x + qc

        residuals_linear = y - y_pred_linear
        residuals_quad = y - y_pred_quad

        rss_linear = np.sum(residuals_linear**2)
        rss_quad = np.sum(residuals_quad**2)

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "rss_linear"
        ] = rss_linear

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "rss_quad"
        ] = rss_quad

    display(task_regression_table)

    n = len(task_only)

    for metric in task_metrics:

        row = task_regression_table.loc[
            task_regression_table["metric"] == metric
        ]

        rss_linear = row["rss_linear"].iloc[0]
        rss_quad = row["rss_quad"].iloc[0]

        aic_linear = calculate_aic(rss_linear, n, 2)
        aic_quad = calculate_aic(rss_quad, n, 3)

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "aic_linear"
        ] = aic_linear

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "aic_quad"
        ] = aic_quad

    task_regression_table["delta_aic"] = (
        task_regression_table["aic_linear"] -
        task_regression_table["aic_quad"]
    )

    display(task_regression_table)

    y = task_only["n_subtractions"].to_numpy()

    for metric in task_metrics:

        x = task_only[metric].to_numpy()

        loo_linear = leave_one_out(x, y, 1)
        loo_quad = leave_one_out(x, y, 2)

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "loo_linear"
        ] = loo_linear

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "loo_quad"
        ] = loo_quad

    display(task_regression_table)

    for metric in task_metrics:

        x = task_only[metric]

        row = task_regression_table.loc[
            task_regression_table["metric"] == metric
        ]

        qa = row["quad_a"].iloc[0]
        qb = row["quad_b"].iloc[0]

        vertex = -qb / (2 * qa) if qa != 0 else np.nan

        inside_range = x.min() <= vertex <= x.max()

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "vertex"
        ] = vertex

        task_regression_table.loc[
            task_regression_table["metric"] == metric, "inside_range"
        ] = inside_range

    display(task_regression_table)

    # 14. Mann–Whitney U test
    mann_whitney_results = []

    for metric in metrics:

        good = results.loc[
            results["count_quality"] == 1, metric
        ]

        poor = results.loc[
            results["count_quality"] == 0, metric
        ]

        u, p = mannwhitneyu(good, poor, alternative="two-sided")

        effect_size = (2 * u) / (len(good) * len(poor)) - 1

        mann_whitney_results.append({
            "metric": metric,
            "U": u,
            "p_value": p,
            "effect_size": effect_size
        })

    mann_whitney_table = pd.DataFrame(mann_whitney_results)

    display(mann_whitney_table)

    mann_Holm = mann_whitney_table["p_value"].sort_values()

    multipliers = np.arange(len(mann_Holm), 0, -1)

    mann_Holm = mann_Holm * multipliers

    mann_Holm = mann_Holm.cummax()

    mann_Holm = mann_Holm.clip(upper=1)

    mann_whitney_table["Holm"] = mann_Holm

    display(mann_whitney_table)

    # 15. Sensitivity analysis
    sensitivity_results = results.drop(
        index=["Subject10", "Subject21"]
    )

    sensitivity_task = task_only.drop(
        index=["Subject10", "Subject21"]
    )

    print(len(results))
    print(len(sensitivity_results))
    print(len(sensitivity_task))

    # 15.1 Repeat correlations
    def sensitivity_spearman(data, metric_names):

        statistical_results = []

        for metric in metric_names:

            x = data[metric]
            y = data["n_subtractions"]

            rho, p, shuffled_correlations = permutation_test(x, y)

            statistical_results.append({
                "metric": metric,
                "rho": rho,
                "p_value": p
            })

        table = pd.DataFrame(statistical_results)

        holm = table["p_value"].sort_values()
        multipliers = np.arange(len(holm), 0, -1)

        holm = holm * multipliers
        holm = holm.cummax()
        holm = holm.clip(upper=1)

        table["Holm"] = holm

        return table

    sensitivity_stats = sensitivity_spearman(
        sensitivity_results, metrics
    )

    sensitivity_task_stats = sensitivity_spearman(
        sensitivity_task, task_metrics
    )

    display(sensitivity_stats)
    display(sensitivity_task_stats)

    # 15.2 Repeat model comparisons
    def sensitivity_regression(data, metric_names):

        regression_results = []

        y = data["n_subtractions"].to_numpy()
        n = len(data)

        for metric in metric_names:

            x = data[metric].to_numpy()

            a, b = linear_regression(x, y)
            qa, qb, qc = quadratic_regression(x, y)

            y_pred_linear = a * x + b
            y_pred_quad = qa * x**2 + qb * x + qc

            rss_linear = np.sum((y - y_pred_linear)**2)
            rss_quad = np.sum((y - y_pred_quad)**2)

            aic_linear = calculate_aic(rss_linear, n, 2)
            aic_quad = calculate_aic(rss_quad, n, 3)

            loo_linear = leave_one_out(x, y, 1)
            loo_quad = leave_one_out(x, y, 2)

            vertex = -qb / (2 * qa) if qa != 0 else np.nan
            inside_range = x.min() <= vertex <= x.max()

            regression_results.append({
                "metric": metric,
                "slope": a,
                "intercept": b,
                "quad_a": qa,
                "quad_b": qb,
                "quad_c": qc,
                "rss_linear": rss_linear,
                "rss_quad": rss_quad,
                "aic_linear": aic_linear,
                "aic_quad": aic_quad,
                "delta_aic": aic_linear - aic_quad,
                "loo_linear": loo_linear,
                "loo_quad": loo_quad,
                "vertex": vertex,
                "inside_range": inside_range
            })

        table = pd.DataFrame(regression_results)

        return table

    sensitivity_regression_table = sensitivity_regression(
        sensitivity_results, metrics
    )

    sensitivity_task_regression_table = sensitivity_regression(
        sensitivity_task, task_metrics
    )

    display(sensitivity_regression_table)
    display(sensitivity_task_regression_table)

    # 15.3 Repeat Mann–Whitney and Holm
    sensitivity_mann_results = []

    for metric in metrics:

        good = sensitivity_results.loc[
            sensitivity_results["count_quality"] == 1, metric
        ]

        poor = sensitivity_results.loc[
            sensitivity_results["count_quality"] == 0, metric
        ]

        u, p = mannwhitneyu(good, poor, alternative="two-sided")

        effect_size = (2 * u) / (len(good) * len(poor)) - 1

        sensitivity_mann_results.append({
            "metric": metric,
            "U": u,
            "p_value": p,
            "effect_size": effect_size
        })

    sensitivity_mann_table = pd.DataFrame(sensitivity_mann_results)

    display(sensitivity_mann_table)

    holm = sensitivity_mann_table["p_value"].sort_values()

    multipliers = np.arange(len(holm), 0, -1)

    holm = holm * multipliers
    holm = holm.cummax()
    holm = holm.clip(upper=1)

    sensitivity_mann_table["Holm"] = holm

    display(sensitivity_mann_table)

    # 15.4 Compare correlations
    sensitivity_comparison = stats_table.merge(
        sensitivity_stats,
        on="metric",
        suffixes=(f"_{len(results)}", f"_{len(sensitivity_results)}")
    )

    display(sensitivity_comparison)

    sensitivity_task_comparison = task_stats_table.merge(
        sensitivity_task_stats,
        on="metric",
        suffixes=(f"_{len(task_only)}", f"_{len(sensitivity_task)}")
    )

    display(sensitivity_task_comparison)

    # 16. Summary of results
    summary_relative = stats_table.merge(
        regression_table,
        on="metric"
    )

    summary_absolute = task_stats_table.merge(
        task_regression_table,
        on="metric"
    )

    summary_relative["condition"] = "With baseline"
    summary_absolute["condition"] = "Without baseline"

    summary_table = pd.concat(
        [summary_relative, summary_absolute],
        ignore_index=True
    )

    summary_table = summary_table[[
        "metric",
        "condition",
        "rho",
        "p_value",
        "Holm",
        "aic_linear",
        "aic_quad",
        "loo_linear",
        "loo_quad"
    ]]

    display(summary_table)

    tables = {
        "summary": summary_table,
        "relative_correlations": stats_table,
        "absolute_correlations": task_stats_table,
        "relative_regression": regression_table,
        "absolute_regression": task_regression_table,
        "mann_whitney": mann_whitney_table,
        "sensitivity_relative_correlations": sensitivity_comparison,
        "sensitivity_absolute_correlations": sensitivity_task_comparison,
        "sensitivity_relative_regression": sensitivity_regression_table,
        "sensitivity_absolute_regression": sensitivity_task_regression_table,
        "sensitivity_mann_whitney": sensitivity_mann_table,
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    print(f"Saved {len(tables)} tables and {plot_number} plots to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
