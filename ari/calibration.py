"""
calibration.py - personal calibration of the readiness index (IZOF).

Mode A: no performance data -> compare to the athlete's own baseline (z-score).
Mode B: several sessions with performance -> fit an inverted U and find the optimal zone.
"""
import numpy as np


def zscore_baseline(task_value, rest_values):
    """Mode A: how far a task value is from the athlete's own rest values, in SDs."""
    rest_values = np.asarray(rest_values)
    return (task_value - rest_values.mean()) / rest_values.std(ddof=1)


# Mode A thresholds: terciles of the engagement z-scores in the Zyma et al. (2019) data
# (36 subjects, analysis/mode_a_z.csv). Mode A has no performance data, so these zones say
# how much arousal rose relative to the athlete's own baseline, not whether it is optimal.
MODE_A_LOW = 0.50
MODE_A_HIGH = 1.27


def zone_from_z(z, low=MODE_A_LOW, high=MODE_A_HIGH):
    """Mode A zones: 'below' / 'in' / 'above' = low / moderate / high arousal vs. own baseline."""
    return "below" if z < low else "above" if z > high else "in"


def fit_izof(index_values, performance, keep=0.9):
    """Mode B: fit performance = a*x^2 + b*x + c across sessions.

    Returns {'optimum', 'low', 'high'} or None if there is no inverted U inside the data.
    keep=0.9 -> the zone is where predicted performance is within the top 10% of its range.
    """
    x, y = np.asarray(index_values), np.asarray(performance)
    a, b, c = np.polyfit(x, y, 2)
    if a >= 0:                                  # opens upward: no inverted U
        return None
    opt = -b / (2 * a)                          # vertex of the parabola
    if not (x.min() <= opt <= x.max()):         # peak outside the observed range: can't trust it
        return None
    grid = np.linspace(x.min(), x.max(), 500)
    pred = a * grid**2 + b * grid + c
    thr = pred.max() - (1 - keep) * (pred.max() - pred.min())
    inside = grid[pred >= thr]
    return {"optimum": opt, "low": inside.min(), "high": inside.max()}
