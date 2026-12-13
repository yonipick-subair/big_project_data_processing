"""
report.py - one-page HTML readiness report for a single athlete / subject.
"""
import base64
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ari.calibration import MODE_A_LOW, MODE_A_HIGH

# Mode A cannot tell whether a level is optimal (no performance data), so the labels are neutral.
ZONE_TEXT = {"below": "Low arousal vs. your baseline", "in": "Moderate arousal vs. your baseline",
             "above": "High arousal vs. your baseline"}
ZONE_COLOR = {"below": "#3D6FB6", "in": "#1F8F83", "above": "#F26B3A"}


def _zone_bar_png(z, low=MODE_A_LOW, high=MODE_A_HIGH, z_min=-2.0, z_max=4.0):
    """Horizontal bar with the three zones and a marker at the athlete's z. Returns PNG bytes."""
    fig, ax = plt.subplots(figsize=(8, 1.6))
    ax.axvspan(z_min, low, color=ZONE_COLOR["below"], alpha=0.85)
    ax.axvspan(low, high, color=ZONE_COLOR["in"], alpha=0.85)
    ax.axvspan(high, z_max, color=ZONE_COLOR["above"], alpha=0.85)
    zc = max(z_min, min(z_max, z))
    ax.plot([zc], [1.18], marker="v", markersize=16, color="black", transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text((z_min + low) / 2, 0.5, "low", ha="center", va="center", color="white", fontsize=11, transform=ax.get_xaxis_transform())
    ax.text((low + high) / 2, 0.5, "moderate", ha="center", va="center", color="white", fontsize=11, transform=ax.get_xaxis_transform())
    ax.text((high + z_max) / 2, 0.5, "high", ha="center", va="center", color="black", fontsize=11, transform=ax.get_xaxis_transform())
    ax.set_xlim(z_min, z_max)
    ax.set_yticks([])
    ax.set_xlabel("arousal vs. your own baseline (z)")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def make_report(subject, features_rest, features_task, z, zone, quality=None, out_dir="reports"):
    """Write reports/<subject>.html and return its path.

    features_rest / features_task : dicts from compute_features (beta_alpha, engagement, faa, fm_theta)
    z     : z-score of the main index vs. rest baseline (zscore_baseline)
    zone  : 'below' / 'in' / 'above' (zone_from_z)
    quality : optional dict from preprocess (n_epochs_kept, pct_rejected)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = base64.b64encode(_zone_bar_png(z)).decode("ascii")

    names = {"beta_alpha": "Beta / alpha", "engagement": "Engagement  β/(α+θ)",
             "faa": "Frontal alpha asymmetry", "fm_theta": "Frontal midline theta (log)"}
    rows = "".join(
        f"<tr><td>{label}</td><td>{features_rest[k]:.3f}</td><td>{features_task[k]:.3f}</td></tr>"
        for k, label in names.items() if k in features_rest and k in features_task
    )
    q = ""
    if quality:
        q = (f"<p class='q'>Signal quality: {quality.get('n_epochs_kept', '?')} clean epochs, "
             f"{quality.get('pct_rejected', '?')}% rejected.</p>")

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Readiness report - {subject}</title>
<style>
 body {{ font-family: Arial, sans-serif; max-width: 760px; margin: 40px auto; color: #1B2638; }}
 h1 {{ font-size: 26px; margin-bottom: 4px; }}
 .zone {{ font-size: 22px; font-weight: bold; color: {ZONE_COLOR[zone]}; margin: 8px 0 16px; }}
 table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
 th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #ddd; }}
 th {{ background: #F4F1EA; }}
 .q {{ color: #555; font-size: 14px; }}
</style></head><body>
<h1>Athlete Readiness Index - {subject}</h1>
<div class="zone">{ZONE_TEXT[zone]} (z = {z:+.2f})</div>
<img src="data:image/png;base64,{img}" style="width:100%">
<table><tr><th>Measure</th><th>Rest (baseline)</th><th>Before performance</th></tr>{rows}</table>
{q}
</body></html>"""
    path = out / f"{subject}.html"
    path.write_text(html, encoding="utf-8")
    return path
