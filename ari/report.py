"""
report.py - one-page HTML readiness report for a single athlete / subject.

The page is self-contained: no images, no fonts and no scripts are loaded from the web,
so it opens anywhere, also with no network. The zone bar is drawn as inline SVG.

    make_report("Subject08", features_rest, features_task, z, zone, quality) -> reports/Subject08.html
"""
from pathlib import Path

from ari.calibration import MODE_A_LOW, MODE_A_HIGH

# Mode A cannot tell whether a level is optimal (no performance data), so the labels are neutral.
ZONE_TEXT = {"below": "Low arousal vs. your baseline", "in": "Moderate arousal vs. your baseline",
             "above": "High arousal vs. your baseline"}
ZONE_COLOR = {"below": "#3D6FB6", "in": "#1F8F83", "above": "#F26B3A"}
ZONE_BAND = {"below": "low", "in": "moderate", "above": "high"}

# One plain sentence per zone. It reads the number, it does not give advice, and it does not
# say the level is good or bad: mode A has no performance data, so it cannot know.
ZONE_READING = {
    "below": "Arousal before performance was lower than this person's own resting average.",
    "in": "Arousal before performance was moderately above this person's own resting average.",
    "above": "Arousal before performance was far above this person's own resting average.",
}

# For each measure: the label, what it measures, which direction means more arousal or effort,
# and a caution where this project found the measure to be unstable.
MEASURES = [
    ("beta_alpha", "Beta / alpha",
     "Alpha power falls with mental effort and beta power rises with alertness, so the ratio "
     "rises when the athlete is more aroused.",
     "A higher value means more arousal.", None),
    ("engagement", "Engagement  \u03b2/(\u03b1+\u03b8)",
     "Pope, Bogart and Bartolome (1995) built this index at NASA to follow how engaged a pilot "
     "is in a task.",
     "A higher value means more engagement in the task.", None),
    ("faa", "Frontal alpha asymmetry",
     "Alpha power at F4 minus alpha power at F3, in log units. It has been linked to approach "
     "and withdrawal motivation (Coan & Allen, 2004).",
     "Only the change matters; the value on its own has no scale.",
     "This measure depends on the electrode reference. With an average reference instead of "
     "linked ears, the direction of the change flips in 10 of 36 participants."),
    ("fm_theta", "Frontal midline theta (log)",
     "Theta power at Fz, in log units. It is associated with focused attention (Doppelmayr, "
     "Finkenzeller and Sauseng, 2008).",
     "Only the change matters; the value on its own has no scale.",
     "The rest-to-task change in this measure is small (dz = 0.18) and depends on how the power "
     "is averaged, so read it with care."),
]

CSS = """
 :root { --ink: #1B2638; --muted: #5A6675; --line: #E3E0D8; --paper: #FFFFFF; --wash: #F7F5F0; }
 * { box-sizing: border-box; }
 body { font-family: -apple-system, "Segoe UI", Arial, sans-serif; background: var(--wash);
        color: var(--ink); margin: 0; padding: 32px 16px 56px; line-height: 1.5; }
 .sheet { max-width: 820px; margin: 0 auto; background: var(--paper); border: 1px solid var(--line);
          border-radius: 14px; padding: 32px 36px 28px; }
 .eyebrow { font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
 h1 { font-size: 30px; margin: 4px 0 20px; }
 .verdict { font-size: 27px; font-weight: 700; margin: 0; }
 .z { font-size: 16px; font-weight: 400; color: var(--muted); margin-left: 6px; }
 .reading { color: var(--muted); margin: 6px 0 4px; }
 svg { width: 100%; height: auto; display: block; margin: 8px 0 4px; }
 .marker { animation: drop .7s cubic-bezier(.2,.8,.3,1) both; }
 .band { animation: grow .6s ease-out both; transform-origin: left center; }
 @keyframes drop { from { opacity: 0; transform: translateY(-14px); } to { opacity: 1; transform: none; } }
 @keyframes grow { from { opacity: 0; transform: scaleX(.96); } to { opacity: 1; transform: none; } }
 @media (prefers-reduced-motion: reduce) { .marker, .band { animation: none; } }
 h2 { font-size: 13px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted);
      margin: 30px 0 12px; border-top: 1px solid var(--line); padding-top: 18px; }
 .card { border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
         transition: border-color .15s, box-shadow .15s; }
 .card:hover { border-color: #C9C3B4; box-shadow: 0 1px 10px rgba(27,38,56,.07); }
 .card h3 { font-size: 16px; margin: 0 0 8px; }
 .nums { display: flex; flex-wrap: wrap; gap: 22px; align-items: baseline; }
 .num { font-variant-numeric: tabular-nums; }
 .num b { font-size: 19px; font-weight: 600; }
 .num span { display: block; font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
             color: var(--muted); }
 .delta { font-weight: 600; font-variant-numeric: tabular-nums; }
 .up { color: #B4452B; } .down { color: #2B6EA8; }
 details { margin-top: 10px; }
 summary { cursor: pointer; font-size: 13px; color: #3D6FB6; width: fit-content; }
 summary:hover { text-decoration: underline; }
 details p { font-size: 14px; color: var(--muted); margin: 8px 0 0; }
 .warn { border-left: 3px solid #D6A13B; padding-left: 10px; }
 .foot { font-size: 13px; color: var(--muted); margin-top: 26px; border-top: 1px solid var(--line);
         padding-top: 14px; }
 .foot p { margin: 4px 0; }
"""


def _zone_bar_svg(z, low=MODE_A_LOW, high=MODE_A_HIGH, z_min=-2.0, z_max=4.0):
    """The three zones with a marker at the athlete's z, as inline SVG.

    The marker sits above the bar, so it never covers a zone label - the fault of the older
    matplotlib version of this bar.
    """
    w, h, pad = 820.0, 112.0, 14.0
    bar_y, bar_h = 46.0, 30.0

    def x(value):
        """z value -> pixels."""
        value = max(z_min, min(z_max, value))
        return pad + (value - z_min) / (z_max - z_min) * (w - 2 * pad)

    bands = [("below", z_min, low), ("in", low, high), ("above", high, z_max)]
    parts = []
    for i, (name, a, b) in enumerate(bands):
        parts.append(
            f'<rect class="band" style="animation-delay:{i * .07:.2f}s" x="{x(a):.1f}" y="{bar_y}" '
            f'width="{x(b) - x(a):.1f}" height="{bar_h}" fill="{ZONE_COLOR[name]}" rx="3"/>'
            f'<text x="{(x(a) + x(b)) / 2:.1f}" y="{bar_y + bar_h / 2 + 4:.0f}" text-anchor="middle" '
            f'font-size="13" fill="{"#1B2638" if name == "above" else "#FFFFFF"}">{ZONE_BAND[name]}</text>')

    mx = x(z)
    parts.append(
        f'<g class="marker"><text x="{mx:.1f}" y="18" text-anchor="middle" font-size="13" '
        f'font-weight="700" fill="#1B2638">z = {z:+.2f}</text>'
        f'<path d="M{mx - 8:.1f} 26 L{mx + 8:.1f} 26 L{mx:.1f} 40 Z" fill="#1B2638"/></g>')

    tick = int(z_min)
    while tick <= z_max:
        parts.append(
            f'<line x1="{x(tick):.1f}" y1="{bar_y + bar_h + 4}" x2="{x(tick):.1f}" '
            f'y2="{bar_y + bar_h + 9}" stroke="#9AA3AE"/>'
            f'<text x="{x(tick):.1f}" y="{bar_y + bar_h + 24}" text-anchor="middle" font-size="11" '
            f'fill="#5A6675">{tick}</text>')
        tick += 1
    parts.append(f'<text x="{w / 2:.0f}" y="{h - 2:.0f}" text-anchor="middle" font-size="11" '
                 f'fill="#5A6675">arousal before performance, against your own resting baseline '
                 f'(z, in SD)</text>')
    return f'<svg viewBox="0 0 {w:.0f} {h:.0f}" role="img" aria-label="Zone bar, z = {z:+.2f}">' \
           + "".join(parts) + "</svg>"


def _measure_cards(features_rest, features_task):
    """One card per measure: the two values, the change, and what the measure means."""
    cards = []
    for key, label, what, direction, caution in MEASURES:
        if key not in features_rest or key not in features_task:
            continue
        rest, task = features_rest[key], features_task[key]
        delta = task - rest
        arrow, cls = ("\u2191", "up") if delta > 0 else ("\u2193", "down")
        warn = f'<p class="warn">{caution}</p>' if caution else ""
        cards.append(f"""<div class="card">
 <h3>{label}</h3>
 <div class="nums">
  <div class="num"><b>{rest:.3f}</b><span>rest (baseline)</span></div>
  <div class="num"><b>{task:.3f}</b><span>before performance</span></div>
  <div class="num"><b class="delta {cls}">{arrow} {delta:+.3f}</b><span>change</span></div>
 </div>
 <details><summary>What this measure is</summary><p>{what} {direction}</p>{warn}</details>
</div>""")
    return "\n".join(cards)


def make_report(subject, features_rest, features_task, z, zone, quality=None, out_dir="reports",
                note=None):
    """Write <out_dir>/<subject>.html and return its path.

    features_rest / features_task : dicts from compute_features (beta_alpha, engagement, faa, fm_theta)
    z       : z-score of the main index vs. the rest baseline (zscore_baseline)
    zone    : 'below' / 'in' / 'above' (zone_from_z)
    quality : optional dict from preprocess (n_epochs_kept, pct_rejected)
    note    : optional line for the footer, e.g. where the recording comes from
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    iaf = features_rest.get("iaf")
    iaf_line = ""
    if iaf is not None and iaf == iaf:                 # not NaN
        iaf_line = (f"<p>Frequency bands are anchored to this person's individual alpha "
                    f"frequency, {iaf:.2f} Hz.</p>")
    q_line = ""
    if quality:
        q_line = (f"<p>Signal quality: {quality.get('n_epochs_kept', '?')} clean epochs, "
                  f"{quality.get('pct_rejected', '?')}% rejected.</p>")
    note_line = f"<p>{note}</p>" if note else ""

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Readiness report - {subject}</title>
<style>{CSS}</style></head>
<body>
<main class="sheet">
 <div class="eyebrow">Athlete Readiness Index</div>
 <h1>{subject}</h1>

 <p class="verdict" style="color:{ZONE_COLOR[zone]}">{ZONE_TEXT[zone]}<span class="z">z = {z:+.2f}</span></p>
 <p class="reading">{ZONE_READING[zone]}</p>
 {_zone_bar_svg(z)}

 <h2>The four measures</h2>
 {_measure_cards(features_rest, features_task)}

 <div class="foot">
  {q_line}
  {iaf_line}
  <p>The zone edges (z = {MODE_A_LOW:.2f} and z = {MODE_A_HIGH:.2f}) are the terciles of the
  engagement z-scores in the Zyma et al. (2019) data. Mode A has no performance data, so the
  zones say how far arousal rose against this person's own baseline, not whether that level is
  the best one for them.</p>
  {note_line}
 </div>
</main>
</body></html>"""

    path = out / f"{subject}.html"
    path.write_text(html, encoding="utf-8")
    return path
