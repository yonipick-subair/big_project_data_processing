"""
report.py - one-page HTML readiness report for a single athlete / subject.

The page is self-contained: no images, no fonts and no scripts are loaded from the web, so it
opens on any computer and in a presentation with no network. The zone bar and the target mark
are inline SVG. The small script only animates numbers that are already in the HTML, so the
page reads correctly with scripts switched off.

    make_report("Subject08", features_rest, features_task, z, zone, quality) -> reports/Subject08.html
"""
from pathlib import Path

from ari.calibration import MODE_A_LOW, MODE_A_HIGH

# Mode A cannot tell whether a level is optimal (no performance data), so the labels are neutral.
ZONE_TEXT = {"below": "Low arousal vs. your baseline", "in": "Moderate arousal vs. your baseline",
             "above": "High arousal vs. your baseline"}
ZONE_COLOR = {"below": "#5B9BE8", "in": "#2ED3B7", "above": "#FF8A4C"}
ZONE_BAND = {"below": "low", "in": "moderate", "above": "high"}

# One plain sentence per zone. It reads the number, it does not give advice, and it does not say
# the level is good or bad: mode A has no performance data, so it cannot know.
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

# A target, for precision sport: the mark an athlete is aiming at. Drawn, not loaded.
TARGET_MARK = """<svg class="target" viewBox="0 0 48 48" aria-hidden="true">
 <circle cx="24" cy="24" r="21" fill="none" stroke="currentColor" stroke-width="2" opacity=".35"/>
 <circle cx="24" cy="24" r="13" fill="none" stroke="currentColor" stroke-width="2" opacity=".6"/>
 <circle cx="24" cy="24" r="5.5" fill="currentColor"/>
 <path d="M24 1v7M24 40v7M1 24h7M40 24h7" stroke="currentColor" stroke-width="2"
       stroke-linecap="round" opacity=".5"/>
</svg>"""

CSS = """
 :root { --ink: #EAF0F7; --muted: #9AA8BC; --line: #27334A; --panel: #162033; --panel2: #1B2739;
         --page: #0E1626; }
 * { box-sizing: border-box; }
 body { font-family: -apple-system, "Segoe UI", Arial, sans-serif; color: var(--ink); margin: 0;
        padding: 36px 16px 64px; line-height: 1.55;
        background: radial-gradient(1100px 520px at 12% -8%, #1D2B45 0%, transparent 60%),
                    radial-gradient(900px 480px at 100% 0%, #15314A 0%, transparent 55%),
                    var(--page); background-attachment: fixed; }
 .sheet { max-width: 860px; margin: 0 auto; background: var(--panel);
          border: 1px solid var(--line); border-radius: 18px; padding: 30px 38px 30px;
          box-shadow: 0 24px 60px rgba(0,0,0,.42); animation: rise .5s ease-out both; }
 header { display: flex; align-items: center; gap: 16px; }
 .target { width: 42px; height: 42px; flex: none; color: var(--accent);
           animation: spark 2.8s ease-in-out .6s infinite; }
 .eyebrow { font-size: 11px; letter-spacing: .2em; text-transform: uppercase; color: var(--muted); }
 h1 { font-size: 30px; margin: 2px 0 0; letter-spacing: -.01em; }
 .rule { height: 2px; margin: 22px 0 20px; border-radius: 2px;
         background: linear-gradient(90deg, var(--accent), transparent); }
 .verdict { font-size: 28px; font-weight: 700; margin: 0; color: var(--accent); }
 .z { font-size: 15px; font-weight: 500; color: var(--muted); margin-left: 8px;
      font-variant-numeric: tabular-nums; }
 .reading { color: var(--muted); margin: 8px 0 2px; max-width: 62ch; }
 svg.bar { width: 100%; height: auto; display: block; margin: 12px 0 2px; overflow: visible; }
 .band { animation: grow .65s cubic-bezier(.2,.8,.3,1) both; transform-origin: left center; }
 .marker { animation: slide 1s cubic-bezier(.25,.9,.25,1) .25s both; }
 .pulse { animation: pulse 2.4s ease-out 1.4s infinite; transform-origin: center; }
 h2 { font-size: 11px; letter-spacing: .2em; text-transform: uppercase; color: var(--muted);
      margin: 32px 0 14px; }
 .card { background: var(--panel2); border: 1px solid var(--line); border-radius: 12px;
         padding: 15px 18px; margin-bottom: 11px; animation: rise .5s ease-out both;
         transition: border-color .18s, transform .18s; }
 .card:hover { border-color: #3A4A6A; transform: translateY(-2px); }
 .card h3 { font-size: 16px; margin: 0 0 10px; }
 .nums { display: flex; flex-wrap: wrap; gap: 26px; align-items: baseline; }
 .num b { font-size: 20px; font-weight: 650; font-variant-numeric: tabular-nums; }
 .num span { display: block; font-size: 10px; letter-spacing: .12em; text-transform: uppercase;
             color: var(--muted); margin-top: 2px; }
 .up { color: #FF9B6A; } .down { color: #6FB6FF; }
 details { margin-top: 12px; }
 summary { cursor: pointer; font-size: 13px; color: #7FC4FF; width: fit-content; }
 summary:hover { text-decoration: underline; }
 details p { font-size: 14px; color: var(--muted); margin: 9px 0 0; max-width: 66ch; }
 .warn { border-left: 2px solid #E0A33E; padding-left: 11px; }
 .foot { font-size: 13px; color: var(--muted); margin-top: 30px; border-top: 1px solid var(--line);
         padding-top: 16px; }
 .foot p { margin: 5px 0; max-width: 72ch; }
 @keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
 @keyframes grow { from { opacity: 0; transform: scaleX(.88); } to { opacity: 1; transform: none; } }
 @keyframes slide { from { opacity: 0; transform: translateX(var(--dx)); } to { opacity: 1; transform: none; } }
 @keyframes pulse { 0% { opacity: .55; r: 11; } 70%, 100% { opacity: 0; r: 19; } }
 @keyframes spark { 0%, 92%, 100% { opacity: 1; } 96% { opacity: .45; } }
 @media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
"""

SCRIPT = """
 // Count each number up from zero. The final value is already in the HTML, so a page with no
 // scripts shows the right numbers; this only animates the way there.
 (function () {
   if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
   var els = document.querySelectorAll('[data-value]');
   var t0 = null, ms = 850;
   function frame(t) {
     if (t0 === null) t0 = t;
     var k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3);
     els.forEach(function (el) {
       var v = parseFloat(el.dataset.value) * e;
       el.textContent = (el.dataset.sign === '1' && v > 0 ? '+' : '') + v.toFixed(3);
     });
     if (k < 1) requestAnimationFrame(frame);
   }
   els.forEach(function (el) { el.textContent = el.dataset.sign === '1' ? '+0.000' : '0.000'; });
   requestAnimationFrame(frame);
 })();
"""


def _zone_bar_svg(z, low=MODE_A_LOW, high=MODE_A_HIGH, z_min=-2.0, z_max=4.0):
    """The three zones with a marker at the athlete's z, as inline SVG.

    The marker sits above the bar, so it never covers a zone label, and it slides in from the
    left edge to the value.
    """
    w, h, pad = 860.0, 116.0, 16.0
    bar_y, bar_h = 48.0, 32.0

    def x(value):
        """z value -> pixels."""
        value = max(z_min, min(z_max, value))
        return pad + (value - z_min) / (z_max - z_min) * (w - 2 * pad)

    parts = []
    for i, (name, a, b) in enumerate([("below", z_min, low), ("in", low, high),
                                      ("above", high, z_max)]):
        parts.append(
            f'<g class="band" style="animation-delay:{i * .09:.2f}s">'
            f'<rect x="{x(a):.1f}" y="{bar_y}" width="{x(b) - x(a):.1f}" height="{bar_h}" '
            f'fill="{ZONE_COLOR[name]}" opacity=".85" rx="6"/>'
            f'<text x="{(x(a) + x(b)) / 2:.1f}" y="{bar_y + bar_h / 2 + 4:.0f}" '
            f'text-anchor="middle" font-size="13" font-weight="600" fill="#0E1626">'
            f'{ZONE_BAND[name]}</text></g>')

    mx = x(z)
    colour = ZONE_COLOR["below" if z < low else "above" if z > high else "in"]
    parts.append(
        f'<g class="marker" style="--dx:{pad - mx:.1f}px">'
        f'<circle class="pulse" cx="{mx:.1f}" cy="{bar_y + bar_h / 2:.0f}" r="11" fill="{colour}"/>'
        f'<text x="{mx:.1f}" y="18" text-anchor="middle" font-size="13" font-weight="700" '
        f'fill="#EAF0F7">z = {z:+.2f}</text>'
        f'<path d="M{mx - 8:.1f} 27 L{mx + 8:.1f} 27 L{mx:.1f} 41 Z" fill="{colour}"/>'
        f'<line x1="{mx:.1f}" y1="41" x2="{mx:.1f}" y2="{bar_y + bar_h:.0f}" stroke="{colour}" '
        f'stroke-width="2" opacity=".55"/></g>')

    tick = int(z_min)
    while tick <= z_max:
        parts.append(
            f'<line x1="{x(tick):.1f}" y1="{bar_y + bar_h + 5}" x2="{x(tick):.1f}" '
            f'y2="{bar_y + bar_h + 10}" stroke="#4A5976"/>'
            f'<text x="{x(tick):.1f}" y="{bar_y + bar_h + 25}" text-anchor="middle" '
            f'font-size="11" fill="#9AA8BC">{tick}</text>')
        tick += 1
    parts.append(f'<text x="{w / 2:.0f}" y="{h - 1:.0f}" text-anchor="middle" font-size="11" '
                 f'fill="#9AA8BC">arousal before performance, against your own resting baseline '
                 f'(z, in SD)</text>')
    return f'<svg class="bar" viewBox="0 0 {w:.0f} {h:.0f}" role="img" ' \
           f'aria-label="Zone bar, z = {z:+.2f}">' + "".join(parts) + "</svg>"


def _num(value, signed=False):
    """A number that counts up when the page opens, and reads correctly without scripts."""
    text = f"{value:+.3f}" if signed else f"{value:.3f}"
    return f'<b data-value="{value:.6f}" data-sign="{1 if signed else 0}">{text}</b>'


def _measure_cards(features_rest, features_task):
    """One card per measure: the two values, the change, and what the measure means."""
    cards = []
    for i, (key, label, what, direction, caution) in enumerate(MEASURES):
        if key not in features_rest or key not in features_task:
            continue
        rest, task = features_rest[key], features_task[key]
        delta = task - rest
        arrow, cls = ("\u2191", "up") if delta > 0 else ("\u2193", "down")
        warn = f'<p class="warn">{caution}</p>' if caution else ""
        cards.append(f"""<div class="card" style="animation-delay:{.15 + i * .08:.2f}s">
 <h3>{label}</h3>
 <div class="nums">
  <div class="num">{_num(rest)}<span>rest (baseline)</span></div>
  <div class="num">{_num(task)}<span>before performance</span></div>
  <div class="num"><b class="{cls}">{arrow} </b>{_num(delta, signed=True)}<span>change</span></div>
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
<style>:root {{ --accent: {ZONE_COLOR[zone]}; }}{CSS}</style></head>
<body>
<main class="sheet">
 <header>
  {TARGET_MARK}
  <div><div class="eyebrow">Athlete Readiness Index</div><h1>{subject}</h1></div>
 </header>
 <div class="rule"></div>

 <p class="verdict">{ZONE_TEXT[zone]}<span class="z">z = {z:+.2f}</span></p>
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
<script>{SCRIPT}</script>
</body></html>"""

    path = out / f"{subject}.html"
    path.write_text(html, encoding="utf-8")
    return path
