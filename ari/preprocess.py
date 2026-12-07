"""
preprocess.py - load one EEG recording, filter it, cut it into epochs and drop noisy epochs.

Choices (reasons in the report, Methods: data and preprocessing):
- Band-pass 1-40 Hz. The files are already filtered at about 0.5-45 Hz and cleaned with ICA
  (Zyma et al., 2019); this gives every file the same band and keeps all bands the features use (4-30 Hz).
- 4 s epochs, no overlap (frequency resolution 0.25 Hz). With shorter epochs the large drop in
  alpha (8-13 Hz) during the task leaks into the theta bins (4-8 Hz): at Fz, theta seems to fall
  in the task with 1 s epochs (dz = -0.67) but rises with 4 s epochs (dz = +0.17), where 5.5-6.5 Hz
  is free of the alpha drop. Split-half reliability with 4 s stays high (0.90-0.98).
  Cost: 15 task epochs instead of 31. overlap=2.0 gives 29 epochs of 4 s if more are needed.
- Main rejection rule: drop an epoch if the peak-to-peak amplitude on any channel is above 150 uV.
  Check rule ("subject"): drop an epoch if its peak-to-peak is above the subject's own
  median + 3 MAD. It is used as a sensitivity check only, because it always drops the strongest
  epochs of a subject, also when they are clean (for example, strong alpha at rest).

Usage:
    from ari.preprocess import find_recordings, preprocess
    epochs, quality = preprocess("data/.../Subject00_1.edf")

    python -m ari.preprocess [data_dir]   # runs both rules on every file, saves analysis/preprocess_quality.csv
"""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

L_FREQ, H_FREQ = 1.0, 40.0      # band-pass, Hz
EPOCH_S = 4.0                   # epoch length, s
OVERLAP_S = 0.0                 # overlap between epochs, s (2.0 = 50% overlap, option only)
REJECT_UV = 150.0               # fixed peak-to-peak threshold, uV
N_MAD = 3.0                     # "subject" rule: median + N_MAD * MAD


def find_recordings(data_dir="data"):
    """{subject: {'rest': path, 'task': path}} for every Subject*_1.edf / Subject*_2.edf under data_dir."""
    recs = {}
    for f in sorted(Path(data_dir).rglob("Subject*_*.edf")):
        subject, cond = f.stem.split("_")
        recs.setdefault(subject, {})["rest" if cond == "1" else "task"] = f
    return recs


def load_raw(path):
    """Read one EDF file and keep the 19 scalp EEG channels (drops the A2-A1 reference and ECG)."""
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    raw.pick([c for c in raw.ch_names if c.startswith("EEG ") and "A2-A1" not in c])
    raw.rename_channels(lambda c: c.replace("EEG ", ""))
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    return raw


def peak_to_peak_uv(epochs):
    """Largest peak-to-peak amplitude over channels, per epoch, in uV."""
    data = epochs.get_data(copy=False)
    return (data.max(-1) - data.min(-1)).max(1) * 1e6


def preprocess(path, rule="fixed", l_freq=L_FREQ, h_freq=H_FREQ, epoch_s=EPOCH_S,
               overlap_s=OVERLAP_S, reject_uv=REJECT_UV, n_mad=N_MAD):
    """Filter, cut into epochs and drop noisy epochs.

    rule = 'fixed'   -> drop epochs with peak-to-peak > reject_uv (main rule)
           'subject' -> drop epochs with peak-to-peak > median + n_mad * MAD of this recording (check)
    Returns (epochs, quality). quality has n_epochs_total, n_epochs_kept, pct_rejected, threshold_uv, rule.
    """
    raw = load_raw(path)
    raw.filter(l_freq, h_freq, verbose="ERROR")
    epochs = mne.make_fixed_length_epochs(raw, duration=epoch_s, overlap=overlap_s,
                                          preload=True, verbose="ERROR")

    ptp = peak_to_peak_uv(epochs)
    if rule == "fixed":
        thr = reject_uv
    elif rule == "subject":
        med = np.median(ptp)
        thr = med + n_mad * 1.4826 * np.median(np.abs(ptp - med))   # 1.4826 * MAD ~ SD for normal data
    else:
        raise ValueError("rule must be 'fixed' or 'subject'")

    bad = np.where(ptp > thr)[0]
    n_total = len(epochs)
    epochs.drop(bad, reason=f"ptp>{thr:.0f}uV", verbose="ERROR")
    quality = {
        "n_epochs_total": n_total,
        "n_epochs_kept": len(epochs),
        "pct_rejected": round(100 * len(bad) / n_total, 1),
        "threshold_uv": round(float(thr), 1),
        "rule": rule,
    }
    return epochs, quality


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    recs = find_recordings(data_dir)
    if not recs:
        sys.exit(f"No EDF files found under '{data_dir}'.")
    rows = []
    for subject, files in recs.items():
        for cond, path in files.items():
            for rule in ("fixed", "subject"):
                _, q = preprocess(path, rule=rule)
                rows.append({"subject": subject, "cond": cond, **q})
        print(subject, "done")
    df = pd.DataFrame(rows)
    Path("analysis").mkdir(exist_ok=True)
    df.to_csv("analysis/preprocess_quality.csv", index=False)

    print("\n=== % epochs rejected, by rule and condition ===")
    print(df.groupby(["rule", "cond"])["pct_rejected"].describe()[["mean", "50%", "max"]].round(1))
    print("\n=== Clean epochs left (minimum over subjects) ===")
    print(df.groupby(["rule", "cond"])["n_epochs_kept"].min())
    fixed = df[df["rule"] == "fixed"]
    print("\nRecordings with >10% rejected (fixed rule):")
    print(fixed.loc[fixed["pct_rejected"] > 10, ["subject", "cond", "n_epochs_kept", "pct_rejected"]]
          .to_string(index=False))
