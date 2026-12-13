"""
explore_data.py - first look at the EEG mental arithmetic dataset (Zyma et al., 2019).

Usage:
    python explore_data.py                # looks for the data in ./data
    python explore_data.py path/to/data   # or any other folder

What it checks:
    1. Which channels are in the files, their sampling rate and recording length
    2. Whether all subjects share the same channels and sampling rate
    3. The power spectrum (PSD) of one subject, rest vs task, to see where the filter cuts
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import pandas as pd

mne.set_log_level("ERROR")

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
OUT_DIR = Path("explore_output")
OUT_DIR.mkdir(exist_ok=True)

edf_files = sorted(DATA_DIR.rglob("Subject*_*.edf"))
if not edf_files:
    sys.exit(f"No EDF files found under '{DATA_DIR}'. Unzip the PhysioNet download there.")
print(f"Found {len(edf_files)} EDF files in {DATA_DIR}\n")

# ---------- 1. one file in detail ----------
first = mne.io.read_raw_edf(edf_files[0], preload=False)
print(f"=== {edf_files[0].name} ===")
print(f"Channels ({len(first.ch_names)}): {first.ch_names}")
print(f"Sampling rate: {first.info['sfreq']} Hz")
print(f"Filters stored in file: highpass={first.info['highpass']} Hz, lowpass={first.info['lowpass']} Hz\n")

# ---------- 2. every file ----------
rows = []
for f in edf_files:
    raw = mne.io.read_raw_edf(f, preload=False)
    subject, cond = f.stem.split("_")
    rows.append({
        "Subject": subject,
        "condition": "rest" if cond == "1" else "task",
        "n_channels": len(raw.ch_names),
        "sfreq": raw.info["sfreq"],
        "duration_s": round(raw.times[-1] + 1 / raw.info["sfreq"], 1),
        "channels": ",".join(raw.ch_names),
    })
summary = pd.DataFrame(rows)

print("=== Recording length by condition (seconds) ===")
print(summary.groupby("condition")["duration_s"].describe()[["count", "min", "mean", "max"]], "\n")

print("=== Consistency across files ===")
print(f"Sampling rates found: {sorted(summary['sfreq'].unique())}")
print(f"Different channel lists found: {summary['channels'].nunique()}")
if summary["channels"].nunique() > 1:
    print("  -> channel lists differ between files, check summary.csv")
print()

# join with the performance file if it is there
info_files = list(DATA_DIR.rglob("subject*info*.csv"))
if info_files:
    info = pd.read_csv(info_files[0])
    summary = summary.merge(info, on="Subject", how="left")
    print(f"Merged with {info_files[0].name}: "
          f"{summary['Number of subtractions'].notna().sum() // 2} subjects have performance data\n")

summary.drop(columns="channels").to_csv(OUT_DIR / "summary.csv", index=False)
print(f"Saved {OUT_DIR / 'summary.csv'}")

# ---------- 3. spectrum of one subject, rest vs task ----------
subject = edf_files[0].stem.split("_")[0]
fig, ax = plt.subplots(figsize=(9, 5))
for cond, label in [("1", "rest"), ("2", "task")]:
    f = next(p for p in edf_files if p.stem == f"{subject}_{cond}")
    raw = mne.io.read_raw_edf(f, preload=True)
    raw.pick("eeg")
    psd = raw.compute_psd(method="welch", fmin=0.5, fmax=min(60, raw.info["sfreq"] / 2))
    mean_psd = psd.get_data().mean(axis=0)
    ax.semilogy(psd.freqs, mean_psd, label=label)

for edge, name in [(4, "theta"), (8, "alpha"), (13, "beta"), (30, "beta end 30 Hz"), (45, "low-pass 45 Hz")]:
    ax.axvline(edge, color="grey", ls="--", lw=0.8)
    ax.text(edge, ax.get_ylim()[1], name, rotation=90, va="top", ha="right", fontsize=8)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Power (V²/Hz, mean over channels)")
ax.set_title(f"{subject}: rest vs task")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / f"psd_{subject}.png", dpi=150)
print(f"Saved {OUT_DIR / f'psd_{subject}.png'}")
print("\nLook at the plot: power should drop sharply after ~45 Hz.")
print("The dataset authors filtered every file at 0.5-45 Hz (Zyma et al., 2019).")
print("Some file headers store this (highpass=0.5, lowpass=45); others keep the default 0 / 250 Hz.")
