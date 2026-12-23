"""
preprocess.py - step 1 of ARI: one EEG file in, clean 4 s epochs out.

    epochs, quality = preprocess("data/.../Subject00_1.edf")   # _1 = rest, _2 = task

epochs  : mne.Epochs, n_epochs x 19 channels x 2000 samples (4 s x 500 Hz) -> compute_features
quality : how many epochs were made, kept and dropped (for the report)

Steps: load_raw -> set_reference (optional) -> band_pass (1-40 Hz) -> cut_epochs (4 s)
       -> reject_epochs (150 uV).

Why these numbers (rejection percentages: tal_analysis/epoch_check.py, not in this repo):
- 1-40 Hz: one band for all files; keeps every band the features use (4-30 Hz).
- 4 s: the epoch length sets the frequency resolution (1 / 4 s = 0.25 Hz). We need this to find
  the IAF and to measure the individual theta band, which is only 2 Hz wide (IAF-6 to IAF-4):
  2 frequency bins with 1 s epochs, 8 with 4 s epochs. The cost is fewer task epochs (about 15).
- 150 uV: drops 3-4% of epochs. 100 uV drops 25-32%, too many for data that were already cleaned.
  What the authors did: the paper (Zyma et al. 2019) reports filtering and visual inspection by an
  expert. Only the dataset README on PhysioNet says that ICA was used.
- rule="subject" (median + 3 MAD) is a sensitivity check only.
- Reference: keep the recorded linked-ears reference (main analysis). reference="average"
  is a sensitivity check for FAA only (see set_reference).

Run on all files:  python -m ari.preprocess [data_dir]   -> analysis/preprocess_quality.csv
Tests:             python -m unittest tests.test_preprocess -v
"""
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Fixed numbers. The unit is in each name or comment.
# ---------------------------------------------------------------------------
L_FREQ = 1.0        # band-pass low edge, Hz
H_FREQ = 40.0       # band-pass high edge, Hz
EPOCH_S = 4.0       # epoch length, seconds
OVERLAP_S = 0.0     # overlap between epochs, seconds (2.0 = 50% overlap, option only)
REJECT_UV = 150.0   # main rule: largest allowed peak-to-peak amplitude, microvolts
N_MAD = 3.0         # check rule: threshold = median + N_MAD * MAD
REFERENCE = None    # None = keep the recorded linked-ears reference; "average" = check only

# 1.4826 * MAD is about 1 SD when the data are normal. With it, "3 MAD" means "about 3 SD",
# but the median and the MAD are not pulled up by a few very large epochs.
MAD_TO_SD = 1.4826

V_TO_UV = 1e6       # MNE gives volts; 1 V = 1,000,000 uV

REPO = Path(__file__).resolve().parents[1]     # big_project_data_processing/


# ---------------------------------------------------------------------------
# Find the files
# ---------------------------------------------------------------------------
def find_recordings(data_dir=REPO / "data"):
    """Return {subject: {'rest': path, 'task': path}} for all Subject*_*.edf files.

    Example: {'Subject00': {'rest': .../Subject00_1.edf, 'task': .../Subject00_2.edf}, ...}
    The file name says the condition: _1 = rest, _2 = task.
    """
    recordings = {}
    for path in sorted(Path(data_dir).rglob("Subject*_*.edf")):
        subject, cond_code = path.stem.split("_")          # "Subject00_1" -> "Subject00", "1"
        condition = "rest" if cond_code == "1" else "task"
        recordings.setdefault(subject, {})[condition] = path
    return recordings


# ---------------------------------------------------------------------------
# Step 1: load
# ---------------------------------------------------------------------------
def load_raw(path):
    """Read one EDF file and keep only the 19 scalp EEG channels.

    The file has 21 channels: 19 x 'EEG <name>', 'EEG A2-A1' (the ear reference) and 'ECG ECG'.
    We drop A2-A1 and ECG, and remove the 'EEG ' prefix ('EEG Fz' -> 'Fz'), so that MNE can
    find each channel in the standard 10-20 montage (needed for topographic plots).
    """
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")

    eeg_channels = [ch for ch in raw.ch_names if ch.startswith("EEG ") and "A2-A1" not in ch]
    raw.pick(eeg_channels)
    raw.rename_channels(lambda ch: ch.replace("EEG ", ""))
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")

    # Check: a silent error here (a wrong channel picked) would change every feature later.
    assert len(raw.ch_names) == 19, f"expected 19 EEG channels, got {len(raw.ch_names)}"
    return raw


# ---------------------------------------------------------------------------
# Optional step: change the reference (sensitivity check for FAA)
# ---------------------------------------------------------------------------
def set_reference(raw, reference=REFERENCE):
    """Keep the recorded reference (None) or re-reference to the average of the 19 channels.

    Every EEG channel is a voltage difference: electrode minus a reference point.
    The files were recorded against the linked ears (A1 + A2).
      None      -> keep linked ears (main analysis).
      "average" -> at every sample, subtract the mean of the 19 channels from each channel.

    Why "average" is an option and not the default:
    - FAA compares alpha power between two channels (F4 vs F3), so it depends on the reference.
      Hagemann, Naumann & Thayer (2001, Psychophysiology 38:847-857) re-referenced one
      32-channel resting EEG to Cz, linked ears, average and CSD: frontal alpha asymmetry
      agreed poorly between references (posterior asymmetry agreed well).
    - An average reference is a good estimate of "zero" only with many electrodes that cover
      the whole head. We have only 19 (10-20 system), and in Validation 4 only 4, where an
      average of 4 points is not a usable reference.
    So: the main result uses linked ears, and the FAA result is run again with "average".
    If both give the same conclusion, the result does not depend on the reference.
    The ratio features (beta/alpha, engagement, FM theta) are within one channel and change less.

    Changes `raw` in place and also returns it.
    """
    if reference is None:
        return raw
    if reference == "average":
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        return raw
    raise ValueError("reference must be None (linked ears) or 'average'")


# ---------------------------------------------------------------------------
# Step 2: band-pass filter
# ---------------------------------------------------------------------------
def band_pass(raw, l_freq=L_FREQ, h_freq=H_FREQ):
    """Keep only l_freq-h_freq Hz (MNE FIR filter, zero phase: it does not shift events in time).

    Changes `raw` in place and also returns it.
    """
    nyquist_hz = raw.info["sfreq"] / 2
    if not 0 < l_freq < h_freq < nyquist_hz:
        raise ValueError(f"need 0 < l_freq < h_freq < Nyquist ({nyquist_hz} Hz), "
                         f"got {l_freq}-{h_freq} Hz")
    raw.filter(l_freq, h_freq, verbose="ERROR")
    return raw


# ---------------------------------------------------------------------------
# Step 3: cut into epochs
# ---------------------------------------------------------------------------
def cut_epochs(raw, epoch_s=EPOCH_S, overlap_s=OVERLAP_S):
    """Cut the continuous signal into epochs of epoch_s seconds.

    Example: rest = about 182 s -> 45 epochs of 4 s; task = about 62 s -> 15 epochs of 4 s.
    The last part that is shorter than epoch_s is not used.
    """
    epochs = mne.make_fixed_length_epochs(raw, duration=epoch_s, overlap=overlap_s,
                                          preload=True, verbose="ERROR")
    if len(epochs) == 0:
        raise ValueError(f"recording is shorter than one epoch ({epoch_s} s)")
    return epochs


# ---------------------------------------------------------------------------
# Step 4: reject noisy epochs
# ---------------------------------------------------------------------------
def peak_to_peak_uv(epochs):
    """Largest peak-to-peak amplitude over the channels, one value per epoch, in uV.

    data has shape (n_epochs, n_channels, n_samples).
      max(-1) - min(-1)  -> peak-to-peak of each channel in each epoch: (n_epochs, n_channels)
      .max(1)            -> the worst channel of each epoch:            (n_epochs,)
    """
    data_v = epochs.get_data(copy=False)                          # volts
    ptp_per_channel_v = data_v.max(axis=-1) - data_v.min(axis=-1)
    worst_channel_v = ptp_per_channel_v.max(axis=1)
    return worst_channel_v * V_TO_UV


def reject_threshold_uv(ptp_uv, rule="fixed", reject_uv=REJECT_UV, n_mad=N_MAD):
    """Return the rejection threshold in uV.

    rule = 'fixed'   -> reject_uv for every recording (the main rule).
    rule = 'subject' -> median + n_mad * MAD of this recording's peak-to-peak values (check only).
        Why only a check: this rule always drops the largest epochs of a recording, also when
        they are clean. Example: a subject with strong alpha at rest has large but clean epochs.
    """
    if rule == "fixed":
        return reject_uv
    if rule == "subject":
        median = np.median(ptp_uv)
        mad = np.median(np.abs(ptp_uv - median))
        return median + n_mad * MAD_TO_SD * mad
    raise ValueError("rule must be 'fixed' or 'subject'")


def reject_epochs(epochs, rule="fixed", reject_uv=REJECT_UV, n_mad=N_MAD):
    """Drop every epoch whose peak-to-peak (worst channel) is above the threshold.

    Changes `epochs` in place. Returns the quality dict.
    """
    ptp_uv = peak_to_peak_uv(epochs)
    threshold_uv = reject_threshold_uv(ptp_uv, rule, reject_uv, n_mad)

    bad = np.where(ptp_uv > threshold_uv)[0]          # indices of the epochs to drop
    n_total = len(epochs)
    epochs.drop(bad, reason=f"ptp>{threshold_uv:.0f}uV", verbose="ERROR")

    return {
        "n_epochs_total": n_total,
        "n_epochs_kept": len(epochs),
        "pct_rejected": round(100 * len(bad) / n_total, 1),
        "threshold_uv": round(float(threshold_uv), 1),
        "rule": rule,
    }


# ---------------------------------------------------------------------------
# All 4 steps together
# ---------------------------------------------------------------------------
def preprocess(path, rule="fixed", l_freq=L_FREQ, h_freq=H_FREQ, epoch_s=EPOCH_S,
               overlap_s=OVERLAP_S, reject_uv=REJECT_UV, n_mad=N_MAD, reference=REFERENCE):
    """Load -> (reference) -> band-pass -> epochs -> reject. Returns (epochs, quality).

    quality keys: n_epochs_total, n_epochs_kept, pct_rejected, threshold_uv, rule.
    The default values are the fixed numbers at the top of this file.
    """
    raw = load_raw(path)
    set_reference(raw, reference)
    band_pass(raw, l_freq, h_freq)
    epochs = cut_epochs(raw, epoch_s, overlap_s)
    quality = reject_epochs(epochs, rule, reject_uv, n_mad)
    return epochs, quality


# ---------------------------------------------------------------------------
# Run on every file: quality table for the report
# ---------------------------------------------------------------------------
def quality_table(data_dir=REPO / "data"):
    """Run both rules on every recording. One row per subject x condition x rule."""
    recordings = find_recordings(data_dir)
    if not recordings:
        raise FileNotFoundError(f"No EDF files found under '{data_dir}'.")
    rows = []
    for subject, files in recordings.items():
        for condition, path in files.items():
            for rule in ("fixed", "subject"):
                _, quality = preprocess(path, rule=rule)
                rows.append({"subject": subject, "cond": condition, **quality})
        print(subject, "done")
    return pd.DataFrame(rows)


def print_summary(df):
    """Print the numbers that go into the report."""
    print("\n=== % epochs rejected, by rule and condition ===")
    print(df.groupby(["rule", "cond"])["pct_rejected"].describe()[["mean", "50%", "max"]].round(1))
    print("\n=== Clean epochs left (minimum over subjects) ===")
    print(df.groupby(["rule", "cond"])["n_epochs_kept"].min())
    fixed = df[df["rule"] == "fixed"]
    print("\nRecordings with >10% rejected (fixed rule):")
    print(fixed.loc[fixed["pct_rejected"] > 10, ["subject", "cond", "n_epochs_kept", "pct_rejected"]]
          .to_string(index=False))


if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data"
    try:
        table = quality_table(data_dir)
    except FileNotFoundError as err:
        sys.exit(str(err))
    out_path = REPO / "analysis" / "preprocess_quality.csv"
    out_path.parent.mkdir(exist_ok=True)
    table.to_csv(out_path, index=False)
    print_summary(table)
    print(f"\nSaved: {out_path}")
