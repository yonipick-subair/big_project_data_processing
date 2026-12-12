"""
features.py - step 2 of ARI: clean epochs in, EEG markers out.

    iaf = compute_iaf(epochs_rest)      # personal alpha peak, Hz

Spectrum: Welch with one 4 s window per epoch (window = epoch length, so n_fft = 2000
samples at 500 Hz, resolution 0.25 Hz).
"""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fixed numbers. The unit is in each name or comment.
# ---------------------------------------------------------------------------
IAF_CHANNELS = ["O1", "O2", "P3", "P4", "Pz"]   # posterior channels, where alpha is strongest
IAF_RANGE_HZ = (7.0, 13.0)                      # search range for the alpha peak
IAF_DEFAULT_HZ = 10.0                           # used when there is no clear peak
WELCH_FMIN_HZ = 1.0                             # same edges as the band-pass of preprocess.py
WELCH_FMAX_HZ = 40.0
BETA_MAX_HZ = 30.0                              # top of the beta band, with or without IAF
FIXED_BANDS_HZ = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, BETA_MAX_HZ)}
ENGAGEMENT_CHANNELS = ["Cz", "Pz", "P3", "P4"]  # Pope et al. 1995 (decision 12); None = all channels
FM_THETA_CHANNEL = "Fz"                         # FCz is not in the 19-channel montage
FAA_LEFT, FAA_RIGHT = "F3", "F4"                # frontal alpha asymmetry: ln(right) - ln(left)


# ---------------------------------------------------------------------------
# Spectrum
# ---------------------------------------------------------------------------
def compute_psd(epochs, picks=None):
    """Welch power spectrum of every epoch and channel.

    One Hamming window per epoch (MNE default; window = epoch length = 4 s), so
    n_fft = n_times and the frequency resolution is 1 / 4 s = 0.25 Hz.

    Returns (psd, freqs): psd has shape (n_epochs, n_channels, n_freqs), in V^2/Hz;
    freqs is in Hz. `picks` is a list of channel names (None = all channels).
    """
    n_times = len(epochs.times)
    spectrum = epochs.compute_psd(method="welch", fmin=WELCH_FMIN_HZ, fmax=WELCH_FMAX_HZ,
                                  picks=picks, n_fft=n_times, n_per_seg=n_times,
                                  n_overlap=0, verbose="ERROR")
    return spectrum.get_data(), spectrum.freqs


# ---------------------------------------------------------------------------
# Individual alpha frequency (IAF)
# ---------------------------------------------------------------------------
def compute_iaf(epochs_rest):
    """Personal alpha peak frequency (Hz) from the rest recording (eyes closed).

    Steps: PSD of O1, O2, P3, P4, Pz -> mean over epochs and channels -> look at 7-13 Hz
    -> the highest point is the IAF.
    The peak is "clear" if it is a local maximum, i.e. not on the edge of the search range
    (an edge maximum means the spectrum is still rising or falling there, not peaking).
    If there is no clear peak, returns 10.0 Hz and writes a warning to the log.
    The caller adds the subject name to the log.
    """
    psd, freqs = compute_psd(epochs_rest, picks=IAF_CHANNELS)
    mean_psd = psd.mean(axis=(0, 1))                       # (n_freqs,)

    in_range = (freqs >= IAF_RANGE_HZ[0]) & (freqs <= IAF_RANGE_HZ[1])
    range_psd = mean_psd[in_range]
    range_freqs = freqs[in_range]

    peak = int(np.argmax(range_psd))
    on_edge = peak == 0 or peak == len(range_psd) - 1
    if on_edge:
        log.warning("IAF: no clear peak in %s-%s Hz (maximum at the edge, %.2f Hz); using %.1f Hz",
                    IAF_RANGE_HZ[0], IAF_RANGE_HZ[1], range_freqs[peak], IAF_DEFAULT_HZ)
        return IAF_DEFAULT_HZ
    return float(range_freqs[peak])


# ---------------------------------------------------------------------------
# Bands and band power
# ---------------------------------------------------------------------------
def get_bands(iaf=None):
    """Return {'theta': (lo, hi), 'alpha': (lo, hi), 'beta': (lo, hi)} in Hz.

    iaf given -> bands around the personal alpha peak (Klimesch 1999):
        theta IAF-6..IAF-4, alpha IAF-4..IAF+2, beta IAF+2..30.
    iaf=None  -> fixed bands: theta 4-8, alpha 8-13, beta 13-30.
    """
    if iaf is None:
        return dict(FIXED_BANDS_HZ)
    return {"theta": (iaf - 6.0, iaf - 4.0),
            "alpha": (iaf - 4.0, iaf + 2.0),
            "beta": (iaf + 2.0, BETA_MAX_HZ)}


def band_power(psd, freqs, band):
    """Power in one band: sum of the PSD bins in [lo, hi) times the bin width.

    psd has shape (n_epochs, n_channels, n_freqs); returns (n_epochs, n_channels), in V^2.
    The band is half-open, so a bin on the edge between two bands is counted only once.
    """
    lo, hi = band
    in_band = (freqs >= lo) & (freqs < hi)
    return psd[..., in_band].sum(axis=-1) * (freqs[1] - freqs[0])


def mean_band_powers(psd, freqs, ch_names, bands, channels=None):
    """Mean power of each band over all epochs and the chosen channels (decision 5).

    Averaging comes BEFORE any ratio: ratio of means, not mean of ratios.
    channels = list of channel names, or None for all channels.
    """
    rows = slice(None) if channels is None else [ch_names.index(ch) for ch in channels]
    return {name: float(band_power(psd[:, rows, :], freqs, rng).mean())
            for name, rng in bands.items()}


# ---------------------------------------------------------------------------
# The markers
# ---------------------------------------------------------------------------
def compute_features(epochs, iaf=None, engagement_channels=ENGAGEMENT_CHANNELS):
    """Markers of one recording (one condition of one subject), one number each.

    Returns dict(beta_alpha, engagement, faa, fm_theta, iaf).
      beta_alpha = beta / alpha, mean power over all epochs and all channels.
      engagement = beta / (alpha + theta) (Pope et al. 1995), over engagement_channels.
      fm_theta   = ln(mean theta power at Fz, in V^2), absolute power (Doppelmayr et al. 2008,
                   decision 7). The value is negative because V^2 is a tiny number; only the
                   task - rest difference matters, and it cancels the unit and the personal scale.
      faa        = ln(alpha power at F4) - ln(alpha power at F3) (Coan & Allen 2004). Positive =
                   more alpha on the right = more activity on the left. It depends on the
                   reference (decision 15): the main analysis keeps the recorded linked-ears
                   reference; preprocess(reference="average") gives the sensitivity check.
                   The reference is set in preprocess, not here.
    iaf=None uses the fixed bands; the returned 'iaf' is then NaN.
    """
    bands = get_bands(iaf)
    psd, freqs = compute_psd(epochs)
    names = epochs.ch_names

    all_ch = mean_band_powers(psd, freqs, names, bands)
    eng_ch = mean_band_powers(psd, freqs, names, bands, engagement_channels)
    fm_ch = mean_band_powers(psd, freqs, names, bands, [FM_THETA_CHANNEL])
    left = mean_band_powers(psd, freqs, names, bands, [FAA_LEFT])
    right = mean_band_powers(psd, freqs, names, bands, [FAA_RIGHT])
    return {"beta_alpha": all_ch["beta"] / all_ch["alpha"],
            "engagement": eng_ch["beta"] / (eng_ch["alpha"] + eng_ch["theta"]),
            "faa": float(np.log(right["alpha"]) - np.log(left["alpha"])),
            "fm_theta": float(np.log(fm_ch["theta"])),
            "iaf": float("nan") if iaf is None else float(iaf)}


def compute_features_per_epoch(epochs, iaf=None, engagement_channels=ENGAGEMENT_CHANNELS):
    """The same four markers, one row per epoch (decision 6; needed for the z-score of mode A).

    Returns a DataFrame with columns beta_alpha, engagement, faa, fm_theta; the rows are the
    kept epochs in time order. Inside each epoch the power is averaged over the channels first
    and the ratio comes after, as in compute_features.

    Use with calibration.zscore_baseline (agreed with Yonatan, issue #2):
        rest_values = compute_features_per_epoch(rest_epochs, iaf)[metric].values
        task_value  = compute_features_per_epoch(task_epochs, iaf)[metric].mean()
    task_value is the mean of the per-epoch task values, NOT the number from compute_features:
    that one is a ratio of means, a slightly different quantity (higher by about 14% in the
    median for beta_alpha), and mixing the two would bias z downward.
    """
    bands = get_bands(iaf)
    psd, freqs = compute_psd(epochs)
    names = epochs.ch_names

    def power(band, channels=None):
        """Mean power of one band over the chosen channels, one value per epoch."""
        rows = slice(None) if channels is None else [names.index(ch) for ch in channels]
        return band_power(psd[:, rows, :], freqs, bands[band]).mean(axis=1)

    return pd.DataFrame({
        "beta_alpha": power("beta") / power("alpha"),
        "engagement": (power("beta", engagement_channels)
                       / (power("alpha", engagement_channels) + power("theta", engagement_channels))),
        "faa": np.log(power("alpha", [FAA_RIGHT])) - np.log(power("alpha", [FAA_LEFT])),
        "fm_theta": np.log(power("theta", [FM_THETA_CHANNEL])),
    })
