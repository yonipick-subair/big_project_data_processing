"""
features.py - step 2 of ARI: clean epochs in, EEG markers out.

    iaf = compute_iaf(epochs_rest)      # personal alpha peak, Hz

Spectrum: Welch with one 4 s window per epoch (window = epoch length, so n_fft = 2000
samples at 500 Hz, resolution 0.25 Hz).
"""
import logging

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fixed numbers. The unit is in each name or comment.
# ---------------------------------------------------------------------------
IAF_CHANNELS = ["O1", "O2", "P3", "P4", "Pz"]   # posterior channels, where alpha is strongest
IAF_RANGE_HZ = (7.0, 13.0)                      # search range for the alpha peak
IAF_DEFAULT_HZ = 10.0                           # used when there is no clear peak
WELCH_FMIN_HZ = 1.0                             # same edges as the band-pass of preprocess.py
WELCH_FMAX_HZ = 40.0


# ---------------------------------------------------------------------------
# Spectrum
# ---------------------------------------------------------------------------
def compute_psd(epochs, picks=None):
    """Welch power spectrum of every epoch and channel.

    One Hann window per epoch (window = epoch length = 4 s), so n_fft = n_times and the
    frequency resolution is 1 / 4 s = 0.25 Hz.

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
