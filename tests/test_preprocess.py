"""
Tests for ari/preprocess.py (unittest, as in Practice 4).

The expected values are calculated by hand from inputs with a known answer (ground truth),
not copied from what the code returns.

Run from big_project_data_processing/:
    python -m unittest tests.test_preprocess -v
"""
import tempfile
import unittest
from pathlib import Path

import mne
import numpy as np

from ari.preprocess import (REPO, band_pass, cut_epochs, find_recordings, peak_to_peak_uv,
                            preprocess, reject_epochs, reject_threshold_uv, set_reference)

SFREQ = 500.0                                   # Hz, same as the dataset
DATA_DIR = REPO / "data"
SUBJECT00_REST = next(DATA_DIR.rglob("Subject00_1.edf"), None) if DATA_DIR.exists() else None


def make_epochs(ptp_uv_per_epoch, n_channels=2, epoch_s=1.0):
    """Synthetic epochs: in epoch i, channel 0 is a sine with peak-to-peak ptp_uv_per_epoch[i].

    The other channels are flat (0 V), so the worst channel is always channel 0.
    """
    t = np.arange(int(epoch_s * SFREQ)) / SFREQ
    sine = np.sin(2 * np.pi * 10 * t)                         # 10 Hz, from -1 to +1
    data = np.zeros((len(ptp_uv_per_epoch), n_channels, len(t)))
    for i, ptp_uv in enumerate(ptp_uv_per_epoch):
        data[i, 0] = sine * (ptp_uv / 2) * 1e-6               # amplitude = ptp / 2, in volts
    info = mne.create_info([f"ch{k}" for k in range(n_channels)], SFREQ, "eeg")
    return mne.EpochsArray(data, info, verbose="ERROR")


class TestPeakToPeak(unittest.TestCase):
    def test_known_amplitude(self):
        # sine from -50 uV to +50 uV -> peak-to-peak = 100 uV
        ptp = peak_to_peak_uv(make_epochs([100.0]))
        self.assertEqual(ptp.shape, (1,))
        self.assertAlmostEqual(ptp[0], 100.0, delta=0.5)

    def test_worst_channel_is_used(self):
        # channel 1 = 0 uV, channel 0 = 80 uV -> the epoch value is 80 uV, not the mean
        ptp = peak_to_peak_uv(make_epochs([80.0], n_channels=3))
        self.assertAlmostEqual(ptp[0], 80.0, delta=0.5)


class TestThreshold(unittest.TestCase):
    def test_fixed(self):
        self.assertEqual(reject_threshold_uv(np.array([10.0, 500.0]), "fixed"), 150.0)

    def test_subject_by_hand(self):
        # values 1, 2, 3, 4, 100 -> median = 3; |x - 3| = 2, 1, 0, 1, 97 -> MAD = 1
        # threshold = 3 + 3 * 1.4826 * 1 = 7.4478
        thr = reject_threshold_uv(np.array([1.0, 2.0, 3.0, 4.0, 100.0]), "subject")
        self.assertAlmostEqual(thr, 7.4478, places=4)

    def test_wrong_rule(self):
        with self.assertRaises(ValueError):
            reject_threshold_uv(np.array([1.0]), "mean")


class TestReject(unittest.TestCase):
    def test_drops_only_large_epochs(self):
        # 100 uV and 50 uV are below 150 uV; 200 uV is above -> 1 of 3 dropped
        epochs = make_epochs([100.0, 200.0, 50.0])
        quality = reject_epochs(epochs, rule="fixed")
        self.assertEqual(quality["n_epochs_total"], 3)
        self.assertEqual(quality["n_epochs_kept"], 2)
        self.assertEqual(quality["pct_rejected"], 33.3)

    def test_boundary_just_below_and_above(self):
        # 149 uV is just below 150 uV -> kept; 151 uV is just above -> dropped
        quality = reject_epochs(make_epochs([149.0, 151.0]), rule="fixed", reject_uv=150.0)
        self.assertEqual(quality["n_epochs_kept"], 1)


class TestFilterAndEpochs(unittest.TestCase):
    def setUp(self):
        info = mne.create_info(["Fz"], SFREQ, "eeg")
        self.raw = mne.io.RawArray(np.zeros((1, int(10 * SFREQ))), info, verbose="ERROR")  # 10 s

    def test_filter_above_nyquist_raises(self):
        with self.assertRaises(ValueError):
            band_pass(self.raw, 1.0, 300.0)                  # Nyquist = 250 Hz

    def test_epoch_count(self):
        # 10 s, 4 s epochs, no overlap -> 2 epochs (the last 2 s are not used)
        epochs = cut_epochs(self.raw, epoch_s=4.0, overlap_s=0.0)
        self.assertEqual(len(epochs), 2)
        self.assertEqual(epochs.get_data(copy=False).shape, (2, 1, 2000))  # 4 s x 500 Hz


class TestReference(unittest.TestCase):
    def setUp(self):
        # 3 channels with constant values 1, 2, 6 uV -> their mean is 3 uV
        info = mne.create_info(["F3", "F4", "Fz"], SFREQ, "eeg")
        data = np.array([[1.0], [2.0], [6.0]]) * np.ones((3, 100)) * 1e-6
        self.raw = mne.io.RawArray(data, info, verbose="ERROR")

    def test_none_keeps_data(self):
        before = self.raw.get_data().copy()
        set_reference(self.raw, None)
        self.assertTrue(np.allclose(self.raw.get_data(), before))

    def test_average_by_hand(self):
        # 1 - 3 = -2, 2 - 3 = -1, 6 - 3 = +3 (uV); the new channels sum to 0
        set_reference(self.raw, "average")
        data_uv = self.raw.get_data()[:, 0] * 1e6
        self.assertTrue(np.allclose(data_uv, [-2.0, -1.0, 3.0]))

    def test_wrong_reference(self):
        with self.assertRaises(ValueError):
            set_reference(self.raw, "Cz")


class TestFindRecordings(unittest.TestCase):
    def test_rest_and_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["Subject00_1.edf", "Subject00_2.edf", "Subject01_1.edf"]:
                (Path(tmp) / name).touch()
            recs = find_recordings(tmp)
        self.assertEqual(sorted(recs), ["Subject00", "Subject01"])
        self.assertEqual(sorted(recs["Subject00"]), ["rest", "task"])
        self.assertEqual(list(recs["Subject01"]), ["rest"])

    def test_empty_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(find_recordings(tmp), {})


@unittest.skipIf(SUBJECT00_REST is None, "dataset not downloaded")
class TestRealFile(unittest.TestCase):
    def test_subject00_rest(self):
        epochs, quality = preprocess(SUBJECT00_REST)
        # about 182 s of rest -> 45 epochs of 4 s; 19 channels; 4 s x 500 Hz = 2000 samples
        self.assertEqual(quality["n_epochs_total"], 45)
        self.assertEqual(epochs.get_data(copy=False).shape[1:], (19, 2000))
        self.assertEqual(len(epochs), quality["n_epochs_kept"])


if __name__ == "__main__":
    unittest.main()
