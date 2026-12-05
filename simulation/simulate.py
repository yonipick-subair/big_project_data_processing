"""
simulate.py - synthetic athletes for testing the personal calibration (validation 3).

Each athlete has a true optimal arousal level (mu). In every session we observe
an arousal value (the EEG index) and a performance score that follows an
inverted U around mu, plus random noise.
"""
import numpy as np


def simulate_athlete(rng, n_sessions, noise, width=1.0):
    """Create one synthetic athlete.

    rng        : numpy random generator (np.random.default_rng(seed))
    n_sessions : how many sessions (calibration points) we observe
    noise      : standard deviation of the random noise added to performance
    width      : how wide the inverted U is (bigger = flatter)

    Returns (mu, x, y):
        mu : the true optimal arousal of this athlete
        x  : arousal (EEG index) in each session, shape (n_sessions,)
        y  : performance in each session, shape (n_sessions,)
    """
    mu = rng.normal(0, 1)                                          # true optimum, different for every athlete
    x = rng.uniform(mu - 2.5 * width, mu + 2.5 * width, n_sessions)  # arousal levels spread around the optimum
    y = 10 - ((x - mu) / width) ** 2 + rng.normal(0, noise, n_sessions)  # inverted U + noise
    return mu, x, y
