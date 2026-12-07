"""Shared envelope-spectrum features for the CWRU classifier.

Used by BOTH the notebook (training) and app.py (serving), so train/serve cannot drift.
Every feature is a RATIO of energies, so multiplying the signal by any constant leaves it unchanged
(fault size changes amplitude a lot, but changes the fault *frequencies* very little).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

FS = 48000
WIN = 8192                      # ~0.17 s: resolves ~6 Hz in the envelope spectrum
RPM = 1772                      # CWRU, 1 hp
ORDERS = {"bpfo": 3.5848, "bpfi": 5.4152, "bsf2": 2 * 4.7135}   # SKF 6205-2RS drive-end bearing
BAND = (2000.0, 10000.0)        # structural-resonance band demodulated by the envelope
ENV_FEATURES = ["env_shaft", "env_bpfo", "env_bpfi", "env_bsf2"]
SHAPE_FEATURES = ["kurtosis", "crest"]


def envelope_spectrum(x, fs=FS, band=BAND):
    x = np.asarray(x, float)
    x = x - x.mean()
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x)))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
    freqs = np.fft.rfftfreq(len(env), 1 / fs)
    return freqs, spec


def _band_frac(freqs, spec, f0, total, harmonics=(1, 2), rel=0.03):
    e = 0.0
    for h in harmonics:
        fc = f0 * h
        m = (freqs >= fc * (1 - rel)) & (freqs <= fc * (1 + rel))
        e += spec[m].sum()
    return e / total


def window_features(x, fs=FS, rpm=RPM):
    """Features for ONE window: 4 envelope ratios (log10) + kurtosis + crest."""
    x = np.asarray(x, float)
    freqs, spec = envelope_spectrum(x, fs)
    fr = rpm / 60.0
    total = spec[(freqs >= 5) & (freqs <= 1000)].sum() + 1e-30
    out = {"env_shaft": np.log10(_band_frac(freqs, spec, fr, total, harmonics=(1, 2)) + 1e-9)}
    for k, o in ORDERS.items():
        out["env_" + k] = np.log10(_band_frac(freqs, spec, fr * o, total) + 1e-9)
    xc = x - x.mean()
    s = xc.std() + 1e-12
    out["rms"] = float(np.sqrt(np.mean(xc ** 2)))          # amplitude-dependent: kept only for the comparison
    out["kurtosis"] = float(np.mean((xc / s) ** 4) - 3.0)       # excess kurtosis, scale-free
    out["crest"] = float(np.max(np.abs(xc)) / (np.sqrt(np.mean(xc ** 2)) + 1e-12))
    return out


def signal_to_matrix(sig, fs=FS, win=WIN, rpm=RPM, step=None, max_windows=None):
    """Cut a raw signal into windows and return a list of feature dicts."""
    sig = np.asarray(sig, float)
    step = step or win
    rows = []
    for s in range(0, len(sig) - win + 1, step):
        rows.append(window_features(sig[s:s + win], fs, rpm))
        if max_windows and len(rows) >= max_windows:
            break
    return rows
