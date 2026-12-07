import os
import json
import joblib
import subprocess
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import wavfile
from scipy.stats import kurtosis, skew

# ------------------------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Bearing Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Industrial Bearing Fault Diagnosis & RUL Estimator")
# ------------------------------------------------------------------------------
# Load Exported Artifacts
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

@st.cache_resource
def load_artifacts():
    with open(os.path.join(ARTIFACT_DIR, "model_metadata.json"), "r") as f:
        meta = json.load(f)
    cwru_clf = joblib.load(os.path.join(ARTIFACT_DIR, "cwru_rf_classifier.joblib"))
    cwru_scaler = joblib.load(os.path.join(ARTIFACT_DIR, "cwru_scaler.joblib"))
    cwru_le = joblib.load(os.path.join(ARTIFACT_DIR, "cwru_label_encoder.joblib"))
    ims_reg = joblib.load(os.path.join(ARTIFACT_DIR, "ims_rul_regressor.joblib"))
    ims_scaler = joblib.load(os.path.join(ARTIFACT_DIR, "ims_scaler.joblib"))
    return meta, cwru_clf, cwru_scaler, cwru_le, ims_reg, ims_scaler

try:
    meta, cwru_clf, cwru_scaler, cwru_le, ims_reg, ims_scaler = load_artifacts()
except Exception as e:
    st.error(f"Could not load artifacts from `{ARTIFACT_DIR}`. Ensure Cell 6 ran successfully.\n\nError: {e}")
    st.stop()

# Headline numbers come from the notebook's exported metadata, so they always match what was measured.
_m = meta.get("metrics", {})
_c, _r = _m.get("cwru", {}), _m.get("rul", {})
_lines = ["Dual-stage predictive maintenance: fault diagnosis trained on **CWRU** and remaining-life "
          "estimation trained on **NASA IMS** (two different machines)."]
try:
    if _c:
        _lines.append(f"**Fault classifier:** {_c['accuracy_unseen_fault_size']*100:.1f}% accuracy and "
                      f"{_c['f1_macro_unseen_fault_size']:.2f} macro-F1 on fault sizes it never saw in training "
                      f"(weakest class: {_c['weakest_class']}, recall {_c['weakest_class_recall']:.2f}).")
    if _r:
        _verdict = "beats" if _r.get("beats_baseline") else "does not beat"
        _lines.append(f"**RUL model:** final-40-hour error {_r['final_40h_mae']:.1f} h vs "
                      f"{_r['best_baseline_final_40h_mae']:.1f} h for the best naive baseline, so it {_verdict} the baseline "
                      f"({_r['validation']}).")
except KeyError:
    pass
st.markdown("  \n".join(_lines))

# ------------------------------------------------------------------------------
# Feature Extraction Helpers
# ------------------------------------------------------------------------------
def extract_signal_features(sig: np.ndarray, fs: int = 12000) -> dict:
    sig = sig.astype(np.float64)
    sig = sig - np.mean(sig)
    rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-12)
    peak = float(np.max(np.abs(sig)))
    std = float(np.std(sig) + 1e-12)
    kurt = float(kurtosis(sig, fisher=True))
    skw = float(skew(sig))
    crest = float(peak / rms)
    shape = float(rms / (np.mean(np.abs(sig)) + 1e-12))
    impulse = float(peak / (np.mean(np.abs(sig)) + 1e-12))
    p2p = float(np.ptp(sig))

    # Spectral features
    fft_vals = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    spec_energy = float(np.sum(fft_vals ** 2))
    dom_freq = float(freqs[np.argmax(fft_vals)]) if len(freqs) > 0 else 0.0
    spec_centroid = float(np.sum(freqs * fft_vals) / (np.sum(fft_vals) + 1e-12))

    return {
        "rms": rms,
        "std": std,
        "peak": peak,
        "p2p": p2p,
        "kurtosis": kurt,
        "skewness": skw,
        "crest_factor": crest,
        "shape_factor": shape,
        "impulse_factor": impulse,
        "dominant_freq": dom_freq,
        "spectral_centroid": spec_centroid,
        "spectral_energy": spec_energy,
    }

CWRU_WINDOW = 2048      # training CSV: feature_time_48k_2048_load_1.csv
MAX_WINDOWS = 500

def cwru_window_features(sig: np.ndarray, win: int = CWRU_WINDOW) -> pd.DataFrame:
    """Reproduce the training features EXACTLY, per 2048-sample window:
    no mean removal, crest = max/rms (signed max), form = rms/mean (signed mean),
    Fisher kurtosis."""
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig) // win
    if n == 0:
        sig = np.pad(sig, (0, win - len(sig)), mode="edge"); n = 1
    X = sig[: n * win].reshape(n, win)
    if n > MAX_WINDOWS:                       # evenly subsample very long files
        X = X[np.linspace(0, n - 1, MAX_WINDOWS).astype(int)]
    rms = np.sqrt(np.mean(X ** 2, axis=1)) + 1e-12
    mean = X.mean(axis=1)
    mean = np.where(np.abs(mean) < 1e-12, 1e-12, mean)
    return pd.DataFrame({
        "rms": rms,
        "kurtosis": kurtosis(X, axis=1, fisher=True),
        "crest": X.max(axis=1) / rms,
        "form": rms / mean,
    })

def envelope_window_features(sig: np.ndarray, fs: int, win: int, rpm: float) -> pd.DataFrame:
    """Envelope-spectrum features, computed by the SAME module the notebook trained with."""
    import bearing_features as bf
    from scipy.signal import resample_poly
    from math import gcd
    sig = np.asarray(sig, dtype=np.float64)
    if int(fs) != bf.FS:                      # the model was trained on 48 kHz data
        g = gcd(int(fs), bf.FS)
        sig = resample_poly(sig, bf.FS // g, int(fs) // g)
    if len(sig) < win:
        sig = np.pad(sig, (0, win - len(sig)), mode="edge")
    starts = list(range(0, len(sig) - win + 1, win))
    if len(starts) > 100:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, 100).astype(int)]
    return pd.DataFrame([bf.window_features(sig[s:s + win], bf.FS, rpm) for s in starts])

def build_cwru_matrix(win_feats: pd.DataFrame, expected_cols: list) -> np.ndarray:
    missing = [c for c in expected_cols if c not in win_feats.columns]
    if missing:
        raise KeyError(f"Feature(s) {missing} expected by the model are not computed in the app.")
    return win_feats[expected_cols].to_numpy(dtype=np.float64)

def build_ims_vector(rms_ratio: float, kurt_ratio: float, delta_ratio: float, expected_cols: list) -> np.ndarray:
    mapping = {
        "rms": rms_ratio,
        "kurtosis": kurt_ratio,
        "rms_roll": rms_ratio,
        "kurt_roll": kurt_ratio,
        "rms_cummax": max(1.0, rms_ratio),
        "rms_delta": delta_ratio,
    }
    row = [mapping[col] for col in expected_cols]
    return np.array(row, dtype=np.float64).reshape(1, -1)

# ------------------------------------------------------------------------------
# Sidebar: Input Mode & Healthy Baseline Calibration
# ------------------------------------------------------------------------------
st.sidebar.header("1. Input Source")
mode = st.sidebar.radio(
    "Choose data source:",
    ["Demo: Real CWRU Samples", "Upload Audio (.mp3/.wav) or Signal (.csv/.npy)"]
)

st.sidebar.header("2. Machine Baseline Calibration")
baseline_rms = st.sidebar.number_input("Healthy Baseline RMS", min_value=0.0001, value=0.0800, format="%.4f")
baseline_kurt = st.sidebar.number_input("Healthy Baseline Kurtosis", min_value=0.1000, value=3.0000, format="%.4f")

# ------------------------------------------------------------------------------
# Main Input Handling
# ------------------------------------------------------------------------------
signal = None
fs = 12000

if mode == "Demo: Real CWRU Samples":
    st.subheader("🎛️ Real CWRU Bearing Recordings")
    DEMO_DIR = os.path.join(ARTIFACT_DIR, "demo_samples")
    DEMO = {
        "Normal bearing": "normal.npy",
        "Ball fault (0.021\")": "ball.npy",
        "Inner race fault (0.021\")": "inner.npy",
        "Outer race fault (0.021\")": "outer.npy",
    }
    choice = st.selectbox("Select a recorded bearing condition:", list(DEMO))
    st.caption("Real drive-end accelerometer snippets from CWRU (48 kHz, load 1 hp). "
               "The true condition is the dropdown choice - compare it with the model's diagnosis below.")
    signal = np.load(os.path.join(DEMO_DIR, DEMO[choice])).astype(np.float64)
    fs = 48000
else:
    uploaded = st.file_uploader(
        "Upload bearing recording (.mp3, .wav, .csv, or .npy)",
        type=["mp3", "wav", "csv", "npy"]
    )
    if uploaded is not None:
        ext = uploaded.name.split(".")[-1].lower()
        if ext == "wav":
            fs, data = wavfile.read(uploaded)
            if data.ndim > 1:
                data = data[:, 0]
            signal = data.astype(np.float64) / (np.max(np.abs(data)) + 1e-12) * 0.25
        elif ext == "mp3":
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_in:
                tmp_in.write(uploaded.read())
                tmp_mp3 = tmp_in.name
            tmp_wav = tmp_mp3 + ".wav"
            ffmpeg_bin = "ffmpeg"   # installed on the server via packages.txt
            try:
                subprocess.run(
                    [ffmpeg_bin, "-y", "-i", tmp_mp3, "-ar", "12000", "-ac", "1", tmp_wav],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
                )
                fs, data = wavfile.read(tmp_wav)
                signal = data.astype(np.float64) / (np.max(np.abs(data)) + 1e-12) * 0.25
            finally:
                if os.path.exists(tmp_mp3):
                    os.remove(tmp_mp3)
                if os.path.exists(tmp_wav):
                    os.remove(tmp_wav)
        elif ext == "npy":
            signal = np.load(uploaded).flatten().astype(np.float64)
            fs = int(st.number_input("Sampling rate of this file (Hz)", min_value=1000, max_value=200000,
                                     value=48000, step=1000,
                                     help="CWRU recordings are 48000 Hz. Set the real rate for your own data."))
        elif ext == "csv":
            df_up = pd.read_csv(uploaded)
            num_cols = df_up.select_dtypes(include=[np.number]).columns
            signal = df_up[num_cols[0]].dropna().values.astype(np.float64)
            fs = int(st.number_input("Sampling rate of this file (Hz)", min_value=1000, max_value=200000,
                                     value=48000, step=1000,
                                     help="CWRU recordings are 48000 Hz. Set the real rate for your own data."))

if signal is None:
    st.info("Upload an `.mp3`, `.wav`, `.csv`, or `.npy` recording above—or switch to **Demo: Real CWRU Samples** in the sidebar.")
    st.stop()


# ------------------------------------------------------------------------------
# Inference Pipeline
# ------------------------------------------------------------------------------
feats = extract_signal_features(signal, fs=fs)

# 1. Fault Classification (CWRU Random Forest) - per-window, then aggregated
if meta.get("cwru_feature_type") == "envelope":
    if fs < 22000:
        st.warning(f"This recording is sampled at {fs} Hz. The fault classifier uses the 2-10 kHz resonance band "
                   "of 48 kHz CWRU data, so its diagnosis is not reliable for this file.")
    win_feats = envelope_window_features(signal, fs, int(meta["cwru_window"]), float(meta.get("cwru_rpm") or 1772))
else:
    win_feats = cwru_window_features(signal)
X_cwru = build_cwru_matrix(win_feats, meta["cwru_features"])
X_cwru_s = cwru_scaler.transform(X_cwru)
win_probs = cwru_clf.predict_proba(X_cwru_s)
fault_probs = win_probs.mean(axis=0)
fault_idx = int(np.argmax(fault_probs))
fault_label = cwru_le.inverse_transform([cwru_clf.classes_[fault_idx]])[0]
win_votes = pd.Series(cwru_le.inverse_transform(cwru_clf.classes_[win_probs.argmax(axis=1)])).value_counts(normalize=True)

# 2. Remaining Useful Life Estimation (NASA IMS Regressor)
rms_ratio = feats["rms"] / (baseline_rms + 1e-8)
kurt_ratio = max(0.5, abs(feats["kurtosis"] + 3.0) / (baseline_kurt + 1e-8))
delta_ratio = max(0.0, (rms_ratio - 1.0) * 0.05)

X_ims = build_ims_vector(rms_ratio, kurt_ratio, delta_ratio, meta["ims_features"])
X_ims_s = ims_scaler.transform(X_ims)
rul_pred = float(np.clip(ims_reg.predict(X_ims_s)[0], 0.0, meta["max_rul_cap"]))

# ------------------------------------------------------------------------------
# Dashboard Output
# ------------------------------------------------------------------------------
st.divider()
col1, col2, col3, col4 = st.columns(4)

col1.metric("Diagnosed Condition", str(fault_label))
col2.metric("Classifier Confidence", f"{np.max(fault_probs) * 100:.1f}%")
col3.metric(f"Estimated RUL (capped {meta['max_rul_cap']:g}h)", f"{rul_pred:.1f} hrs")
col4.metric("Vibration Severity (vs Baseline)", f"{rms_ratio:.2f}x")

if _r and not _r.get("beats_baseline", True):
    st.info("RUL is **indicative only**: in validation, this model did not beat a naive baseline "
            f"({_r.get('best_baseline')}). Use the fault diagnosis as the primary result.")

is_fault = (fault_label != "Normal") and (np.max(fault_probs) >= 0.5)
if mode == "Demo: Real CWRU Samples":
    # RUL/severity come from NASA IMS scaling and are not meaningful for CWRU lab data
    if is_fault:
        st.warning(f"⚠️ **FAULT DETECTED:** {fault_label} signature ({np.max(fault_probs)*100:.0f}% confidence).")
    else:
        st.success("✅ **HEALTHY / STABLE:** No fault signature detected.")
    st.caption("RUL and severity are calibrated for NASA IMS run-to-failure data, so treat them as indicative only for CWRU samples.")
elif rul_pred <= 12.0 or rms_ratio >= 3.2:
    st.error("🚨 **CRITICAL ALERT:** Imminent bearing failure detected. Schedule immediate shutdown and replacement.")
elif rul_pred <= 35.0 or rms_ratio >= 1.8 or is_fault:
    st.warning("⚠️ **MAINTENANCE WARNING:** Fault signature or progressive wear detected. Plan bearing replacement within next maintenance window.")
else:
    st.success("✅ **HEALTHY / STABLE:** Bearing vibration is within normal operating limits.")

c_left, c_right = st.columns([1.4, 1])

with c_left:
    st.subheader("📈 Vibration Waveform Snapshot")
    preview_len = min(1500, len(signal))
    st.line_chart(pd.DataFrame({"Amplitude": signal[:preview_len]}))

with c_right:
    st.subheader("📊 Fault Class Probabilities")
    prob_df = pd.DataFrame({
        "Fault Class": cwru_le.classes_,
        "Probability (%)": np.round(fault_probs * 100, 2)
    }).sort_values("Probability (%)", ascending=False)
    st.bar_chart(prob_df.set_index("Fault Class"))
    st.caption(f"Based on {len(win_feats)} windows of {meta.get('cwru_window', CWRU_WINDOW)} samples. "
               "Window votes: " + ", ".join(f"{k} {v:.0%}" for k, v in win_votes.items()))