"""
Data loader for CNC Operating State Classification.
Loads raw sensor CSVs, applies sliding-window segmentation, and provides
train/val/test splits or k-fold cross-validation iterators.
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from scipy import stats as scipy_stats

# ── Class mapping ────────────────────────────────────────────────────────────
CLASS_MAP = {
    "on": 0,        # Engraving
    "off": 1,
    "idle": 2,
    "endmill": 3,   # End Milling
    "endmill2": 4,  # Deep End Milling
}
CLASS_NAMES = ["Engraving", "Off", "Idle", "EndMill", "DeepMill"]

# ── Feature channel definitions for ablation studies ─────────────────────────
CHANNEL_NAMES = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z"]

ABLATION_CONFIGS = {
    "all":        [0, 1, 2, 3, 4, 5],   # All 6 channels
    "accel_only": [0, 1, 2],             # Accelerometer only
    "gyro_only":  [3, 4, 5],             # Gyroscope only
    "z_axes":     [2, 5],                # Z-axis accel + gyro (cutting direction)
    "az_only":    [2],                   # Single best channel (Z-accel)
    "no_az":      [0, 1, 3, 4, 5],      # Remove most important channel
}


def _classify_file(filename: str) -> int:
    """Determine class label from CSV filename prefix."""
    basename = os.path.basename(filename).lower()
    if basename.startswith("endmill2"):
        return CLASS_MAP["endmill2"]
    elif basename.startswith("endmill"):
        return CLASS_MAP["endmill"]
    elif basename.startswith("on_"):
        return CLASS_MAP["on"]
    elif basename.startswith("off_"):
        return CLASS_MAP["off"]
    elif basename.startswith("idle_"):
        return CLASS_MAP["idle"]
    else:
        raise ValueError(f"Cannot classify file: {filename}")


def load_raw_data(data_dir: str):
    """
    Load all CSV files and return per-sample arrays.

    Returns
    -------
    samples : list of np.ndarray, each shape (n_timesteps, 6)
    labels  : np.ndarray of int, shape (n_samples,)
    """
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    samples = []
    labels = []
    for f in csv_files:
        label = _classify_file(f)
        df = pd.read_csv(f)
        # Select only the 6 sensor columns
        cols = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z"]
        data = df[cols].values.astype(np.float32)
        samples.append(data)
        labels.append(label)

    return samples, np.array(labels, dtype=np.int64)


def create_sliding_windows(samples, labels, window_size=100, stride=50):
    """
    Segment each sample into overlapping sliding windows.

    Parameters
    ----------
    samples : list of np.ndarray, each (n_timesteps, n_channels)
    labels  : np.ndarray (n_samples,)
    window_size : int
    stride : int

    Returns
    -------
    X : np.ndarray (n_windows, window_size, n_channels)
    y : np.ndarray (n_windows,)
    sample_ids : np.ndarray (n_windows,) — which original sample each window came from
    """
    windows = []
    window_labels = []
    window_sample_ids = []

    for i, (sample, label) in enumerate(zip(samples, labels)):
        n_steps = sample.shape[0]
        for start in range(0, n_steps - window_size + 1, stride):
            windows.append(sample[start : start + window_size])
            window_labels.append(label)
            window_sample_ids.append(i)

    X = np.stack(windows, axis=0)
    y = np.array(window_labels, dtype=np.int64)
    sample_ids = np.array(window_sample_ids, dtype=np.int64)
    return X, y, sample_ids


def select_channels(X, ablation="all"):
    """Select a subset of channels for ablation study."""
    channels = ABLATION_CONFIGS[ablation]
    return X[:, :, channels]


def extract_handcrafted_features(X):
    """
    Extract statistical and frequency-domain features per window for classical ML.

    Parameters
    ----------
    X : np.ndarray (n_windows, window_size, n_channels)

    Returns
    -------
    features : np.ndarray (n_windows, n_features)
    feature_names : list of str
    """
    n_windows, window_size, n_channels = X.shape
    feature_list = []
    feature_names = []

    for ch in range(n_channels):
        ch_name = CHANNEL_NAMES[ch] if ch < len(CHANNEL_NAMES) else f"ch{ch}"
        data = X[:, :, ch]  # (n_windows, window_size)

        # Time-domain features
        feat_mean = np.mean(data, axis=1)
        feat_std = np.std(data, axis=1)
        feat_rms = np.sqrt(np.mean(data ** 2, axis=1))
        feat_ptp = np.ptp(data, axis=1)  # peak-to-peak
        feat_skew = scipy_stats.skew(data, axis=1)
        feat_kurt = scipy_stats.kurtosis(data, axis=1)

        # Frequency-domain features
        fft_vals = np.abs(np.fft.rfft(data, axis=1))
        freqs = np.fft.rfftfreq(window_size, d=1.0 / 9.53)
        feat_dominant_freq = freqs[np.argmax(fft_vals[:, 1:], axis=1) + 1]  # skip DC
        feat_spectral_energy = np.sum(fft_vals ** 2, axis=1)

        features_ch = np.column_stack([
            feat_mean, feat_std, feat_rms, feat_ptp,
            feat_skew, feat_kurt, feat_dominant_freq, feat_spectral_energy
        ])
        feature_list.append(features_ch)

        for fname in ["mean", "std", "rms", "ptp", "skew", "kurt", "dom_freq", "spec_energy"]:
            feature_names.append(f"{ch_name}_{fname}")

    result = np.hstack(feature_list)
    # Replace NaN/Inf from degenerate windows (e.g., constant signal)
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return result, feature_names


def get_kfold_splits(y, n_splits=5, seed=42):
    """
    Generate stratified k-fold split indices.

    Yields (train_idx, test_idx) tuples.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in skf.split(np.zeros(len(y)), y):
        yield train_idx, test_idx


def get_train_val_test_split(n_samples, labels, train_ratio=0.7, val_ratio=0.1, seed=42):
    """
    Stratified train/val/test split.

    Returns train_idx, val_idx, test_idx.
    """
    from sklearn.model_selection import train_test_split

    # First split: train+val vs test
    test_ratio = 1.0 - train_ratio - val_ratio
    train_val_idx, test_idx = train_test_split(
        np.arange(n_samples), test_size=test_ratio,
        stratify=labels, random_state=seed
    )
    # Second split: train vs val (from train+val)
    val_relative = val_ratio / (train_ratio + val_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_relative,
        stratify=labels[train_val_idx], random_state=seed
    )
    return train_idx, val_idx, test_idx


if __name__ == "__main__":
    DATA_DIR = os.path.abspath(os.environ.get("SENSOR_DATA_DIR", "../../sensor_data"))
    print("Loading raw data...")
    samples, labels = load_raw_data(DATA_DIR)
    print(f"  Loaded {len(samples)} samples, class distribution: {np.bincount(labels)}")

    print("Creating sliding windows (T=100, stride=50)...")
    X, y, sids = create_sliding_windows(samples, labels, window_size=100, stride=50)
    print(f"  Windows: {X.shape}, Labels: {y.shape}")
    print(f"  Class distribution: {np.bincount(y)}")

    print("Extracting handcrafted features...")
    feats, fnames = extract_handcrafted_features(X)
    print(f"  Features: {feats.shape} ({len(fnames)} features)")
    print(f"  Feature names: {fnames[:8]}...")

    print("\nAblation channel counts:")
    for name, channels in ABLATION_CONFIGS.items():
        Xa = select_channels(X, name)
        print(f"  {name:12s}: {Xa.shape[2]} channels → {[CHANNEL_NAMES[c] for c in channels]}")
