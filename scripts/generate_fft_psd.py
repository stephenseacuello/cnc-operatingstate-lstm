#!/usr/bin/env python3
"""
Generate publication-quality FFT Power Spectral Density figure for
CNC operating state classification paper.

Computes Welch PSD of the Accel_Z channel for one representative sample
per class and plots 5 vertically-stacked subplots with shared axes.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.signal import welch

# ── Configuration ──────────────────────────────────────────────────────
FS = 9.53  # effective sampling rate in Hz (500 samples / ~52.4 s)
# Resolve paths relative to the repository so a fresh clone works anywhere.
# Override with the SENSOR_DATA_DIR / FIGURES_DIR environment variables.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.abspath(
    os.environ.get("SENSOR_DATA_DIR", os.path.join(_REPO_ROOT, "sensor_data"))
)
OUT_DIR = os.path.abspath(
    os.environ.get("FIGURES_DIR", os.path.join(_REPO_ROOT, "paper", "figures"))
)
COLUMN = "Accel_Z"

# Class definitions: prefix pattern -> display label
CLASSES = [
    ("off_Sensor_*.csv",       "Off",            DATA_DIR),
    ("idle_Sensor_*.csv",      "Idle",           DATA_DIR),
    ("on_Sensor_*.csv",        "Engraving",      DATA_DIR),
    ("endmill_Sensor_*.csv",   "End Mill",       DATA_DIR),
    ("endmill2_*.csv",         "Deep Mill",      DATA_DIR),
]

# Professional colour palette (colour-blind friendly, muted tones)
COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

# ── Matplotlib style ──────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "font.size":         12,
    "axes.labelsize":    12,
    "axes.titlesize":    13,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "axes.linewidth":    0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "legend.fontsize":   10,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype":      42,   # TrueType fonts in PDF (editable text)
    "ps.fonttype":       42,
})


def load_representative(pattern, search_dir):
    """Return first CSV matching *pattern* in *search_dir*."""
    # Also look in subdirectories for endmill2
    matches = sorted(glob.glob(os.path.join(search_dir, pattern)))
    if not matches:
        # Try subdirectory (endmill2 lives in its own folder too)
        matches = sorted(glob.glob(os.path.join(search_dir, "endmill2", pattern)))
    if not matches:
        raise FileNotFoundError(
            f"No files matching {pattern} in {search_dir}"
        )
    return pd.read_csv(matches[0])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Compute PSD for every class ───────────────────────────────────
    psd_data = []
    for pattern, label, search_dir in CLASSES:
        df = load_representative(pattern, search_dir)
        signal = df[COLUMN].values

        # Welch PSD: Hann window, 128-point segments, 50 % overlap
        freqs, pxx = welch(
            signal, fs=FS, window="hann",
            nperseg=128, noverlap=64, scaling="density"
        )
        psd_data.append((freqs, pxx, label))

    # ── Global y-limits for fair comparison ───────────────────────────
    all_pxx = np.concatenate([p for _, p, _ in psd_data])
    y_max = np.max(all_pxx) * 1.15  # 15 % headroom

    # ── Build figure: 2x3 grid (matches Fig. 2 layout/size) ───────────
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.0), sharex=True, sharey=True)
    axes = axes.ravel()
    for k, ((freqs, pxx, label), color) in enumerate(zip(psd_data, COLORS)):
        ax = axes[k]
        ax.fill_between(freqs, pxx, alpha=0.3, color=color, linewidth=0)
        ax.plot(freqs, pxx, color=color, linewidth=1.6)
        ax.set_ylim(0, y_max)
        ax.set_xlim(0, FS / 2)
        ax.set_title(label, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if k % 3 == 0:
            ax.set_ylabel("PSD (g$^2$/Hz)")
        if k >= 2:
            ax.set_xlabel("Frequency (Hz)")
    axes[5].axis("off")
    fig.tight_layout()

    # ── Save ──────────────────────────────────────────────────────────
    for ext in ("pdf", "png"):
        path = os.path.join(OUT_DIR, f"fft_psd.{ext}")
        fig.savefig(path)
        print(f"Saved {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
