"""Regenerate Fig. 1 (raw six-channel signals per state) with improved
readability (Reviewer 2, comment 4) and an annotation of the sporadic
gyroscope-Z readout artifact in the Off state.

Wide 2x3 layout for legibility. Reads sensor_data CSVs directly.
"""
import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 12,
    "axes.labelsize": 12, "axes.titlesize": 13,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 11, "lines.linewidth": 1.4,
    "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})

HERE = os.path.dirname(__file__)
DATA = os.path.abspath(os.path.join(HERE, "..", "..", "sensor_data"))
OUT = os.path.join(HERE, "..", "figures")

# class prefix -> display name (matches data_loader CLASS_MAP)
CLASSES = [("on_", "Engraving"), ("off_", "Off"), ("idle_", "Idle"),
           ("endmill_", "End Mill"), ("endmill2_", "Deep Mill")]
CH = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z"]
CH_LABEL = ["$a_x$", "$a_y$", "$a_z$", r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
N = 200  # first 200 time steps


def first_file(prefix):
    if prefix == "endmill_":
        fs = [f for f in sorted(glob.glob(os.path.join(DATA, "*.csv")))
              if os.path.basename(f).lower().startswith("endmill")
              and not os.path.basename(f).lower().startswith("endmill2")]
    else:
        fs = sorted(glob.glob(os.path.join(DATA, prefix + "*.csv")))
        if not fs:  # endmill2 etc.
            fs = [f for f in sorted(glob.glob(os.path.join(DATA, "*.csv")))
                  if os.path.basename(f).lower().startswith(prefix)]
    return fs[0]


fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.0), sharex=True)
axes = axes.ravel()

for k, (prefix, name) in enumerate(CLASSES):
    ax = axes[k]
    df = pd.read_csv(first_file(prefix))
    t = np.arange(min(N, len(df)))
    for c, lbl, col in zip(CH, CH_LABEL, COLORS):
        v = df[c].values[:N]
        ls = "-" if c.startswith("Accel") else "--"
        ax.plot(t, v, ls, color=col, label=lbl, linewidth=1.4)
    ax.set_title(name, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if k % 3 == 0:
        ax.set_ylabel("Sensor reading")
    if k >= 2:
        ax.set_xlabel("Time step $t$")
    # Annotate the sporadic gyro-Z readout artifact in the Off panel.
    if name == "Off":
        gz = df["Gyro_Z"].values[:N]
        i = int(np.argmax(np.abs(gz - np.median(gz))))
        if abs(gz[i]) > 5:
            ax.annotate("gyro-$\\omega_z$ readout\nartifact (see text)",
                        xy=(i, gz[i]), xytext=(i - 70, gz[i] * 0.65),
                        fontsize=8.5, color="#8c564b",
                        arrowprops=dict(arrowstyle="->", color="#8c564b", lw=1.2))

# legend in the 6th (empty) cell
axes[5].axis("off")
handles, labels = axes[0].get_legend_handles_labels()
axes[5].legend(handles, labels, loc="center", ncol=2, frameon=False,
               title="Channels (solid = accel, dashed = gyro)", title_fontsize=10)

plt.tight_layout()
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"sensor_signals.{ext}"))
print("Saved figures/sensor_signals.pdf/png  (representative Off file: %s)"
      % os.path.basename(first_file("off_")))
