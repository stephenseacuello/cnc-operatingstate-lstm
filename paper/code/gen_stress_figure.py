"""Generate the two-panel 'model divergence under stress' figure for the revision.

Panel (a): accuracy vs. training-data fraction.
Panel (b): accuracy vs. additive-noise SNR.

Reads ../results/stress_tests.json (produced by run_stress_tests.py).
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Readable publication style (also the G1 readability baseline).
plt.rcParams.update({
    "font.family": "serif", "font.size": 12,
    "axes.labelsize": 13, "axes.titlesize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 9.5,
    "lines.linewidth": 2.0, "lines.markersize": 5,
    "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results", "stress_tests.json")
OUT = os.path.join(HERE, "..", "figures")

with open(RES) as f:
    d = json.load(f)
ld = d["lowdata_summary"]
nz = d["noise_summary"]

# Consistent model order / styling; highlight the proposed model.
ORDER = ["Random Forest", "SVM (RBF)", "1D CNN", "Transformer Enc.",
         "Vanilla BiLSTM", "BiLSTM-Attn (H=32)", "BiLSTM-Attn (H=128)"]
STYLE = {
    "Random Forest":        ("#1b9e77", "o", "-"),
    "SVM (RBF)":            ("#d95f02", "s", "-"),
    "1D CNN":               ("#7570b3", "^", "-"),
    "Transformer Enc.":     ("#e7298a", "D", "-"),
    "Vanilla BiLSTM":       ("#66a61e", "v", "--"),
    "BiLSTM-Attn (H=32)":   ("#e6ab02", "P", "--"),
    "BiLSTM-Attn (H=128)":  ("#111111", "*", "-"),  # proposed: bold black
}

fracs = [5, 10, 25, 50, 100]
snr_keys = ["clean", "20", "10", "5", "0"]
snr_x = [0, 1, 2, 3, 4]
snr_labels = ["clean", "20", "10", "5", "0"]

fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.2, 2.5))

for m in ORDER:
    c, mk, ls = STYLE[m]
    lw = 3.0 if "H=128" in m else 2.0
    z = 5 if "H=128" in m else 3
    ya = [ld[m][str(fr)][0] for fr in fracs]
    axa.plot(fracs, ya, color=c, marker=mk, linestyle=ls, linewidth=lw, zorder=z,
             label=m, markeredgecolor="white", markeredgewidth=0.4)
    yb = [nz[m][k][0] for k in snr_keys]
    axb.plot(snr_x, yb, color=c, marker=mk, linestyle=ls, linewidth=lw, zorder=z,
             label=m, markeredgecolor="white", markeredgewidth=0.4)

axa.set_xlabel("Training-data fraction (%)")
axa.set_ylabel("Accuracy (%)")
axa.set_xticks(fracs)
axa.set_title("(a) Data scarcity")
axa.set_ylim(55, 102)
axa.grid(True, alpha=0.3)

axb.set_xlabel("Test SNR (dB)")
axb.set_ylabel("Accuracy (%)")
axb.set_xticks(snr_x)
axb.set_xticklabels(snr_labels)
axb.set_title("(b) Measurement noise")
axb.axhline(20, color="gray", ls=":", lw=1.2)
axb.text(0.05, 22, "chance", color="gray", fontsize=9)
axb.set_ylim(10, 105)
axb.grid(True, alpha=0.3)

for ax in (axa, axb):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# Single shared legend below.
handles, labels = axa.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.13))
plt.tight_layout()
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"stress_tests.{ext}"))
print("Saved figures/stress_tests.pdf/png")
