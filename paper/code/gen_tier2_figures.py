"""
Generate figures for Tier 2 experiments from tier2_results.json.

Produces:
  - noise_robustness.pdf/png  — Bar chart of accuracy vs SNR level
  - learning_curve.pdf/png    — Line plot of accuracy vs training fraction
  - attention_entropy.pdf/png — Bar chart of per-class attention entropy

Usage:
    cd paper/code
    python3 gen_tier2_figures.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "tier2_results.json")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Style settings
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
})


def plot_noise_robustness(data):
    """Bar chart: accuracy at Clean, 30dB, 20dB, 10dB SNR."""
    labels = list(data.keys())
    means = [data[k]["acc_mean"] for k in labels]
    stds = [data[k]["acc_std"] for k in labels]

    fig, ax = plt.subplots(figsize=(4.5, 3))
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors,
                  edgecolor="black", linewidth=0.5, zorder=3)

    # Add value labels on bars
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.3,
                f"{m:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Test-Time Noise Level")
    ax.set_ylim(min(means) - 10, 102)
    ax.set_title("Noise Robustness (BiLSTM-Attn H=128)")
    fig.tight_layout()

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(FIGURES_DIR, f"noise_robustness.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print("  Saved noise_robustness.pdf/png")


def plot_learning_curve(data):
    """Line plot: accuracy vs training data fraction."""
    fracs = []
    means = []
    stds = []
    for k, v in data.items():
        fracs.append(v["frac"])
        means.append(v["acc_mean"])
        stds.append(v["acc_std"])

    fracs = np.array(fracs)
    means = np.array(means)
    stds = np.array(stds)

    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.fill_between(fracs * 100, means - stds, means + stds,
                    alpha=0.2, color="#3498db")
    ax.plot(fracs * 100, means, "o-", color="#2c3e50", linewidth=2,
            markersize=7, markerfacecolor="#3498db", markeredgecolor="#2c3e50",
            zorder=5)

    for f, m, s in zip(fracs, means, stds):
        ax.annotate(f"{m:.1f}%", (f * 100, m),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8, fontweight="bold")

    ax.set_xlabel("Training Data (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Learning Curve (BiLSTM-Attn H=128)")
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_ylim(min(means) - 5, 102)
    fig.tight_layout()

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(FIGURES_DIR, f"learning_curve.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print("  Saved learning_curve.pdf/png")


def plot_attention_entropy(data):
    """Bar chart: per-class normalized attention entropy."""
    class_names = ["Engraving", "Off", "Idle", "EndMill", "DeepMill"]
    entropies = [data[c]["normalized_entropy"] for c in class_names]

    fig, ax = plt.subplots(figsize=(4.5, 3))
    colors = ["#e74c3c", "#95a5a6", "#3498db", "#2ecc71", "#f39c12"]
    bars = ax.bar(class_names, entropies, color=colors,
                  edgecolor="black", linewidth=0.5, zorder=3)

    for bar, e in zip(bars, entropies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{e:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8,
               label="Uniform ($H_{max}$)", zorder=2)
    ax.set_ylabel("Normalized Entropy ($H / H_{max}$)")
    ax.set_title("Class-Conditional Attention Entropy")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    fig.tight_layout()

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(FIGURES_DIR, f"attention_entropy.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print("  Saved attention_entropy.pdf/png")


def main():
    print("Loading tier2_results.json...")
    with open(RESULTS_PATH, "r") as f:
        results = json.load(f)

    print("Generating figures...")
    plot_noise_robustness(results["noise_robustness"])
    plot_learning_curve(results["learning_curve"])
    plot_attention_entropy(results["attention_entropy"])
    print("Done.")


if __name__ == "__main__":
    main()
