"""
Generate publication-quality figures from full-capacity GPU results.

Run this AFTER run_fullcapacity_cv.py finishes. It reads the JSON results
and produces PDF/PNG figures ready to drop into the LaTeX paper.

Usage:
    python gen_paper_figures.py --results_dir ../results --output_dir ../figures \
        --data_dir ../../sensor_data
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from models import LSTMAttention
from data_loader import load_raw_data, create_sliding_windows, CHANNEL_NAMES

# Publication style (font sizes/line widths bumped for readability; Reviewer 2.4)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 1.8,
    "axes.linewidth": 0.9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

CLASS_NAMES = ["Engraving", "Off", "Idle", "EndMill", "DeepMill"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, default="../results")
    p.add_argument("--output_dir", type=str, default="../figures")
    p.add_argument("--data_dir", type=str, default=None,
                   help="Path to sensor_data/ (needed for feature_importance and t-SNE)")
    return p.parse_args()


def load_results(results_dir):
    path = os.path.join(results_dir, "full_results.json")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run run_fullcapacity_cv.py first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def plot_model_comparison(cv_results, output_dir):
    """Bar chart comparing all models."""
    models = [r["model"] for r in cv_results]
    accs = [r["acc_mean"] * 100 for r in cv_results]
    stds = [r["acc_std"] * 100 for r in cv_results]

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    colors = sns.color_palette("Set2", len(models))
    bars = ax.bar(range(len(models)), accs, yerr=stds, capsize=3,
                  color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(max(0, min(accs) - 15), 102)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{acc:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"model_comparison.{ext}"))
    plt.close()
    print("  Saved model_comparison")


def plot_confusion_matrix(cv_results, output_dir):
    """Confusion matrix from the full-capacity model (last in list)."""
    fullcap = cv_results[-1]
    cm = np.array(fullcap["confusion_matrix"])

    # Normalize to percentages
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, linecolor="gray",
                cbar_kws={"label": "Recall (%)"}, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("BiLSTM-Attn (H=128, L=2)")
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"confusion_matrix.{ext}"))
    plt.close()
    print("  Saved confusion_matrix")


def plot_training_curves(seed_results, output_dir):
    """Training curves from the seed=42 run."""
    # Use the first seed result (seed=42)
    history = seed_results[0].get("history", None)
    if history is None:
        print("  SKIP training_curves (no history in results)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.5))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-", label="Train", linewidth=1.8)
    ax1.plot(epochs, history["val_loss"], "r--", label="Val", linewidth=1.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(frameon=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "b-", label="Train", linewidth=1.8)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "r--", label="Val", linewidth=1.8)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend(frameon=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"training_curves.{ext}"))
    plt.close()
    print("  Saved training_curves")


def plot_ablation(results_dir, output_dir):
    """Ablation study bar chart."""
    abl_path = os.path.join(results_dir, "ablation_fullcap_detail.json")
    if not os.path.exists(abl_path):
        print("  SKIP ablation_study (no ablation results)")
        return

    with open(abl_path) as f:
        ablation = json.load(f)

    configs = [r["config"] for r in ablation]
    accs = [r["acc_mean"] * 100 for r in ablation]
    stds = [r["acc_std"] * 100 for r in ablation]

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    colors = sns.color_palette("viridis", len(configs))
    bars = ax.barh(range(len(configs)), accs, xerr=stds, capsize=3,
                   color=colors, edgecolor="black", linewidth=0.5)

    ax.set_yticks(range(len(configs)))
    ax.set_yticklabels(configs, fontsize=10)
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(max(0, min(accs) - 15), 102)
    ax.invert_yaxis()

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{acc:.1f}%", ha="left", va="center", fontsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"ablation_study.{ext}"))
    plt.close()
    print("  Saved ablation_study")


def load_fullcap_model(results_dir):
    """Load the saved H=128,L=2 checkpoint."""
    ckpt_path = os.path.join(results_dir, "best_model_fullcap.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = LSTMAttention(
        n_channels=6, n_classes=5,
        hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
        dropout=cfg["dropout"]
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def prepare_test_data(data_dir):
    """Load sensor data, window it, and return normalized test split (fold 0)."""
    samples, labels = load_raw_data(data_dir)
    X, y, _ = create_sliding_windows(samples, labels, window_size=100, stride=50)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(iter(skf.split(X.reshape(len(X), -1), y)))

    n, t, c = X.shape
    scaler = StandardScaler()
    scaler.fit(X[train_idx].reshape(-1, c))
    X_test_n = scaler.transform(X[test_idx].reshape(-1, c)).reshape(-1, t, c)
    return X_test_n, y[test_idx]


def plot_feature_importance(model, X_test, y_test, output_dir):
    """Permutation-based channel importance using the full-capacity model."""
    print("  Computing permutation importance...")
    X_t = torch.FloatTensor(X_test)

    with torch.no_grad():
        logits = model(X_t)
        baseline_acc = (logits.argmax(1).numpy() == y_test).mean()

    channel_display = ["Accel X", "Accel Y", "Accel Z", "Gyro X", "Gyro Y", "Gyro Z"]
    importances = []
    n_repeats = 10

    for ch in range(6):
        drops = []
        for rep in range(n_repeats):
            X_perm = X_test.copy()
            rng = np.random.RandomState(rep)
            X_perm[:, :, ch] = rng.permutation(X_perm[:, :, ch])
            with torch.no_grad():
                perm_logits = model(torch.FloatTensor(X_perm))
                perm_acc = (perm_logits.argmax(1).numpy() == y_test).mean()
            drops.append(baseline_acc - perm_acc)
        importances.append((np.mean(drops), np.std(drops)))

    means = [x[0] for x in importances]
    stds = [x[1] for x in importances]

    order = np.argsort(means)[::-1]
    sorted_names = [channel_display[i] for i in order]
    sorted_means = [means[i] for i in order]
    sorted_stds = [stds[i] for i in order]

    fig, ax = plt.subplots(figsize=(4.5, 3))
    colors = ["#08519c" if "Accel" in n else "#6baed6" for n in sorted_names]
    ax.barh(range(len(sorted_names)), sorted_means, xerr=sorted_stds,
            color=colors, edgecolor="white", linewidth=0.5, capsize=3)
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel("Accuracy Drop (Permutation Importance)")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#08519c", label="Accelerometer"),
                       Patch(facecolor="#6baed6", label="Gyroscope")]
    ax.legend(handles=legend_elements, frameon=False, fontsize=9, loc="lower right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"feature_importance.{ext}"))
    plt.close()
    print("  Saved feature_importance")


def plot_tsne(model, X_test, y_test, output_dir):
    """t-SNE of attention context vectors from the full-capacity model."""
    print("  Computing t-SNE embeddings...")
    X_t = torch.FloatTensor(X_test)

    with torch.no_grad():
        lstm_out, _ = model.lstm(X_t)
        attn_scores = model.attention_w(lstm_out).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)
        embeddings = context.numpy()

    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    coords = tsne.fit_transform(embeddings)

    display_names = ["Engraving", "Off", "Idle", "End Mill", "Deep Mill"]
    colors = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]

    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    for i, name in enumerate(display_names):
        mask = y_test == i
        ax.scatter(coords[mask, 0], coords[mask, 1], c=colors[i],
                   label=name, s=8, alpha=0.6, edgecolors="none")

    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(markerscale=2, frameon=False, loc="best", fontsize=9)
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"tsne_embeddings.{ext}"))
    plt.close()
    print("  Saved tsne_embeddings")


def plot_attention_heatmap(model, X_test, y_test, data_dir, output_dir):
    """Attention weight heatmap for one representative window per class."""
    print("  Generating attention heatmaps...")
    samples, labels = load_raw_data(data_dir)

    display_names = ["Engraving", "Off", "Idle", "End Mill", "Deep Mill"]
    channel_short = ["$a_x$", "$a_y$", "$a_z$", r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]

    X_t = torch.FloatTensor(X_test)
    with torch.no_grad():
        logits, attn_weights = model(X_t, return_attention=True)
        attn_np = attn_weights.numpy()
        preds = logits.argmax(1).numpy()

    # Half-height layout (5 panels) to save vertical space; y-tick clutter
    # removed since only the attention SHAPE vs. signal matters here.
    fig, axes = plt.subplots(5, 1, figsize=(6.8, 3.6), sharex=True)

    for cls_idx, (ax, name) in enumerate(zip(axes, display_names)):
        # Find a correctly classified example for this class
        mask = (y_test == cls_idx) & (preds == cls_idx)
        if mask.sum() == 0:
            mask = y_test == cls_idx
        idx = np.where(mask)[0][0]

        raw_signal = X_test[idx]  # (100, 6)
        attn = attn_np[idx]       # (100,)

        time = np.arange(100)
        ax.plot(time, raw_signal[:, 2], color="gray", alpha=0.5, linewidth=1.0)

        ax2 = ax.twinx()
        ax2.fill_between(time, attn, alpha=0.5, color="#2171b5")
        ax2.set_ylim(0, attn.max() * 3)

        ax.set_ylabel(name, fontsize=9, fontweight="bold", rotation=0,
                      ha="right", va="center", labelpad=4)
        ax.set_yticks([])
        ax2.set_yticks([])
        ax.spines["top"].set_visible(False)

    axes[-1].set_xlabel("Time step $t$")
    axes[0].set_title(r"Attention $\alpha_t$ (blue) over raw $a_z$ (gray)", fontsize=10)
    fig.tight_layout(h_pad=0.25)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(output_dir, f"attention_heatmap.{ext}"))
    plt.close()
    print("  Saved attention_heatmap")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading results from: {args.results_dir}")
    data = load_results(args.results_dir)

    print(f"Generating figures to: {args.output_dir}")
    plot_model_comparison(data["cv_results"], args.output_dir)
    plot_confusion_matrix(data["cv_results"], args.output_dir)
    plot_training_curves(data["seed_results"], args.output_dir)
    plot_ablation(args.results_dir, args.output_dir)

    if args.data_dir:
        print("Loading model and sensor data for feature_importance + t-SNE...")
        model = load_fullcap_model(args.results_dir)
        X_test, y_test = prepare_test_data(args.data_dir)
        plot_feature_importance(model, X_test, y_test, args.output_dir)
        plot_tsne(model, X_test, y_test, args.output_dir)
        plot_attention_heatmap(model, X_test, y_test, args.data_dir, args.output_dir)
    else:
        print("  SKIP feature_importance and tsne (no --data_dir provided)")

    print("\nDone! All figures saved.")


if __name__ == "__main__":
    main()
