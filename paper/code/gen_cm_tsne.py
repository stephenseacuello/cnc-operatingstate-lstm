"""Combined, compact 'confusion matrix + t-SNE' figure for the revision
(merges two previously separate subfigures to save space; readable fonts).

Reads ../results/full_results.json for the aggregated confusion matrix and
../results/best_model_fullcap.pt for the t-SNE of context vectors.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from models import LSTMAttention
from data_loader import load_raw_data, create_sliding_windows

plt.rcParams.update({
    "font.family": "serif", "font.size": 10,
    "axes.labelsize": 10, "axes.titlesize": 11,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "figures")
CLASS_NAMES = ["Engraving", "Off", "Idle", "EndMill", "DeepMill"]
DATA = os.path.abspath(os.path.join(HERE, "..", "..", "sensor_data"))

# ── Confusion matrix (aggregated 5-fold, full-cap model = last entry) ─────────
with open(os.path.join(RES, "full_results.json")) as f:
    cm = np.array(json.load(f)["cv_results"][-1]["confusion_matrix"], dtype=float)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

# ── t-SNE of context vectors (fold-0 test split) ─────────────────────────────
ckpt = torch.load(os.path.join(RES, "best_model_fullcap.pt"), map_location="cpu", weights_only=False)
cfg = ckpt["config"]
model = LSTMAttention(n_channels=6, n_classes=5, hidden_dim=cfg["hidden_dim"],
                      n_layers=cfg["n_layers"], dropout=cfg["dropout"])
model.load_state_dict(ckpt["model_state_dict"]); model.eval()

samples, labels = load_raw_data(DATA)
X, y, _ = create_sliding_windows(samples, labels, window_size=100, stride=50)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr, te = next(iter(skf.split(X.reshape(len(X), -1), y)))
sc = StandardScaler().fit(X[tr].reshape(-1, 6))
Xte = sc.transform(X[te].reshape(-1, 6)).reshape(-1, 100, 6)
yte = y[te]
with torch.no_grad():
    out, _ = model.lstm(torch.FloatTensor(Xte))
    aw = torch.softmax(model.attention_w(out).squeeze(-1), dim=1)
    ctx = torch.bmm(aw.unsqueeze(1), out).squeeze(1).numpy()
coords = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000).fit_transform(ctx)

# ── Combined figure ──────────────────────────────────────────────────────────
fig, (axc, axt) = plt.subplots(1, 2, figsize=(6.9, 2.85))

sns.heatmap(cm_pct, annot=True, fmt=".0f", cmap="Blues", annot_kws={"size": 8},
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, linecolor="gray", cbar=False, ax=axc)
axc.set_xlabel("Predicted"); axc.set_ylabel("True")
axc.set_title("(a) Confusion matrix (% recall)")
axc.tick_params(axis="x", rotation=40)

colors = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]
disp = ["Engraving", "Off", "Idle", "End Mill", "Deep Mill"]
for i, name in enumerate(disp):
    m = yte == i
    axt.scatter(coords[m, 0], coords[m, 1], c=colors[i], label=name, s=7,
                alpha=0.6, edgecolors="none")
axt.set_xlabel("t-SNE 1"); axt.set_ylabel("t-SNE 2")
axt.set_title("(b) Context-vector t-SNE")
axt.legend(markerscale=2, frameon=False, loc="best", fontsize=7.5)
axt.tick_params(labelleft=False, labelbottom=False)
axt.spines["top"].set_visible(False); axt.spines["right"].set_visible(False)

plt.tight_layout(w_pad=1.5)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"cm_tsne.{ext}"))
print("Saved figures/cm_tsne.pdf/png")
