"""
Generate additional publication figures for the ASME IMECE paper:
1. Confusion matrix (from our CV experiment data)
2. Training curves (loss + accuracy)
3. t-SNE of learned embeddings
4. Feature importance bar chart
"""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import json

# Add code path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../asme_paper/code'))
from data_loader import (load_raw_data, create_sliding_windows, select_channels,
                          CLASS_MAP, CLASS_NAMES, CHANNEL_NAMES)

SENSOR_DATA = os.path.join(os.path.dirname(__file__), '../../sensor_data')
FIG_DIR = os.path.join(os.path.dirname(__file__), '../figures')
os.makedirs(FIG_DIR, exist_ok=True)

# Publication style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

DISPLAY_NAMES = ['Engraving', 'Off', 'Idle', 'End Mill', 'Deep Mill']

# ============================================================
# 1. CONFUSION MATRIX
# ============================================================
def generate_confusion_matrix():
    """Train the best model on a single fold and generate confusion matrix."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import confusion_matrix as sk_confusion_matrix
    from sklearn.preprocessing import StandardScaler

    print("Generating confusion matrix...")

    # Load data
    raw_data, labels = load_raw_data(SENSOR_DATA)
    windows, window_labels, _ = create_sliding_windows(raw_data, labels)

    # Normalize
    n, t, c = windows.shape
    flat = windows.reshape(n, -1)
    scaler = StandardScaler()

    # Single fold split
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(iter(skf.split(flat, window_labels)))

    X_train = flat[train_idx]
    X_test = flat[test_idx]
    y_train = window_labels[train_idx]
    y_test = window_labels[test_idx]

    scaler.fit(X_train)
    X_train_s = scaler.transform(X_train).reshape(-1, t, c)
    X_test_s = scaler.transform(X_test).reshape(-1, t, c)

    # Build model
    class BiLSTMAttention(nn.Module):
        def __init__(self, input_dim=6, hidden_dim=32, num_layers=1, num_classes=5, dropout=0.3):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, bidirectional=True, dropout=0 if num_layers==1 else dropout)
            self.attention = nn.Linear(hidden_dim * 2, 1)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            attn_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=1)
            context = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)
            return self.fc(self.dropout(context)), attn_weights

    device = torch.device('cpu')
    model = BiLSTMAttention().to(device)

    # Train
    train_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train_s), torch.LongTensor(y_train))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(30):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/30, loss={loss.item():.4f}")

    # Predict
    model.eval()
    all_preds = []
    all_attn = []
    all_embeds = []
    test_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_test_s), torch.LongTensor(y_test))
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits, attn_w = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_attn.append(attn_w.cpu().numpy())

            # Get embeddings for t-SNE (context vector)
            lstm_out, _ = model.lstm(xb)
            context = torch.bmm(attn_w.unsqueeze(1), lstm_out).squeeze(1)
            all_embeds.append(context.cpu().numpy())

    all_preds = np.array(all_preds)
    all_attn = np.concatenate(all_attn, axis=0)
    all_embeds = np.concatenate(all_embeds, axis=0)

    acc = (all_preds == y_test).mean() * 100
    print(f"  Test accuracy: {acc:.2f}%")

    # Confusion matrix
    cm = sk_confusion_matrix(y_test, all_preds)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    cmap = LinearSegmentedColormap.from_list('asme', ['#f7fbff', '#08306b'])
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = 'white' if val > cm.max() / 2 else 'black'
            ax.text(j, i, str(val), ha='center', va='center', color=color, fontsize=9, fontweight='bold')

    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(DISPLAY_NAMES, rotation=45, ha='right')
    ax.set_yticklabels(DISPLAY_NAMES)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix (BiLSTM-Attention)')

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    for fmt in ['pdf', 'png']:
        fig.savefig(os.path.join(FIG_DIR, f'confusion_matrix.{fmt}'))
    plt.close()
    print("  Saved confusion_matrix.pdf/png")

    return model, X_train_s, y_train, X_test_s, y_test, all_preds, all_attn, all_embeds


# ============================================================
# 2. TRAINING CURVES
# ============================================================
def generate_training_curves():
    """Train model tracking per-epoch metrics."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    print("Generating training curves...")

    raw_data, labels = load_raw_data(SENSOR_DATA)
    windows, window_labels, _ = create_sliding_windows(raw_data, labels)
    n, t, c = windows.shape
    flat = windows.reshape(n, -1)

    X_tr, X_te, y_tr, y_te = train_test_split(flat, window_labels, test_size=0.2,
                                                stratify=window_labels, random_state=42)
    X_tr2, X_val, y_tr2, y_val = train_test_split(X_tr, y_tr, test_size=0.125,
                                                    stratify=y_tr, random_state=42)

    scaler = StandardScaler()
    scaler.fit(X_tr2)
    X_tr2_s = scaler.transform(X_tr2).reshape(-1, t, c)
    X_val_s = scaler.transform(X_val).reshape(-1, t, c)

    class BiLSTMAttention(nn.Module):
        def __init__(self, input_dim=6, hidden_dim=32, num_layers=1, num_classes=5, dropout=0.3):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, bidirectional=True, dropout=0 if num_layers==1 else dropout)
            self.attention = nn.Linear(hidden_dim * 2, 1)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            attn_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=1)
            context = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)
            return self.fc(self.dropout(context)), attn_weights

    device = torch.device('cpu')
    model = BiLSTMAttention().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    criterion = nn.CrossEntropyLoss()

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.FloatTensor(X_tr2_s), torch.LongTensor(y_tr2)),
        batch_size=128, shuffle=True)
    val_tensor_x = torch.FloatTensor(X_val_s).to(device)
    val_tensor_y = torch.LongTensor(y_val).to(device)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(30):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            total += xb.size(0)

        scheduler.step()
        history['train_loss'].append(epoch_loss / total)
        history['train_acc'].append(correct / total * 100)

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(val_tensor_x)
            val_loss = criterion(val_logits, val_tensor_y).item()
            val_acc = (val_logits.argmax(1) == val_tensor_y).float().mean().item() * 100
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: train_loss={history['train_loss'][-1]:.4f}, "
                  f"val_acc={val_acc:.2f}%")

    # Plot
    epochs = range(1, 31)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.8))

    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=1.5, label='Train')
    ax1.plot(epochs, history['val_loss'], 'r--', linewidth=1.5, label='Validation')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.set_title('Loss Curves')
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['train_acc'], 'b-', linewidth=1.5, label='Train')
    ax2.plot(epochs, history['val_acc'], 'r--', linewidth=1.5, label='Validation')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves')
    ax2.legend(frameon=False, loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    for fmt in ['pdf', 'png']:
        fig.savefig(os.path.join(FIG_DIR, f'training_curves.{fmt}'))
    plt.close()
    print("  Saved training_curves.pdf/png")
    return history


# ============================================================
# 3. t-SNE
# ============================================================
def generate_tsne(embeddings, labels):
    """t-SNE of attention context vectors."""
    from sklearn.manifold import TSNE

    print("Generating t-SNE...")

    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    colors = ['#e41a1c', '#ff7f00', '#4daf4a', '#377eb8', '#984ea3']

    for i, name in enumerate(DISPLAY_NAMES):
        mask = labels == i
        ax.scatter(coords[mask, 0], coords[mask, 1], c=colors[i],
                   label=name, s=8, alpha=0.6, edgecolors='none')

    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title('t-SNE of BiLSTM-Attention Context Vectors')
    ax.legend(markerscale=2, frameon=False, loc='best', fontsize=7)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    for fmt in ['pdf', 'png']:
        fig.savefig(os.path.join(FIG_DIR, f'tsne_embeddings.{fmt}'))
    plt.close()
    print("  Saved tsne_embeddings.pdf/png")


# ============================================================
# 4. FEATURE IMPORTANCE
# ============================================================
def generate_feature_importance():
    """Permutation-based feature importance per channel."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    print("Generating feature importance...")

    raw_data, labels = load_raw_data(SENSOR_DATA)
    windows, window_labels, _ = create_sliding_windows(raw_data, labels)
    n, t, c = windows.shape
    flat = windows.reshape(n, -1)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(iter(skf.split(flat, window_labels)))

    scaler = StandardScaler()
    scaler.fit(flat[train_idx])
    X_test_s = scaler.transform(flat[test_idx]).reshape(-1, t, c)
    y_test = window_labels[test_idx]
    X_train_s = scaler.transform(flat[train_idx]).reshape(-1, t, c)
    y_train = window_labels[train_idx]

    class BiLSTMAttention(nn.Module):
        def __init__(self, input_dim=6, hidden_dim=32, num_layers=1, num_classes=5, dropout=0.3):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, bidirectional=True, dropout=0 if num_layers==1 else dropout)
            self.attention = nn.Linear(hidden_dim * 2, 1)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            attn_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=1)
            context = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)
            return self.fc(self.dropout(context)), attn_weights

    device = torch.device('cpu')
    model = BiLSTMAttention().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.FloatTensor(X_train_s), torch.LongTensor(y_train)),
        batch_size=128, shuffle=True)

    model.train()
    for epoch in range(30):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Baseline accuracy
    model.eval()
    with torch.no_grad():
        test_x = torch.FloatTensor(X_test_s).to(device)
        logits, _ = model(test_x)
        baseline_acc = (logits.argmax(1).cpu().numpy() == y_test).mean()

    # Permutation importance
    channel_names_display = ['Accel X', 'Accel Y', 'Accel Z', 'Gyro X', 'Gyro Y', 'Gyro Z']
    importances = []
    n_repeats = 5

    for ch in range(6):
        drops = []
        for rep in range(n_repeats):
            X_perm = X_test_s.copy()
            rng = np.random.RandomState(rep)
            X_perm[:, :, ch] = rng.permutation(X_perm[:, :, ch])
            with torch.no_grad():
                perm_logits, _ = model(torch.FloatTensor(X_perm).to(device))
                perm_acc = (perm_logits.argmax(1).cpu().numpy() == y_test).mean()
            drops.append(baseline_acc - perm_acc)
        importances.append((np.mean(drops), np.std(drops)))
        print(f"  {channel_names_display[ch]}: {np.mean(drops):.4f} ± {np.std(drops):.4f}")

    means = [x[0] for x in importances]
    stds = [x[1] for x in importances]

    # Sort by importance
    order = np.argsort(means)[::-1]
    sorted_names = [channel_names_display[i] for i in order]
    sorted_means = [means[i] for i in order]
    sorted_stds = [stds[i] for i in order]

    fig, ax = plt.subplots(figsize=(4.5, 3))
    colors = ['#08519c' if 'Accel' in n else '#6baed6' for n in sorted_names]
    bars = ax.barh(range(len(sorted_names)), sorted_means, xerr=sorted_stds,
                   color=colors, edgecolor='white', linewidth=0.5, capsize=3)
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('Accuracy Drop (Permutation Importance)')
    ax.set_title('Channel Importance (BiLSTM-Attention)')
    ax.invert_yaxis()
    ax.grid(True, axis='x', alpha=0.3)

    # Add legend for color coding
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#08519c', label='Accelerometer'),
                       Patch(facecolor='#6baed6', label='Gyroscope')]
    ax.legend(handles=legend_elements, frameon=False, fontsize=7, loc='lower right')

    plt.tight_layout()
    for fmt in ['pdf', 'png']:
        fig.savefig(os.path.join(FIG_DIR, f'feature_importance.{fmt}'))
    plt.close()
    print("  Saved feature_importance.pdf/png")


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    # 1. Confusion matrix + collect embeddings for t-SNE
    model, X_train_s, y_train, X_test_s, y_test, all_preds, all_attn, all_embeds = generate_confusion_matrix()

    # 2. Training curves
    generate_training_curves()

    # 3. t-SNE
    generate_tsne(all_embeds, y_test)

    # 4. Feature importance
    generate_feature_importance()

    print("\nAll figures generated!")
