"""
All models for CNC Operating State Classification:
  1. Random Forest (sklearn, handcrafted features)
  2. SVM (sklearn, handcrafted features)
  3. 1D CNN (PyTorch, raw windows)
  4. Vanilla LSTM (PyTorch, raw windows, no attention)
  5. LSTM-Attention (PyTorch, raw windows, with attention)
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ══════════════════════════════════════════════════════════════════════════════
# Classical ML Models (operate on handcrafted features)
# ══════════════════════════════════════════════════════════════════════════════

def get_random_forest(seed=42):
    """Random Forest with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_split=5,
            random_state=seed, n_jobs=-1
        ))
    ])


def get_svm(seed=42):
    """RBF-kernel SVM with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf", C=10.0, gamma="scale",
            probability=True, random_state=seed
        ))
    ])


# ══════════════════════════════════════════════════════════════════════════════
# PyTorch Deep Learning Models (operate on raw sliding windows)
# ══════════════════════════════════════════════════════════════════════════════

class CNN1D(nn.Module):
    """1D Convolutional Neural Network for time-series classification."""

    def __init__(self, n_channels=6, n_classes=5, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, n_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, seq_len, channels) → transpose to (batch, channels, seq_len)
        x = x.transpose(1, 2)
        x = self.relu(self.bn1(self.conv1(x)))
        x = nn.functional.max_pool1d(x, 2)
        x = self.relu(self.bn2(self.conv2(x)))
        x = nn.functional.max_pool1d(x, 2)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.fc(x)


class VanillaLSTM(nn.Module):
    """Bidirectional LSTM using final hidden state (no attention)."""

    def __init__(self, n_channels=6, n_classes=5, hidden_dim=32,
                 n_layers=1, dropout=0.3, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_channels, hidden_size=hidden_dim,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional
        )
        direction_mult = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * direction_mult, n_classes)

    def forward(self, x):
        # x: (batch, seq_len, channels)
        output, (h_n, _) = self.lstm(x)
        # Use last time step output
        last_output = output[:, -1, :]
        return self.fc(self.dropout(last_output))


class LSTMAttention(nn.Module):
    """Bidirectional LSTM with self-attention pooling."""

    def __init__(self, n_channels=6, n_classes=5, hidden_dim=32,
                 n_layers=1, dropout=0.3, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_channels, hidden_size=hidden_dim,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional
        )
        direction_mult = 2 if bidirectional else 1
        self.hidden_size = hidden_dim * direction_mult

        # Attention mechanism
        self.attention_w = nn.Linear(self.hidden_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.hidden_size, n_classes)

    def forward(self, x, return_attention=False):
        # x: (batch, seq_len, channels)
        output, _ = self.lstm(x)  # (batch, seq_len, hidden_size)

        # Attention scores
        attn_scores = self.attention_w(output).squeeze(-1)  # (batch, seq_len)
        attn_weights = torch.softmax(attn_scores, dim=1)    # (batch, seq_len)

        # Weighted sum (context vector)
        context = torch.bmm(attn_weights.unsqueeze(1), output).squeeze(1)  # (batch, hidden_size)

        logits = self.fc(self.dropout(context))

        if return_attention:
            return logits, attn_weights
        return logits


# ══════════════════════════════════════════════════════════════════════════════
# Training utilities
# ══════════════════════════════════════════════════════════════════════════════

def count_parameters(model):
    """Count trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_pytorch_model(model, X_train, y_train, X_val, y_val,
                        epochs=50, batch_size=64, lr=1e-3,
                        patience=10, device="cpu"):
    """
    Train a PyTorch model with early stopping.

    Returns the trained model and training history dict.
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
    criterion = nn.CrossEntropyLoss()

    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.LongTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.LongTensor(y_val).to(device)

    train_ds = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        # Training
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            total += xb.size(0)
        scheduler.step()

        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = criterion(val_out, y_val_t).item()
            val_acc = (val_out.argmax(1) == y_val_t).float().mean().item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def evaluate_pytorch_model(model, X_test, y_test, device="cpu"):
    """Evaluate a PyTorch model and return predictions + probabilities."""
    model = model.to(device)
    model.eval()
    X_t = torch.FloatTensor(X_test).to(device)
    with torch.no_grad():
        logits = model(X_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(1).cpu().numpy()
    return preds, probs
