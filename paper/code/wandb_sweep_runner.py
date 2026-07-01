"""
W&B Sweep Runner for BiLSTM-Attention Hyperparameter Optimization.

This script is called by `wandb agent` for each sweep trial.
It trains a BiLSTM-Attention model with the hyperparameters specified
by the sweep config, logs metrics to W&B, and saves the best model.

Usage:
    # First, create the sweep:
    wandb sweep wandb_sweep.yaml
    # Then launch agent(s):
    wandb agent <SWEEP_ID>
    # For multi-GPU, launch multiple agents on different GPUs:
    CUDA_VISIBLE_DEVICES=0 wandb agent <SWEEP_ID>
    CUDA_VISIBLE_DEVICES=1 wandb agent <SWEEP_ID>

Requires:
    - SENSOR_DATA_DIR env var OR --data_dir argument
    - wandb login (run `wandb login` first)
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import wandb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import (
    load_raw_data, create_sliding_windows,
    get_train_val_test_split, CLASS_NAMES
)


class BiLSTMAttention(nn.Module):
    """Configurable BiLSTM-Attention for sweep."""

    def __init__(self, n_channels=6, n_classes=5, hidden_dim=64,
                 n_layers=1, dropout=0.3, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_channels, hidden_size=hidden_dim,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional
        )
        d = 2 if bidirectional else 1
        self.hidden_size = hidden_dim * d
        self.attention_w = nn.Linear(self.hidden_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.hidden_size, n_classes)

    def forward(self, x, return_attention=False):
        output, _ = self.lstm(x)
        attn_scores = self.attention_w(output).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), output).squeeze(1)
        logits = self.fc(self.dropout(context))
        if return_attention:
            return logits, attn_weights
        return logits


def normalize_windows(X_train, X_val, X_test):
    """Per-channel z-score normalization."""
    n, t, c = X_train.shape
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, c))
    X_train_n = scaler.transform(X_train.reshape(-1, c)).reshape(n, t, c)
    X_val_n = scaler.transform(X_val.reshape(-1, c)).reshape(X_val.shape[0], t, c)
    X_test_n = scaler.transform(X_test.reshape(-1, c)).reshape(X_test.shape[0], t, c)
    return X_train_n, X_val_n, X_test_n


def train_one_run():
    """Single W&B sweep trial."""

    # Get data dir from env or default
    data_dir = os.environ.get(
        "SENSOR_DATA_DIR",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "sensor_data")
    )

    # Initialize W&B run
    run = wandb.init()
    config = wandb.config

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load & window data ────────────────────────────────────────────────
    samples, labels = load_raw_data(data_dir)
    window_size = config.get("window_size", 100)
    stride = config.get("stride", 50)
    X_all, y_all, _ = create_sliding_windows(
        samples, labels, window_size=window_size, stride=stride
    )

    # 70/10/20 stratified split (fixed seed for reproducibility across runs)
    train_idx, val_idx, test_idx = get_train_val_test_split(
        len(y_all), y_all, train_ratio=0.7, val_ratio=0.1, seed=42
    )
    X_train_n, X_val_n, X_test_n = normalize_windows(
        X_all[train_idx], X_all[val_idx], X_all[test_idx]
    )
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

    # ── Build model ───────────────────────────────────────────────────────
    hidden_dim = config.get("hidden_dim", 64)
    n_layers = config.get("n_layers", 1)
    dropout = config.get("dropout", 0.3)

    torch.manual_seed(42)
    np.random.seed(42)
    model = BiLSTMAttention(
        n_channels=6, n_classes=5,
        hidden_dim=hidden_dim, n_layers=n_layers, dropout=dropout
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    wandb.log({"n_params": n_params})

    # ── Optimizer ─────────────────────────────────────────────────────────
    lr = config.get("learning_rate", 1e-3)
    wd = config.get("weight_decay", 1e-4)
    opt_name = config.get("optimizer", "adamw")

    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
    criterion = nn.CrossEntropyLoss()

    # ── DataLoader ────────────────────────────────────────────────────────
    batch_size = config.get("batch_size", 64)
    train_ds = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train_n).to(device),
        torch.LongTensor(y_train).to(device)
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    X_val_t = torch.FloatTensor(X_val_n).to(device)
    y_val_t = torch.LongTensor(y_val).to(device)
    X_test_t = torch.FloatTensor(X_test_n).to(device)
    y_test_t = torch.LongTensor(y_test).to(device)

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_state = None
    patience = 15
    patience_counter = 0
    max_epochs = 100

    for epoch in range(max_epochs):
        model.train()
        running_loss = 0.0
        correct = total = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            total += xb.size(0)
        scheduler.step()

        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_preds = val_logits.argmax(1)
            val_acc = (val_preds == y_val_t).float().mean().item()
            val_f1 = f1_score(y_val_t.cpu().numpy(), val_preds.cpu().numpy(), average="macro")

        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_f1": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # ── Evaluate best model on test set ───────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        test_logits = model(X_test_t)
        test_preds = test_logits.argmax(1).cpu().numpy()

    test_acc = accuracy_score(y_test, test_preds)
    test_f1 = f1_score(y_test, test_preds, average="macro")
    cm = confusion_matrix(y_test, test_preds)
    report = classification_report(y_test, test_preds, target_names=CLASS_NAMES, output_dict=True)

    wandb.log({
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "best_val_accuracy": best_val_acc,
    })

    # Log confusion matrix as W&B table
    cm_table = wandb.Table(
        columns=["Predicted"] + CLASS_NAMES,
        data=[[CLASS_NAMES[i]] + cm[i].tolist() for i in range(len(CLASS_NAMES))]
    )
    wandb.log({"confusion_matrix": cm_table})

    # Log per-class metrics
    for cls_name in CLASS_NAMES:
        if cls_name in report:
            wandb.log({
                f"per_class/{cls_name}_precision": report[cls_name]["precision"],
                f"per_class/{cls_name}_recall": report[cls_name]["recall"],
                f"per_class/{cls_name}_f1": report[cls_name]["f1-score"],
            })

    print(f"Test Acc: {test_acc*100:.2f}%, Test F1: {test_f1:.4f}")
    print(f"Config: H={hidden_dim}, L={n_layers}, drop={dropout:.2f}, "
          f"lr={lr:.1e}, bs={batch_size}, opt={opt_name}")

    wandb.finish()


if __name__ == "__main__":
    train_one_run()
