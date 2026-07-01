"""
Transformer Encoder Baseline for CNC Operating State Classification.

Evaluates a small Transformer encoder under the same 5-fold stratified CV
protocol as the other models.

Usage:
    cd paper/code
    SENSOR_DATA_DIR=../../sensor_data python3 run_transformer_baseline.py
"""

import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_raw_data, create_sliding_windows, get_kfold_splits
from run_fullcapacity_cv import normalize_windows, train_and_eval_pytorch
from models import count_parameters


class TransformerEncoder(nn.Module):
    """Small Transformer encoder for time-series classification."""

    def __init__(self, n_channels=6, n_classes=5, d_model=64, nhead=4,
                 num_layers=2, dim_feedforward=128, dropout=0.3, max_len=150):
        super().__init__()
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x: (batch, seq_len, channels)
        seq_len = x.size(1)
        x = self.input_proj(x) + self.pos_embed[:, :seq_len, :]
        x = self.encoder(x)
        x = x.mean(dim=1)  # global average pooling
        x = self.dropout(x)
        return self.fc(x)


def main():
    data_dir = os.environ.get("SENSOR_DATA_DIR", "../../sensor_data")
    data_dir = os.path.abspath(data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("\nLoading data...")
    samples, labels = load_raw_data(data_dir)
    X_all, y_all, sids = create_sliding_windows(samples, labels, window_size=100, stride=50)
    print(f"  Windows: {X_all.shape}")

    model_tmp = TransformerEncoder(n_channels=6)
    n_params = count_parameters(model_tmp)
    print(f"  Transformer params: {n_params:,}")
    del model_tmp

    n_folds = 5
    fold_accs, fold_f1s = [], []

    for fold_i, (train_idx, test_idx) in enumerate(
        get_kfold_splits(y_all, n_splits=n_folds, seed=42)
    ):
        seed = 42 + fold_i
        print(f"  Fold {fold_i+1}/{n_folds}...", end=" ", flush=True)

        n_train = len(train_idx)
        val_size = max(int(0.1 * n_train), 1)
        perm = np.random.RandomState(seed).permutation(n_train)
        actual_train = train_idx[perm[val_size:]]
        actual_val = train_idx[perm[:val_size]]

        X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
            X_all[actual_train], X_all[test_idx], X_all[actual_val]
        )

        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TransformerEncoder(n_channels=6)

        acc, f1, preds, per_class, cm, history, _ = train_and_eval_pytorch(
            model, X_tr_n, y_all[actual_train],
            X_vl_n, y_all[actual_val],
            X_te_n, y_all[test_idx],
            device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
        )
        fold_accs.append(acc)
        fold_f1s.append(f1)
        print(f"Acc={acc*100:.2f}%, F1={f1:.4f}")

    print(f"\n{'='*60}")
    print(f"Transformer Encoder (d=64, L=2, h=4)")
    print(f"  Params: {n_params:,}")
    print(f"  Accuracy: {np.mean(fold_accs)*100:.2f} +/- {np.std(fold_accs)*100:.2f}%")
    print(f"  Macro F1: {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
