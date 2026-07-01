"""
Data Augmentation Experiment for CNC Operating State Classification.

Compares BiLSTM-Attention (H=128, L=2) with and without on-the-fly
data augmentation under 5-fold stratified CV.

Augmentations (applied per-window with p=0.5 each, training only):
  1. Jittering  - Gaussian noise (sigma=0.05) per channel
  2. Scaling    - Per-channel random scale ~ N(1.0, 0.1)
  3. Time Warp  - Smooth cubic interpolation warp (5 knots, +/-10%)

Usage:
    cd paper/code
    SENSOR_DATA_DIR=../../sensor_data python3 run_augmentation_experiment.py
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import CubicSpline
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_raw_data, create_sliding_windows, get_kfold_splits
from run_fullcapacity_cv import FullCapLSTMAttention, normalize_windows
from models import count_parameters


# ==============================================================================
# Augmentation Transforms
# ==============================================================================

def jitter(x, sigma=0.05):
    return x + np.random.normal(0, sigma, size=x.shape).astype(np.float32)

def scaling(x, sigma=0.1):
    factors = np.random.normal(1.0, sigma, size=(1, x.shape[-1])).astype(np.float32)
    return x * factors

def time_warp(x, n_knots=5, warp_std=0.1):
    seq_len = x.shape[0]
    orig_steps = np.arange(seq_len, dtype=np.float64)
    knot_pos = np.linspace(0, seq_len - 1, n_knots + 2)
    warp_offsets = np.random.normal(0, warp_std * (seq_len / (n_knots + 1)), size=n_knots + 2)
    warp_offsets[0] = 0.0
    warp_offsets[-1] = 0.0
    warped_knots = np.sort(knot_pos + warp_offsets)
    warped_knots[0] = 0.0
    warped_knots[-1] = seq_len - 1
    cs = CubicSpline(warped_knots, knot_pos)
    new_steps = np.clip(cs(orig_steps), 0, seq_len - 1)
    result = np.zeros_like(x)
    for ch in range(x.shape[-1]):
        result[:, ch] = np.interp(new_steps, orig_steps, x[:, ch])
    return result.astype(np.float32)


class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, augment=True, p=0.5):
        self.X = X
        self.y = y
        self.augment = augment
        self.p = p

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        y = self.y[idx]
        if self.augment:
            if np.random.rand() < self.p:
                x = jitter(x)
            if np.random.rand() < self.p:
                x = scaling(x)
            if np.random.rand() < self.p:
                x = time_warp(x)
        return torch.FloatTensor(x), torch.LongTensor([y]).squeeze()


def train_and_eval(model, X_train, y_train, X_val, y_val, X_test, y_test,
                   device, epochs=80, batch_size=64, lr=1e-3, patience=15,
                   use_augmentation=False):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
    criterion = nn.CrossEntropyLoss()

    if use_augmentation:
        train_ds = AugmentedDataset(X_train, y_train, augment=True, p=0.5)
    else:
        train_ds = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train), torch.LongTensor(y_train)
        )
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_vl = torch.FloatTensor(X_val).to(device)
    y_vl = torch.LongTensor(y_val).to(device)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_out = model(X_vl)
            val_loss = criterion(val_out, y_vl).item()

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
    model = model.to(device)
    model.eval()

    X_te = torch.FloatTensor(X_test).to(device)
    with torch.no_grad():
        preds = model(X_te).argmax(1).cpu().numpy()

    return accuracy_score(y_test, preds), f1_score(y_test, preds, average="macro")


def main():
    data_dir = os.path.abspath(os.environ.get("SENSOR_DATA_DIR", "../../sensor_data"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("\nLoading data...")
    samples, labels = load_raw_data(data_dir)
    X_all, y_all, sids = create_sliding_windows(samples, labels, window_size=100, stride=50)
    print(f"  Windows: {X_all.shape}")

    conditions = [
        ("Baseline (no augmentation)", False),
        ("With augmentation (jitter+scale+warp)", True),
    ]

    results = {}
    for cond_name, use_aug in conditions:
        print(f"\n{'='*60}\n  {cond_name}\n{'='*60}")
        fold_accs, fold_f1s = [], []

        for fold_i, (train_idx, test_idx) in enumerate(
            get_kfold_splits(y_all, n_splits=5, seed=42)
        ):
            seed = 42 + fold_i
            print(f"  Fold {fold_i+1}/5...", end=" ", flush=True)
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
            model = FullCapLSTMAttention(n_channels=6)

            acc, f1 = train_and_eval(
                model, X_tr_n, y_all[actual_train],
                X_vl_n, y_all[actual_val],
                X_te_n, y_all[test_idx],
                device=device, epochs=80, batch_size=64, lr=1e-3, patience=15,
                use_augmentation=use_aug
            )
            fold_accs.append(acc)
            fold_f1s.append(f1)
            print(f"Acc={acc*100:.2f}%, F1={f1:.4f}")

        results[cond_name] = {
            "accs": fold_accs, "f1s": fold_f1s,
            "acc_mean": np.mean(fold_accs)*100, "acc_std": np.std(fold_accs)*100,
            "f1_mean": np.mean(fold_f1s), "f1_std": np.std(fold_f1s),
        }
        print(f"  => {results[cond_name]['acc_mean']:.2f} +/- {results[cond_name]['acc_std']:.2f}%")

    print(f"\n{'='*70}\nRESULTS COMPARISON\n{'='*70}")
    for name, r in results.items():
        print(f"  {name:<45s} {r['acc_mean']:.2f} +/- {r['acc_std']:.2f}%  (F1: {r['f1_mean']:.4f})")

    from scipy.stats import ttest_rel
    b = results["Baseline (no augmentation)"]["accs"]
    a = results["With augmentation (jitter+scale+warp)"]["accs"]
    t, p = ttest_rel(a, b)
    print(f"\n  Paired t-test: t={t:.4f}, p={p:.4f} ({'*' if p<0.05 else 'ns'})")
    print(f"  Delta: {np.mean(a)*100 - np.mean(b)*100:+.2f}%")


if __name__ == "__main__":
    main()
