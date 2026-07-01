"""
GroupKFold (Leave-Recording-Out) Cross-Validation for ALL models.

Holds out all windows from complete recordings per fold, eliminating
within-recording leakage from overlapping sliding windows.

Usage:
    cd paper/code
    SENSOR_DATA_DIR=../../sensor_data python3 run_groupkfold_cv.py
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import (
    load_raw_data, create_sliding_windows, extract_handcrafted_features,
    CLASS_NAMES, CHANNEL_NAMES
)
from models import get_random_forest, get_svm, CNN1D, VanillaLSTM, LSTMAttention, count_parameters
from run_fullcapacity_cv import FullCapLSTMAttention, normalize_windows


def train_and_eval(model, X_train, y_train, X_val, y_val, X_test, y_test,
                   device, epochs=80, batch_size=64, lr=1e-3, patience=15):
    """Train PyTorch model with early stopping, return acc, f1, per-class report."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
    criterion = nn.CrossEntropyLoss()

    X_tr = torch.FloatTensor(X_train).to(device)
    y_tr = torch.LongTensor(y_train).to(device)
    X_vl = torch.FloatTensor(X_val).to(device)
    y_vl = torch.LongTensor(y_val).to(device)

    train_ds = torch.utils.data.TensorDataset(X_tr, y_tr)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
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

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    report = classification_report(y_test, preds, target_names=CLASS_NAMES, output_dict=True)
    return acc, f1, report


def main():
    data_dir = os.environ.get("SENSOR_DATA_DIR", "../../sensor_data")
    data_dir = os.path.abspath(data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    print("Loading data...")
    samples, labels = load_raw_data(data_dir)
    X_all, y_all, sample_ids = create_sliding_windows(samples, labels, window_size=100, stride=50)
    X_feat, _ = extract_handcrafted_features(X_all)
    print(f"  Windows: {X_all.shape}, Groups (recordings): {len(np.unique(sample_ids))}")

    # Import Transformer
    from run_transformer_baseline import TransformerEncoder

    # GroupKFold: 5 folds, grouped by recording
    gkf = GroupKFold(n_splits=5)
    n_folds = 5

    model_configs = [
        ("Random Forest", "classical", get_random_forest, {}),
        ("SVM (RBF)", "classical", get_svm, {}),
        ("1D CNN", "pytorch", CNN1D, {"n_channels": 6}),
        ("Vanilla BiLSTM", "pytorch", VanillaLSTM, {"n_channels": 6}),
        ("BiLSTM-Attn (H=32)", "pytorch", LSTMAttention, {"n_channels": 6}),
        ("BiLSTM-Attn (H=128)", "pytorch_fullcap", FullCapLSTMAttention, {"n_channels": 6}),
        ("Transformer Enc.", "pytorch", TransformerEncoder, {"n_channels": 6}),
    ]

    all_results = {}

    for model_name, model_type, model_class, model_kwargs in model_configs:
        print(f"\n{'─'*60}")
        print(f"  {model_name} (GroupKFold)")
        print(f"{'─'*60}")

        fold_accs = []
        fold_f1s = []
        fold_reports = []

        for fold_i, (train_idx, test_idx) in enumerate(
            gkf.split(X_all, y_all, groups=sample_ids)
        ):
            seed = 42 + fold_i
            print(f"  Fold {fold_i+1}/{n_folds} "
                  f"(train={len(train_idx)}, test={len(test_idx)})...", end=" ", flush=True)

            if model_type == "classical":
                np.random.seed(seed)
                model = model_class(seed=seed)
                model.fit(X_feat[train_idx], y_all[train_idx])
                preds = model.predict(X_feat[test_idx])
                acc = accuracy_score(y_all[test_idx], preds)
                f1 = f1_score(y_all[test_idx], preds, average="macro")
                report = classification_report(
                    y_all[test_idx], preds, target_names=CLASS_NAMES, output_dict=True
                )
            else:
                # Split train into train/val (90/10)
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
                model = model_class(**model_kwargs)

                acc, f1, report = train_and_eval(
                    model, X_tr_n, y_all[actual_train],
                    X_vl_n, y_all[actual_val],
                    X_te_n, y_all[test_idx],
                    device=device
                )

            fold_accs.append(acc)
            fold_f1s.append(f1)
            fold_reports.append(report)
            print(f"Acc={acc*100:.2f}%, F1={f1:.4f}")

        result = {
            "acc_mean": float(np.mean(fold_accs) * 100),
            "acc_std": float(np.std(fold_accs) * 100),
            "f1_mean": float(np.mean(fold_f1s)),
            "f1_std": float(np.std(fold_f1s)),
            "fold_accs": [float(a) for a in fold_accs],
            "fold_f1s": [float(f) for f in fold_f1s],
            "per_class_f1_mean": {
                cls: float(np.mean([r[cls]["f1-score"] for r in fold_reports]))
                for cls in CLASS_NAMES
            },
        }
        all_results[model_name] = result
        print(f"  => {model_name}: {result['acc_mean']:.2f} ± {result['acc_std']:.2f}%"
              f" (F1: {result['f1_mean']:.4f})")

    # Save results
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "groupkfold_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"GROUPKFOLD SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<25s} {'Accuracy':>16s} {'Macro F1':>16s}")
    print("─" * 60)
    for name, r in all_results.items():
        print(f"{name:<25s} {r['acc_mean']:.2f}±{r['acc_std']:.2f}%   {r['f1_mean']:.4f}±{r['f1_std']:.4f}")


if __name__ == "__main__":
    main()
