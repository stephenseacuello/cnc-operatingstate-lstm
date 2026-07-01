"""
Full-Capacity 5-Fold CV + Multi-Seed Stability for ASME IMECE 2026 Paper.

This script runs the BiLSTM-Attention model at FULL capacity (H=128, L=2)
under 5-fold stratified cross-validation, then repeats with 3 random seeds
for stability analysis. Designed to run on a GPU machine.

Also runs all baselines (RF, SVM, 1D CNN, Vanilla BiLSTM) under the same
5-fold CV for a fair comparison table.

Usage:
    python run_fullcapacity_cv.py --data_dir /path/to/sensor_data
    python run_fullcapacity_cv.py --data_dir /path/to/sensor_data --gpu 0
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import ttest_rel, wilcoxon

# ── Add code dir to path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from data_loader import (
    load_raw_data, create_sliding_windows, select_channels,
    extract_handcrafted_features, get_kfold_splits,
    CLASS_NAMES, ABLATION_CONFIGS, CHANNEL_NAMES
)
from models import (
    get_random_forest, get_svm, CNN1D, VanillaLSTM, LSTMAttention,
    count_parameters, train_pytorch_model, evaluate_pytorch_model
)


def parse_args():
    parser = argparse.ArgumentParser(description="Full-Capacity CV for ASME IMECE 2026")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to sensor_data/ folder with CSV files")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to save results (default: ../results/)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU index to use (-1 for CPU)")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80,
                        help="Max training epochs (early stopping enabled)")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--skip_baselines", action="store_true",
                        help="Skip RF/SVM/CNN/vanilla-LSTM, only run full-cap LSTM-Attn")
    parser.add_argument("--skip_ablation", action="store_true",
                        help="Skip ablation study")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Full-Capacity LSTM-Attention (H=128, L=2)
# ══════════════════════════════════════════════════════════════════════════════

class FullCapLSTMAttention(nn.Module):
    """BiLSTM-Attention at full capacity: H=128, L=2, dropout=0.3."""

    def __init__(self, n_channels=6, n_classes=5, hidden_dim=128,
                 n_layers=2, dropout=0.3, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_channels, hidden_size=hidden_dim,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional
        )
        direction_mult = 2 if bidirectional else 1
        self.hidden_size = hidden_dim * direction_mult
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


def normalize_windows(X_train, X_test, X_val=None):
    """Per-channel z-score normalization (critical for LSTM convergence)."""
    n, t, c = X_train.shape
    flat_train = X_train.reshape(-1, c)
    scaler = StandardScaler()
    scaler.fit(flat_train)

    X_train_n = scaler.transform(X_train.reshape(-1, c)).reshape(n, t, c)
    X_test_n = scaler.transform(X_test.reshape(-1, c)).reshape(X_test.shape[0], t, c)
    if X_val is not None:
        X_val_n = scaler.transform(X_val.reshape(-1, c)).reshape(X_val.shape[0], t, c)
        return X_train_n, X_val_n, X_test_n, scaler
    return X_train_n, X_test_n, scaler


def train_and_eval_pytorch(model, X_train, y_train, X_val, y_val,
                            X_test, y_test, device, epochs, batch_size,
                            lr, patience):
    """Train a PyTorch model with early stopping, return metrics + preds."""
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
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = total = 0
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

        model.eval()
        with torch.no_grad():
            val_out = model(X_vl)
            val_loss = criterion(val_out, y_vl).item()
            val_acc = (val_out.argmax(1) == y_vl).float().mean().item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stop at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)
    model.eval()

    # Evaluate on test
    X_te = torch.FloatTensor(X_test).to(device)
    with torch.no_grad():
        logits = model(X_te)
        preds = logits.argmax(1).cpu().numpy()
    y_true = y_test

    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average="macro")
    per_class = classification_report(y_true, preds, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_true, preds)

    return acc, f1, preds, per_class, cm, history, model


def run_experiment(args):
    """Main experiment runner."""
    # Setup device
    if args.gpu >= 0 and torch.cuda.is_available():
        device = f"cuda:{args.gpu}"
        print(f"Using GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = "cpu"
        print("Using CPU")

    # Output dir
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "results"
    )
    os.makedirs(output_dir, exist_ok=True)
    print(f"Results will be saved to: {output_dir}")

    # Load data
    print("\nLoading data...")
    samples, labels = load_raw_data(args.data_dir)
    X_all, y_all, sids = create_sliding_windows(samples, labels, window_size=100, stride=50)
    print(f"  Windows: {X_all.shape}, Classes: {np.bincount(y_all)}")

    # Extract handcrafted features for classical models
    X_feat, feat_names = extract_handcrafted_features(X_all)
    print(f"  Handcrafted features: {X_feat.shape}")

    # ── 5-Fold CV for all models ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 70)

    all_results = []

    # Define models to run
    model_configs = []
    if not args.skip_baselines:
        model_configs += [
            ("Random Forest", "classical", get_random_forest, {}),
            ("SVM (RBF)", "classical", get_svm, {}),
            ("1D CNN", "pytorch", CNN1D, {"n_channels": 6}),
            ("Vanilla BiLSTM", "pytorch", VanillaLSTM, {"n_channels": 6}),
            ("BiLSTM-Attn (H=32)", "pytorch", LSTMAttention, {"n_channels": 6}),
        ]
    # Always run the full-capacity model
    model_configs.append(
        ("BiLSTM-Attn (H=128,L=2)", "pytorch_fullcap", FullCapLSTMAttention, {"n_channels": 6})
    )

    for model_name, model_type, model_class, model_kwargs in model_configs:
        print(f"\n{'─'*60}")
        print(f"  {model_name}")
        print(f"{'─'*60}")

        fold_accs = []
        fold_f1s = []
        fold_preds_all = []
        fold_true_all = []
        all_cms = []
        n_params = 0

        for fold_i, (train_idx, test_idx) in enumerate(
            get_kfold_splits(y_all, n_splits=args.n_folds, seed=42)
        ):
            print(f"  Fold {fold_i+1}/{args.n_folds}...", end=" ", flush=True)
            seed = 42 + fold_i

            if model_type == "classical":
                model = model_class(seed=seed)
                t0 = time.time()
                model.fit(X_feat[train_idx], y_all[train_idx])
                train_time = time.time() - t0
                preds = model.predict(X_feat[test_idx])
                acc = accuracy_score(y_all[test_idx], preds)
                f1 = f1_score(y_all[test_idx], preds, average="macro")
                cm = confusion_matrix(y_all[test_idx], preds)

            else:  # pytorch or pytorch_fullcap
                # Split train into train/val (90/10)
                n_train = len(train_idx)
                val_size = max(int(0.1 * n_train), 1)
                perm = np.random.RandomState(seed).permutation(n_train)
                val_mask = perm[:val_size]
                train_mask = perm[val_size:]
                actual_train = train_idx[train_mask]
                actual_val = train_idx[val_mask]

                # Normalize
                X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
                    X_all[actual_train], X_all[test_idx], X_all[actual_val]
                )

                torch.manual_seed(seed)
                np.random.seed(seed)
                model = model_class(**model_kwargs)
                n_params = count_parameters(model)

                acc, f1, preds, per_class, cm, history, _ = train_and_eval_pytorch(
                    model, X_tr_n, y_all[actual_train],
                    X_vl_n, y_all[actual_val],
                    X_te_n, y_all[test_idx],
                    device=device, epochs=args.epochs,
                    batch_size=args.batch_size, lr=args.lr,
                    patience=args.patience
                )

            fold_accs.append(acc)
            fold_f1s.append(f1)
            fold_preds_all.extend(preds.tolist())
            fold_true_all.extend(y_all[test_idx].tolist())
            all_cms.append(cm)
            print(f"Acc={acc*100:.2f}%, F1={f1:.4f}")

        # Aggregate confusion matrix across folds
        agg_cm = sum(all_cms)

        result = {
            "model": model_name,
            "acc_mean": np.mean(fold_accs),
            "acc_std": np.std(fold_accs),
            "f1_mean": np.mean(fold_f1s),
            "f1_std": np.std(fold_f1s),
            "n_params": n_params,
            "fold_accs": fold_accs,
            "fold_f1s": fold_f1s,
            "confusion_matrix": agg_cm.tolist(),
        }
        all_results.append(result)

        print(f"  => {model_name}: {result['acc_mean']*100:.2f}±{result['acc_std']*100:.2f}%"
              f" (F1: {result['f1_mean']:.4f}±{result['f1_std']:.4f})")

    # ── Statistical significance tests ────────────────────────────────────
    print("\n" + "=" * 70)
    print("STATISTICAL SIGNIFICANCE TESTS")
    print("=" * 70)

    # Compare full-cap model vs everything else
    fullcap_result = all_results[-1]
    for r in all_results[:-1]:
        try:
            t_stat, p_ttest = ttest_rel(fullcap_result["fold_accs"], r["fold_accs"])
        except Exception:
            p_ttest = float("nan")
        try:
            _, p_wilc = wilcoxon(
                np.array(fullcap_result["fold_accs"]) - np.array(r["fold_accs"])
            )
        except Exception:
            p_wilc = float("nan")
        r["p_ttest_vs_fullcap"] = p_ttest
        r["p_wilcoxon_vs_fullcap"] = p_wilc
        sig = "***" if p_ttest < 0.001 else "**" if p_ttest < 0.01 else "*" if p_ttest < 0.05 else "ns"
        print(f"  {fullcap_result['model']} vs {r['model']}: "
              f"t-test p={p_ttest:.4f} ({sig}), Wilcoxon p={p_wilc:.4f}")

    # ── Multi-seed stability (full-cap only) ──────────────────────────────
    print("\n" + "=" * 70)
    print("MULTI-SEED STABILITY (Full-Cap BiLSTM-Attention, 3 seeds)")
    print("=" * 70)

    seeds = [42, 123, 2025]
    seed_results = []
    for seed in seeds:
        print(f"\n  Seed {seed}...")
        # 70/10/20 stratified split
        from data_loader import get_train_val_test_split
        train_idx, val_idx, test_idx = get_train_val_test_split(
            len(y_all), y_all, train_ratio=0.7, val_ratio=0.1, seed=seed
        )
        X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
            X_all[train_idx], X_all[test_idx], X_all[val_idx]
        )
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = FullCapLSTMAttention(n_channels=6)

        acc, f1, preds, per_class, cm, history, trained_model = train_and_eval_pytorch(
            model, X_tr_n, y_all[train_idx],
            X_vl_n, y_all[val_idx],
            X_te_n, y_all[test_idx],
            device=device, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr,
            patience=args.patience
        )
        seed_results.append({
            "seed": seed, "accuracy": acc, "f1": f1,
            "per_class": per_class, "confusion_matrix": cm.tolist(),
            "history": {k: [float(v) for v in vs] for k, vs in history.items()},
        })
        print(f"    Acc={acc*100:.2f}%, F1={f1:.4f}")

        # Save best model checkpoint (seed 42)
        if seed == 42:
            ckpt_path = os.path.join(output_dir, "best_model_fullcap.pt")
            torch.save({
                "model_state_dict": trained_model.state_dict(),
                "accuracy": acc, "f1": f1, "seed": seed,
                "config": {"hidden_dim": 128, "n_layers": 2, "dropout": 0.3},
            }, ckpt_path)
            print(f"    Saved checkpoint: {ckpt_path}")

    seed_accs = [r["accuracy"] for r in seed_results]
    print(f"\n  Multi-seed Acc: {np.mean(seed_accs)*100:.2f}±{np.std(seed_accs)*100:.2f}%")

    # ── Ablation study (full-cap) ─────────────────────────────────────────
    if not args.skip_ablation:
        print("\n" + "=" * 70)
        print("ABLATION STUDY (Full-Cap BiLSTM-Attention)")
        print("=" * 70)

        ablation_results = []
        for abl_name, channels in ABLATION_CONFIGS.items():
            print(f"\n  Config: {abl_name} ({len(channels)} ch: {[CHANNEL_NAMES[c] for c in channels]})")
            X_abl = select_channels(X_all, abl_name)
            n_ch = X_abl.shape[2]

            fold_accs = []
            fold_f1s = []
            for fold_i, (train_idx, test_idx) in enumerate(
                get_kfold_splits(y_all, n_splits=args.n_folds, seed=42)
            ):
                seed = 42 + fold_i
                n_train = len(train_idx)
                val_size = max(int(0.1 * n_train), 1)
                perm = np.random.RandomState(seed).permutation(n_train)
                actual_train = train_idx[perm[val_size:]]
                actual_val = train_idx[perm[:val_size]]

                X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
                    X_abl[actual_train], X_abl[test_idx], X_abl[actual_val]
                )
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = FullCapLSTMAttention(n_channels=n_ch)

                acc, f1, _, _, _, _, _ = train_and_eval_pytorch(
                    model, X_tr_n, y_all[actual_train],
                    X_vl_n, y_all[actual_val],
                    X_te_n, y_all[test_idx],
                    device=device, epochs=args.epochs,
                    batch_size=args.batch_size, lr=args.lr,
                    patience=args.patience
                )
                fold_accs.append(acc)
                fold_f1s.append(f1)
                print(f"    Fold {fold_i+1}: Acc={acc*100:.2f}%")

            ablation_results.append({
                "config": abl_name,
                "channels": [CHANNEL_NAMES[c] for c in channels],
                "n_channels": len(channels),
                "acc_mean": np.mean(fold_accs),
                "acc_std": np.std(fold_accs),
                "f1_mean": np.mean(fold_f1s),
                "f1_std": np.std(fold_f1s),
                "fold_accs": fold_accs,
            })
            print(f"    => {abl_name}: {np.mean(fold_accs)*100:.2f}±{np.std(fold_accs)*100:.2f}%")

        abl_df = pd.DataFrame([{k: v for k, v in r.items() if k != "fold_accs"}
                                for r in ablation_results])
        abl_df.to_csv(os.path.join(output_dir, "ablation_fullcap.csv"), index=False)
        with open(os.path.join(output_dir, "ablation_fullcap_detail.json"), "w") as f:
            json.dump(ablation_results, f, indent=2, default=str)

    # ── Inference timing ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("INFERENCE TIMING")
    print("=" * 70)

    # Load best model
    model = FullCapLSTMAttention(n_channels=6).to(device)
    model.eval()

    # Single-window timing
    dummy = torch.randn(1, 100, 6).to(device)
    # Warmup
    with torch.no_grad():
        for _ in range(50):
            model(dummy)
    if device != "cpu":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(200):
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(dummy)
            if device != "cpu":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    single_ms = np.mean(times)
    single_std = np.std(times)
    print(f"  Single window: {single_ms:.3f} ± {single_std:.3f} ms")
    print(f"  Max throughput: {1000/single_ms:.0f} windows/sec")
    print(f"  At 119 Hz, stride 50: need 1 window every {50/119*1000:.1f} ms"
          f" => {'OK' if single_ms < 50/119*1000 else 'TOO SLOW'}")

    # Batch timing
    batch_dummy = torch.randn(100, 100, 6).to(device)
    with torch.no_grad():
        for _ in range(20):
            model(batch_dummy)
    batch_times = []
    with torch.no_grad():
        for _ in range(50):
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(batch_dummy)
            if device != "cpu":
                torch.cuda.synchronize()
            batch_times.append((time.perf_counter() - t0) * 1000)
    batch_ms = np.mean(batch_times)
    print(f"  Batch of 100: {batch_ms:.2f} ms ({batch_ms/100:.3f} ms/window)")

    # ── Save all results ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    # CV results table
    cv_df = pd.DataFrame([{
        "model": r["model"],
        "acc_mean": r["acc_mean"],
        "acc_std": r["acc_std"],
        "f1_mean": r["f1_mean"],
        "f1_std": r["f1_std"],
        "n_params": r["n_params"],
        "p_ttest": r.get("p_ttest_vs_fullcap", None),
    } for r in all_results])
    cv_df.to_csv(os.path.join(output_dir, "cv_results_fullcap.csv"), index=False)
    print(f"  Saved: cv_results_fullcap.csv")

    # Multi-seed results
    seed_df = pd.DataFrame([{
        "seed": r["seed"], "accuracy": r["accuracy"], "f1": r["f1"]
    } for r in seed_results])
    seed_df.to_csv(os.path.join(output_dir, "multiseed_fullcap.csv"), index=False)
    print(f"  Saved: multiseed_fullcap.csv")

    # Detailed JSON with everything
    full_output = {
        "cv_results": [{k: v for k, v in r.items()} for r in all_results],
        "seed_results": seed_results,
        "inference_timing": {
            "single_window_ms": single_ms,
            "single_window_std_ms": single_std,
            "batch_100_ms": batch_ms,
            "device": str(device),
        },
        "config": vars(args),
    }
    with open(os.path.join(output_dir, "full_results.json"), "w") as f:
        json.dump(full_output, f, indent=2, default=str)
    print(f"  Saved: full_results.json")

    # ── Print summary table ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\n{'Model':<28s} {'Accuracy':>16s} {'Macro F1':>16s} {'Params':>10s}")
    print("─" * 75)
    for r in all_results:
        params = f"{r['n_params']:,}" if r['n_params'] > 0 else "N/A"
        print(f"{r['model']:<28s} "
              f"{r['acc_mean']*100:.2f}±{r['acc_std']*100:.2f}%   "
              f"{r['f1_mean']:.4f}±{r['f1_std']:.4f}   "
              f"{params:>10s}")

    print(f"\nMulti-seed stability: {np.mean(seed_accs)*100:.2f}±{np.std(seed_accs)*100:.2f}%")
    print(f"Inference: {single_ms:.3f}ms/window on {device}")
    print(f"\nAll results saved to: {output_dir}")
    print("DONE!")


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)
