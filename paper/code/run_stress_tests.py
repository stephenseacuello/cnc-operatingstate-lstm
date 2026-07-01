"""
Stress-test experiments for the ASME IMECE 2026 revision (Reviewer response).

Both reviewers note that all models exceed 99% under benign conditions, so the
benchmark does not separate them. This script characterizes *where* the models
diverge by stressing the task along two axes:

  Experiment 1 (low-data):  train on shrinking fractions {5,10,25,50,100}% of
                            each fold's training windows; evaluate on the clean
                            held-out fold. Reveals data efficiency / sample
                            complexity differences across model families.

  Experiment 2 (low-SNR):   train once per fold on full clean data; evaluate the
                            held-out fold under additive per-channel Gaussian
                            noise at SNR {clean, 20, 10, 5, 0} dB. Reveals
                            noise robustness differences (handcrafted-feature
                            classical models vs. raw-input deep models).

All 7 model families from the paper are evaluated under identical 5-fold
stratified CV (seed 42), matching run_fullcapacity_cv.py.

Usage:
    cd paper/code
    python3 run_stress_tests.py --data_dir ../../sensor_data --gpu 0
    python3 run_stress_tests.py --data_dir ../../sensor_data --quick   # smoke test
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sklearn.metrics import accuracy_score, f1_score
from data_loader import (
    load_raw_data, create_sliding_windows, extract_handcrafted_features,
    get_kfold_splits, CLASS_NAMES,
)
from models import (
    get_random_forest, get_svm, CNN1D, VanillaLSTM, LSTMAttention,
    count_parameters,
)
from run_fullcapacity_cv import (
    FullCapLSTMAttention, normalize_windows, train_and_eval_pytorch,
)
from run_transformer_baseline import TransformerEncoder


# ── Model registry (matches the paper's 7 families) ──────────────────────────
def model_registry():
    return [
        ("Random Forest",        "classical", lambda seed: get_random_forest(seed)),
        ("SVM (RBF)",            "classical", lambda seed: get_svm(seed)),
        ("1D CNN",               "torch",     lambda: CNN1D(n_channels=6)),
        ("Vanilla BiLSTM",       "torch",     lambda: VanillaLSTM(n_channels=6)),
        ("BiLSTM-Attn (H=32)",   "torch",     lambda: LSTMAttention(n_channels=6)),
        ("BiLSTM-Attn (H=128)",  "torch",     lambda: FullCapLSTMAttention(n_channels=6)),
        ("Transformer Enc.",     "torch",     lambda: TransformerEncoder(n_channels=6)),
    ]


def add_per_channel_noise(X, snr_db, rng):
    """Additive Gaussian noise on raw windows, scaled per channel to target SNR.

    SNR (dB) = 10 log10(P_signal / P_noise), computed per channel from the
    channel's mean power over the supplied windows.
    """
    if snr_db is None:
        return X
    Xn = X.copy()
    for c in range(X.shape[2]):
        sig = X[:, :, c]
        p_sig = float(np.mean(sig ** 2))
        if p_sig <= 0:
            continue
        p_noise = p_sig / (10.0 ** (snr_db / 10.0))
        Xn[:, :, c] = sig + rng.normal(0.0, np.sqrt(p_noise), size=sig.shape)
    return Xn


def stratified_subsample(idx, y, frac, seed):
    """Return a stratified subset of `idx` keeping `frac` of each class
    (at least 1 per class)."""
    if frac >= 1.0:
        return idx
    rng = np.random.RandomState(seed)
    keep = []
    for cls in np.unique(y[idx]):
        cls_idx = idx[y[idx] == cls]
        n_keep = max(1, int(round(frac * len(cls_idx))))
        sel = rng.choice(cls_idx, size=n_keep, replace=False)
        keep.append(sel)
    out = np.concatenate(keep)
    rng.shuffle(out)
    return out


def carve_val(train_sub, seed, val_frac=0.1):
    """Split a training-index array into (train, val)."""
    n = len(train_sub)
    val_size = max(int(val_frac * n), 1)
    perm = np.random.RandomState(seed).permutation(n)
    return train_sub[perm[val_size:]], train_sub[perm[:val_size]]


def eval_classical(make, seed, X_feat_tr, y_tr, X_feat_te, y_te):
    model = make(seed)
    model.fit(X_feat_tr, y_tr)
    preds = model.predict(X_feat_te)
    return accuracy_score(y_te, preds), f1_score(y_te, preds, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../../sensor_data")
    ap.add_argument("--output_dir", type=str, default="../results")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if (args.gpu >= 0 and torch.cuda.is_available()) else "cpu"
    print(f"Device: {device}")

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    fractions = [0.05, 0.10, 0.25, 0.50, 1.00]
    snrs = [None, 20, 10, 5, 0]
    n_folds = 5
    if args.quick:
        fractions = [0.05, 1.00]
        snrs = [None, 0]
        n_folds = 2
        args.epochs = 12

    print("Loading data...")
    samples, labels = load_raw_data(data_dir)
    X_all, y_all, _ = create_sliding_windows(samples, labels, window_size=100, stride=50)
    print(f"  windows: {X_all.shape}, classes: {np.bincount(y_all)}")

    models = model_registry()
    if args.quick:
        models = [m for m in models if m[0] in ("SVM (RBF)", "1D CNN", "BiLSTM-Attn (H=128)")]

    # Pre-compute fold splits once (reused by both experiments).
    folds = list(get_kfold_splits(y_all, n_splits=n_folds, seed=42))

    lowdata = {m[0]: {f"{int(fr*100)}": [] for fr in fractions} for m in models}
    noise = {m[0]: {("clean" if s is None else str(s)): [] for s in snrs} for m in models}

    # ── Experiment 1: low-data sweep ─────────────────────────────────────────
    print("\n" + "=" * 70 + "\nEXPERIMENT 1: LOW-DATA SWEEP\n" + "=" * 70)
    t_start = time.time()
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        seed = 42 + fold_i
        Xte_raw = X_all[test_idx]
        yte = y_all[test_idx]
        Xfeat_te, _ = extract_handcrafted_features(Xte_raw)
        for fr in fractions:
            sub = stratified_subsample(train_idx, y_all, fr, seed=seed)
            for name, kind, make in models:
                if kind == "classical":
                    Xfeat_tr, _ = extract_handcrafted_features(X_all[sub])
                    acc, f1 = eval_classical(make, seed, Xfeat_tr, y_all[sub], Xfeat_te, yte)
                else:
                    tr, vl = carve_val(sub, seed)
                    Xtr_n, Xvl_n, Xte_n, _ = normalize_windows(X_all[tr], Xte_raw, X_all[vl])
                    torch.manual_seed(seed); np.random.seed(seed)
                    model = make()
                    acc, f1, *_ = train_and_eval_pytorch(
                        model, Xtr_n, y_all[tr], Xvl_n, y_all[vl], Xte_n, yte,
                        device=device, epochs=args.epochs, batch_size=args.batch_size,
                        lr=args.lr, patience=args.patience)
                lowdata[name][f"{int(fr*100)}"].append(float(acc))
            print(f"  fold {fold_i+1} frac {int(fr*100):3d}% done "
                  f"({len(sub)} train windows)  [{time.time()-t_start:.0f}s]")
        # checkpoint partial
        with open(os.path.join(out_dir, "stress_tests.json"), "w") as f:
            json.dump({"lowdata": lowdata, "noise": noise,
                       "meta": {"fractions": fractions,
                                "snrs": ["clean" if s is None else s for s in snrs],
                                "n_folds": n_folds, "partial": True}}, f, indent=2)

    # ── Experiment 2: low-SNR sweep (train once per fold on clean data) ──────
    print("\n" + "=" * 70 + "\nEXPERIMENT 2: LOW-SNR SWEEP\n" + "=" * 70)
    t_start = time.time()
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        seed = 42 + fold_i
        Xte_raw = X_all[test_idx]
        yte = y_all[test_idx]
        tr, vl = carve_val(train_idx, seed)
        # Train each torch model once on clean data; classical fit once on clean feats.
        trained = {}
        for name, kind, make in models:
            if kind == "classical":
                Xfeat_tr, _ = extract_handcrafted_features(X_all[tr])
                m = make(seed); m.fit(Xfeat_tr, y_all[tr])
                trained[name] = ("classical", m)
            else:
                Xtr_n, Xvl_n, _, scaler = normalize_windows(X_all[tr], Xte_raw, X_all[vl])
                torch.manual_seed(seed); np.random.seed(seed)
                model = make()
                # train via helper (returns trained model as last item)
                _a, _f, _p, _pc, _cm, _h, tm = train_and_eval_pytorch(
                    model, Xtr_n, y_all[tr], Xvl_n, y_all[vl],
                    scaler.transform(Xte_raw.reshape(-1, 6)).reshape(Xte_raw.shape), yte,
                    device=device, epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, patience=args.patience)
                trained[name] = ("torch", tm, scaler)
        # Evaluate at each SNR on noisy test windows.
        rng = np.random.RandomState(1000 + fold_i)
        for s in snrs:
            key = "clean" if s is None else str(s)
            Xte_noisy = add_per_channel_noise(Xte_raw, s, rng)
            Xfeat_te_noisy, _ = extract_handcrafted_features(Xte_noisy)
            for name, kind, make in models:
                t = trained[name]
                if t[0] == "classical":
                    preds = t[1].predict(Xfeat_te_noisy)
                    acc = accuracy_score(yte, preds)
                else:
                    _, tm, scaler = t
                    Xte_n = scaler.transform(Xte_noisy.reshape(-1, 6)).reshape(Xte_noisy.shape)
                    tm.eval()
                    with torch.no_grad():
                        logits = tm(torch.FloatTensor(Xte_n).to(device))
                        preds = logits.argmax(1).cpu().numpy()
                    acc = accuracy_score(yte, preds)
                noise[name][key].append(float(acc))
            print(f"  fold {fold_i+1} SNR {key:>5s} done  [{time.time()-t_start:.0f}s]")
        with open(os.path.join(out_dir, "stress_tests.json"), "w") as f:
            json.dump({"lowdata": lowdata, "noise": noise,
                       "meta": {"fractions": fractions,
                                "snrs": ["clean" if s is None else s for s in snrs],
                                "n_folds": n_folds, "partial": True}}, f, indent=2)

    # ── Summaries ────────────────────────────────────────────────────────────
    def summarize(d):
        return {m: {k: [round(100*np.mean(v), 2), round(100*np.std(v), 2)]
                    for k, v in lv.items()} for m, lv in d.items()}

    final = {
        "lowdata_raw": lowdata, "noise_raw": noise,
        "lowdata_summary": summarize(lowdata), "noise_summary": summarize(noise),
        "meta": {"fractions": fractions,
                 "snrs": ["clean" if s is None else s for s in snrs],
                 "n_folds": n_folds, "partial": False, "device": str(device)},
    }
    with open(os.path.join(out_dir, "stress_tests.json"), "w") as f:
        json.dump(final, f, indent=2)

    print("\n" + "=" * 70 + "\nLOW-DATA SUMMARY (accuracy %)\n" + "=" * 70)
    hdr = "Model".ljust(24) + "".join(f"{int(fr*100):>8d}%" for fr in fractions)
    print(hdr)
    for name in [m[0] for m in models]:
        row = name.ljust(24) + "".join(
            f"{final['lowdata_summary'][name][f'{int(fr*100)}'][0]:>9.2f}" for fr in fractions)
        print(row)

    print("\n" + "=" * 70 + "\nLOW-SNR SUMMARY (accuracy %)\n" + "=" * 70)
    cols = ["clean" if s is None else str(s) for s in snrs]
    print("Model".ljust(24) + "".join(f"{c:>9s}" for c in cols))
    for name in [m[0] for m in models]:
        row = name.ljust(24) + "".join(
            f"{final['noise_summary'][name][c][0]:>9.2f}" for c in cols)
        print(row)

    print(f"\nSaved: {os.path.join(out_dir, 'stress_tests.json')}\nDONE!")


if __name__ == "__main__":
    main()
