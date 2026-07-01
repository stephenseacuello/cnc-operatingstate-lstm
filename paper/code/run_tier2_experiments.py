"""
Tier 2 Experiments for ASME IMECE 2026 Paper.

Runs all additional experiments in sequence:
  1. Noise robustness (SNR 10, 20, 30 dB)
  2. Learning curve (20%, 40%, 60%, 80%, 100% of data)
  3. INT8 ONNX quantization benchmark
  4. Ensemble (BiLSTM-Attn + Transformer) voting
  5. Class-conditional attention entropy
  6. Computational cost table (FLOPs, training time, memory)

Usage:
    cd paper/code
    SENSOR_DATA_DIR=../../sensor_data python3 run_tier2_experiments.py
"""

import os
import sys
import time
import json
import math
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import (
    load_raw_data, create_sliding_windows, get_kfold_splits,
    CLASS_NAMES, extract_handcrafted_features
)
from run_fullcapacity_cv import (
    FullCapLSTMAttention, normalize_windows, train_and_eval_pytorch
)
from run_transformer_baseline import TransformerEncoder
from models import (
    count_parameters, CNN1D, VanillaLSTM, LSTMAttention,
    get_random_forest, get_svm
)


def add_noise_snr(X, snr_db):
    """Add Gaussian noise to achieve a target SNR in dB."""
    signal_power = np.mean(X ** 2, axis=(1, 2), keepdims=True)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(*X.shape).astype(np.float32) * np.sqrt(noise_power)
    return X + noise


# ==============================================================================
# 1. NOISE ROBUSTNESS
# ==============================================================================
def run_noise_robustness(X_all, y_all, device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: NOISE ROBUSTNESS")
    print("=" * 70)

    snr_levels = [None, 30, 20, 10]  # None = clean
    results = {}

    for snr in snr_levels:
        label = f"SNR={snr}dB" if snr is not None else "Clean"
        print(f"\n  {label}:")
        fold_accs, fold_f1s = [], []

        for fold_i, (train_idx, test_idx) in enumerate(
            get_kfold_splits(y_all, n_splits=5, seed=42)
        ):
            seed = 42 + fold_i
            n_train = len(train_idx)
            val_size = max(int(0.1 * n_train), 1)
            perm = np.random.RandomState(seed).permutation(n_train)
            actual_train = train_idx[perm[val_size:]]
            actual_val = train_idx[perm[:val_size]]

            X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
                X_all[actual_train], X_all[test_idx], X_all[actual_val]
            )

            # Add noise to TEST only (model trained on clean data)
            if snr is not None:
                np.random.seed(seed + 1000)
                X_te_n = add_noise_snr(X_te_n, snr)

            torch.manual_seed(seed)
            np.random.seed(seed)
            model = FullCapLSTMAttention(n_channels=6)

            acc, f1, _, _, _, _, _ = train_and_eval_pytorch(
                model, X_tr_n, y_all[actual_train],
                X_vl_n, y_all[actual_val],
                X_te_n, y_all[test_idx],
                device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
            )
            fold_accs.append(acc)
            fold_f1s.append(f1)
            print(f"    Fold {fold_i+1}: Acc={acc*100:.2f}%")

        results[label] = {
            "acc_mean": np.mean(fold_accs) * 100,
            "acc_std": np.std(fold_accs) * 100,
            "f1_mean": np.mean(fold_f1s),
            "fold_accs": fold_accs,
        }
        print(f"    => {results[label]['acc_mean']:.2f} +/- {results[label]['acc_std']:.2f}%")

    return results


# ==============================================================================
# 2. LEARNING CURVE
# ==============================================================================
def run_learning_curve(X_all, y_all, device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: LEARNING CURVE")
    print("=" * 70)

    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    results = {}

    for frac in fractions:
        label = f"{int(frac*100)}%"
        print(f"\n  Training fraction: {label}")
        fold_accs, fold_f1s = [], []

        for fold_i, (train_idx, test_idx) in enumerate(
            get_kfold_splits(y_all, n_splits=5, seed=42)
        ):
            seed = 42 + fold_i
            n_train = len(train_idx)
            val_size = max(int(0.1 * n_train), 1)
            perm = np.random.RandomState(seed).permutation(n_train)
            actual_train = train_idx[perm[val_size:]]
            actual_val = train_idx[perm[:val_size]]

            # Subsample training data (stratified)
            if frac < 1.0:
                from sklearn.model_selection import train_test_split
                keep_idx, _ = train_test_split(
                    np.arange(len(actual_train)),
                    train_size=frac,
                    stratify=y_all[actual_train],
                    random_state=seed
                )
                actual_train = actual_train[keep_idx]

            X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
                X_all[actual_train], X_all[test_idx], X_all[actual_val]
            )

            torch.manual_seed(seed)
            np.random.seed(seed)
            model = FullCapLSTMAttention(n_channels=6)

            acc, f1, _, _, _, _, _ = train_and_eval_pytorch(
                model, X_tr_n, y_all[actual_train],
                X_vl_n, y_all[actual_val],
                X_te_n, y_all[test_idx],
                device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
            )
            fold_accs.append(acc)
            fold_f1s.append(f1)
            print(f"    Fold {fold_i+1}: Acc={acc*100:.2f}% (n_train={len(actual_train)})")

        results[label] = {
            "frac": frac,
            "n_train_approx": int(frac * 0.9 * len(y_all) * 0.8),  # approx
            "acc_mean": np.mean(fold_accs) * 100,
            "acc_std": np.std(fold_accs) * 100,
            "f1_mean": np.mean(fold_f1s),
            "fold_accs": fold_accs,
        }
        print(f"    => {results[label]['acc_mean']:.2f} +/- {results[label]['acc_std']:.2f}%")

    return results


# ==============================================================================
# 3. INT8 QUANTIZATION
# ==============================================================================
def run_int8_quantization(X_all, y_all, device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: INT8 ONNX QUANTIZATION")
    print("=" * 70)

    import onnx
    import onnxruntime as ort

    # Train one model on 80/20 split
    from data_loader import get_train_val_test_split
    train_idx, val_idx, test_idx = get_train_val_test_split(
        len(y_all), y_all, train_ratio=0.7, val_ratio=0.1, seed=42
    )
    X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
        X_all[train_idx], X_all[test_idx], X_all[val_idx]
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model = FullCapLSTMAttention(n_channels=6)
    acc_orig, _, _, _, _, _, trained_model = train_and_eval_pytorch(
        model, X_tr_n, y_all[train_idx],
        X_vl_n, y_all[val_idx],
        X_te_n, y_all[test_idx],
        device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
    )
    print(f"  Original FP32 accuracy: {acc_orig*100:.2f}%")

    # Export to ONNX
    trained_model = trained_model.cpu()
    trained_model.eval()
    dummy = torch.randn(1, 100, 6)
    onnx_fp32_path = "/tmp/bilstm_fp32.onnx"
    onnx_int8_path = "/tmp/bilstm_int8.onnx"

    torch.onnx.export(
        trained_model, dummy, onnx_fp32_path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17
    )
    fp32_size = os.path.getsize(onnx_fp32_path) / 1024  # KB

    # INT8 dynamic quantization
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(
        onnx_fp32_path, onnx_int8_path,
        weight_type=QuantType.QInt8
    )
    int8_size = os.path.getsize(onnx_int8_path) / 1024  # KB

    print(f"  FP32 model size: {fp32_size:.1f} KB")
    print(f"  INT8 model size: {int8_size:.1f} KB")
    print(f"  Compression ratio: {fp32_size/int8_size:.2f}x")

    # Benchmark FP32 vs INT8
    def benchmark_onnx(model_path, X_test, n_warmup=50, n_runs=200):
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name

        # Single window
        single = X_test[:1].astype(np.float32)
        for _ in range(n_warmup):
            sess.run(None, {input_name: single})
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            sess.run(None, {input_name: single})
            times.append((time.perf_counter() - t0) * 1000)
        single_ms = np.mean(times)
        single_std = np.std(times)

        # Accuracy
        preds = sess.run(None, {input_name: X_test.astype(np.float32)})[0]
        pred_labels = np.argmax(preds, axis=1)
        return single_ms, single_std, pred_labels

    fp32_ms, fp32_std, fp32_preds = benchmark_onnx(onnx_fp32_path, X_te_n)
    int8_ms, int8_std, int8_preds = benchmark_onnx(onnx_int8_path, X_te_n)

    fp32_acc = accuracy_score(y_all[test_idx], fp32_preds)
    int8_acc = accuracy_score(y_all[test_idx], int8_preds)

    print(f"\n  FP32 ONNX: {fp32_ms:.3f} +/- {fp32_std:.3f} ms, Acc={fp32_acc*100:.2f}%")
    print(f"  INT8 ONNX: {int8_ms:.3f} +/- {int8_std:.3f} ms, Acc={int8_acc*100:.2f}%")
    print(f"  Speedup: {fp32_ms/int8_ms:.2f}x")
    print(f"  Accuracy retention: {int8_acc/fp32_acc*100:.2f}%")

    results = {
        "fp32_size_kb": fp32_size,
        "int8_size_kb": int8_size,
        "compression": fp32_size / int8_size,
        "fp32_ms": fp32_ms, "fp32_std": fp32_std, "fp32_acc": fp32_acc * 100,
        "int8_ms": int8_ms, "int8_std": int8_std, "int8_acc": int8_acc * 100,
        "speedup": fp32_ms / int8_ms,
    }

    # Cleanup
    os.remove(onnx_fp32_path)
    os.remove(onnx_int8_path)
    return results


# ==============================================================================
# 4. ENSEMBLE (BiLSTM-Attn + Transformer)
# ==============================================================================
def run_ensemble(X_all, y_all, device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: ENSEMBLE (BiLSTM-Attn + Transformer)")
    print("=" * 70)

    fold_accs_lstm, fold_accs_tf, fold_accs_ens = [], [], []
    fold_f1s_ens = []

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

        # Train BiLSTM-Attn
        torch.manual_seed(seed)
        np.random.seed(seed)
        lstm_model = FullCapLSTMAttention(n_channels=6)
        acc_lstm, _, _, _, _, _, lstm_model = train_and_eval_pytorch(
            lstm_model, X_tr_n, y_all[actual_train],
            X_vl_n, y_all[actual_val],
            X_te_n, y_all[test_idx],
            device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
        )

        # Train Transformer
        torch.manual_seed(seed)
        np.random.seed(seed)
        tf_model = TransformerEncoder(n_channels=6)
        acc_tf, _, _, _, _, _, tf_model = train_and_eval_pytorch(
            tf_model, X_tr_n, y_all[actual_train],
            X_vl_n, y_all[actual_val],
            X_te_n, y_all[test_idx],
            device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
        )

        # Ensemble: average probabilities
        X_te_t = torch.FloatTensor(X_te_n).to(device)
        lstm_model.eval()
        tf_model.eval()
        with torch.no_grad():
            lstm_probs = torch.softmax(lstm_model(X_te_t), dim=1).cpu().numpy()
            tf_probs = torch.softmax(tf_model(X_te_t), dim=1).cpu().numpy()

        avg_probs = (lstm_probs + tf_probs) / 2.0
        ens_preds = np.argmax(avg_probs, axis=1)
        acc_ens = accuracy_score(y_all[test_idx], ens_preds)
        f1_ens = f1_score(y_all[test_idx], ens_preds, average="macro")

        fold_accs_lstm.append(acc_lstm)
        fold_accs_tf.append(acc_tf)
        fold_accs_ens.append(acc_ens)
        fold_f1s_ens.append(f1_ens)
        print(f"LSTM={acc_lstm*100:.2f}%, TF={acc_tf*100:.2f}%, Ens={acc_ens*100:.2f}%")

    results = {
        "lstm_acc": np.mean(fold_accs_lstm) * 100,
        "lstm_std": np.std(fold_accs_lstm) * 100,
        "tf_acc": np.mean(fold_accs_tf) * 100,
        "tf_std": np.std(fold_accs_tf) * 100,
        "ens_acc": np.mean(fold_accs_ens) * 100,
        "ens_std": np.std(fold_accs_ens) * 100,
        "ens_f1": np.mean(fold_f1s_ens),
        "fold_accs_ens": fold_accs_ens,
    }
    print(f"\n  BiLSTM-Attn: {results['lstm_acc']:.2f} +/- {results['lstm_std']:.2f}%")
    print(f"  Transformer: {results['tf_acc']:.2f} +/- {results['tf_std']:.2f}%")
    print(f"  Ensemble:    {results['ens_acc']:.2f} +/- {results['ens_std']:.2f}%")
    return results


# ==============================================================================
# 5. CLASS-CONDITIONAL ATTENTION ENTROPY
# ==============================================================================
def run_attention_entropy(X_all, y_all, device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 5: CLASS-CONDITIONAL ATTENTION ENTROPY")
    print("=" * 70)

    # Train one model
    from data_loader import get_train_val_test_split
    train_idx, val_idx, test_idx = get_train_val_test_split(
        len(y_all), y_all, train_ratio=0.7, val_ratio=0.1, seed=42
    )
    X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
        X_all[train_idx], X_all[test_idx], X_all[val_idx]
    )

    torch.manual_seed(42)
    np.random.seed(42)
    model = FullCapLSTMAttention(n_channels=6)
    _, _, _, _, _, _, model = train_and_eval_pytorch(
        model, X_tr_n, y_all[train_idx],
        X_vl_n, y_all[val_idx],
        X_te_n, y_all[test_idx],
        device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
    )

    # Get attention weights for all test data
    model.eval()
    X_te_t = torch.FloatTensor(X_te_n).to(device)
    with torch.no_grad():
        _, attn_weights = model(X_te_t, return_attention=True)
        attn_weights = attn_weights.cpu().numpy()  # (n_test, T)

    # Compute entropy per window: H = -sum(alpha * log(alpha))
    eps = 1e-10
    entropy = -np.sum(attn_weights * np.log(attn_weights + eps), axis=1)
    max_entropy = np.log(attn_weights.shape[1])  # uniform distribution entropy

    # Per-class statistics
    y_test = y_all[test_idx]
    results = {}
    print(f"\n  {'Class':<12s} {'Mean H':>8s} {'Std H':>8s} {'Norm H':>8s}")
    print("  " + "-" * 40)
    for c in range(5):
        mask = y_test == c
        h_mean = np.mean(entropy[mask])
        h_std = np.std(entropy[mask])
        h_norm = h_mean / max_entropy
        results[CLASS_NAMES[c]] = {
            "entropy_mean": float(h_mean),
            "entropy_std": float(h_std),
            "normalized_entropy": float(h_norm),
            "n_samples": int(mask.sum()),
        }
        print(f"  {CLASS_NAMES[c]:<12s} {h_mean:>8.4f} {h_std:>8.4f} {h_norm:>8.4f}")

    results["max_entropy"] = float(max_entropy)
    results["overall_mean"] = float(np.mean(entropy))
    print(f"\n  Max possible entropy (uniform): {max_entropy:.4f}")
    return results


# ==============================================================================
# 6. COMPUTATIONAL COST TABLE
# ==============================================================================
def run_compute_cost(X_all, y_all, device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 6: COMPUTATIONAL COST TABLE")
    print("=" * 70)

    # Prepare data (one fold)
    train_idx, test_idx = next(get_kfold_splits(y_all, n_splits=5, seed=42))
    n_train = len(train_idx)
    val_size = max(int(0.1 * n_train), 1)
    perm = np.random.RandomState(42).permutation(n_train)
    actual_train = train_idx[perm[val_size:]]
    actual_val = train_idx[perm[:val_size]]
    X_tr_n, X_vl_n, X_te_n, _ = normalize_windows(
        X_all[actual_train], X_all[test_idx], X_all[actual_val]
    )

    X_feat, _ = extract_handcrafted_features(X_all)

    models_config = [
        ("Random Forest", "classical", get_random_forest, {}),
        ("SVM (RBF)", "classical", get_svm, {}),
        ("1D CNN", "pytorch", CNN1D, {"n_channels": 6}),
        ("Vanilla BiLSTM", "pytorch", VanillaLSTM, {"n_channels": 6}),
        ("BiLSTM-Attn (H=32)", "pytorch", LSTMAttention, {"n_channels": 6}),
        ("Transformer Enc.", "pytorch", TransformerEncoder, {"n_channels": 6}),
        ("BiLSTM-Attn (H=128)", "pytorch", FullCapLSTMAttention, {"n_channels": 6}),
    ]

    results = []
    for model_name, model_type, model_class, kwargs in models_config:
        print(f"\n  {model_name}:")

        if model_type == "classical":
            model = model_class(seed=42)
            # Training time
            t0 = time.perf_counter()
            model.fit(X_feat[actual_train], y_all[actual_train])
            train_time = time.perf_counter() - t0

            # Inference time (single sample)
            single = X_feat[test_idx[:1]]
            times = []
            for _ in range(500):
                t0 = time.perf_counter()
                model.predict(single)
                times.append((time.perf_counter() - t0) * 1000)
            inf_ms = np.mean(times)

            n_params = "N/A"
            mem_mb = "N/A"
            results.append({
                "model": model_name, "params": n_params,
                "train_time_s": train_time, "inf_ms": inf_ms,
                "mem_mb": mem_mb,
            })

        else:
            torch.manual_seed(42)
            model = model_class(**kwargs)
            n_params = count_parameters(model)

            # Memory estimate (parameters * 4 bytes for float32)
            mem_mb = n_params * 4 / (1024 * 1024)

            # Training time
            model_copy = model_class(**kwargs).to(device)
            t0 = time.perf_counter()
            _, _, _, _, _, _, _ = train_and_eval_pytorch(
                model_copy, X_tr_n, y_all[actual_train],
                X_vl_n, y_all[actual_val],
                X_te_n, y_all[test_idx],
                device=device, epochs=80, batch_size=64, lr=1e-3, patience=15
            )
            train_time = time.perf_counter() - t0

            # Inference time on CPU
            model_cpu = model_class(**kwargs).cpu()
            model_cpu.eval()
            dummy = torch.randn(1, 100, 6)
            # warmup
            with torch.no_grad():
                for _ in range(50):
                    model_cpu(dummy)
            times = []
            with torch.no_grad():
                for _ in range(200):
                    t0 = time.perf_counter()
                    model_cpu(dummy)
                    times.append((time.perf_counter() - t0) * 1000)
            inf_ms = np.mean(times)

            results.append({
                "model": model_name, "params": f"{n_params:,}",
                "train_time_s": train_time, "inf_ms": inf_ms,
                "mem_mb": f"{mem_mb:.2f}",
            })

        print(f"    Params: {results[-1]['params']}, "
              f"Train: {results[-1]['train_time_s']:.1f}s, "
              f"Inf: {results[-1]['inf_ms']:.3f}ms")

    return results


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    data_dir = os.path.abspath(os.environ.get("SENSOR_DATA_DIR", "../../sensor_data"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Data dir: {data_dir}")

    print("\nLoading data...")
    samples, labels = load_raw_data(data_dir)
    X_all, y_all, sids = create_sliding_windows(samples, labels, window_size=100, stride=50)
    print(f"  Windows: {X_all.shape}")

    all_results = {}

    # 1. Noise robustness
    all_results["noise_robustness"] = run_noise_robustness(X_all, y_all, device)

    # 2. Learning curve
    all_results["learning_curve"] = run_learning_curve(X_all, y_all, device)

    # 3. INT8 quantization
    all_results["int8_quantization"] = run_int8_quantization(X_all, y_all, device)

    # 4. Ensemble
    all_results["ensemble"] = run_ensemble(X_all, y_all, device)

    # 5. Attention entropy
    all_results["attention_entropy"] = run_attention_entropy(X_all, y_all, device)

    # 6. Compute cost
    all_results["compute_cost"] = run_compute_cost(X_all, y_all, device)

    # Save all results
    output_path = os.path.join(os.path.dirname(__file__), "..", "results", "tier2_results.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n\nAll results saved to: {output_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY OF ALL TIER 2 EXPERIMENTS")
    print("=" * 70)
    print(json.dumps(all_results, indent=2, default=str))


if __name__ == "__main__":
    main()
