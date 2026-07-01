#!/usr/bin/env bash
# ==============================================================================
# Reproducibility Script — CNC Operating State LSTM (ASME IMECE 2026, revised)
#
# Reproduces every experiment, result file, and figure used in the revised
# manuscript from the raw sensor data in sensor_data/.
#
# Prerequisites:  pip install -r requirements.txt
# GPU recommended (set CUDA_VISIBLE_DEVICES="" to force CPU-only).
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="${PROJECT_ROOT}/paper/code"
RESULTS_DIR="${PROJECT_ROOT}/paper/results"
FIGURES_DIR="${PROJECT_ROOT}/paper/figures"
export SENSOR_DATA_DIR="${PROJECT_ROOT}/sensor_data"
export FIGURES_DIR

echo "========================================"
echo "CNC Operating State LSTM — Full Pipeline"
echo "========================================"
echo "Project root : ${PROJECT_ROOT}"
echo "Sensor data  : ${SENSOR_DATA_DIR}"
echo "Results      : ${RESULTS_DIR}"
echo "Figures      : ${FIGURES_DIR}"
echo ""

# Check sensor data exists
if [ ! -d "${SENSOR_DATA_DIR}" ] || [ -z "$(ls ${SENSOR_DATA_DIR}/*.csv 2>/dev/null)" ]; then
    echo "ERROR: No CSV files found in ${SENSOR_DATA_DIR}"
    exit 1
fi

mkdir -p "${RESULTS_DIR}" "${FIGURES_DIR}"

# ==============================================================================
# EXPERIMENTS
# ==============================================================================
cd "${CODE_DIR}"

echo ""
echo "========== Step 1: Full-capacity 5-fold CV + baselines + ablation + multi-seed =========="
# -> full_results.json, cv_results_fullcap.csv, ablation_fullcap*.{csv,json},
#    multiseed_fullcap.csv, best_model_fullcap.pt
python3 run_fullcapacity_cv.py --data_dir "${SENSOR_DATA_DIR}" --output_dir "${RESULTS_DIR}"

echo ""
echo "========== Step 2: Transformer encoder baseline =========="
python3 run_transformer_baseline.py

echo ""
echo "========== Step 3: GroupKFold (recording-level) CV — all 7 models =========="
# -> groupkfold_results.json   (recording-aware headline: BiLSTM-Attn H=128 = 98.40% +/- 1.79%)
python3 run_groupkfold_cv.py

echo ""
echo "========== Step 4: Stress-test study (low-data + low-SNR sweeps) =========="
# -> stress_tests.json   (revision's central experiment: noise-robustness divergence)
python3 run_stress_tests.py --data_dir "${SENSOR_DATA_DIR}" --output_dir "${RESULTS_DIR}"

echo ""
echo "========== Step 5: Tier-2 (learning curve + INT8 ONNX quantization) =========="
# -> tier2_results.json   Provides the learning-curve figure and INT8 ONNX metrics
#    (2.58 ms, 545 KB) used in the paper. NOTE: the tier-2 noise sub-experiment is
#    SUPERSEDED by the Step-4 stress test and is not used in the revised manuscript.
python3 run_tier2_experiments.py

# ==============================================================================
# FIGURES  (only those used by the revised manuscript are regenerated below)
# ==============================================================================
echo ""
echo "========== Step 6: Generate figures =========="
cd "${PROJECT_ROOT}"
python3 scripts/generate_fft_psd.py                                     # fft_psd.pdf
python3 paper/code/gen_sensor_signals.py                                # sensor_signals.pdf
python3 paper/code/gen_cm_tsne.py                                       # cm_tsne.pdf
python3 paper/code/gen_stress_figure.py                                 # stress_tests.pdf
python3 paper/code/gen_paper_figures.py --data_dir "${SENSOR_DATA_DIR}" \
        --results_dir "${RESULTS_DIR}" --output_dir "${FIGURES_DIR}"      # attention_heatmap.pdf, feature_importance.pdf
python3 paper/code/gen_tier2_figures.py                                 # learning_curve.pdf

# ------------------------------------------------------------------------------
# NOTE: run_augmentation_experiment.py and the W&B sweep (wandb_sweep_runner.py)
# were part of earlier drafts and are NOT part of the revised manuscript. They
# remain in paper/code/ for completeness but are intentionally not run here.
# Figures Picture1.png / Picture2.jpg are photographs of the testbed (not generated).
# ------------------------------------------------------------------------------

echo ""
echo "========================================"
echo "ALL STEPS COMPLETE"
echo "========================================"
echo "Results -> ${RESULTS_DIR}/"
echo "Figures -> ${FIGURES_DIR}/"
echo ""
echo "To compile the paper:"
echo "  cd paper && pdflatex main_revised && bibtex main_revised && pdflatex main_revised && pdflatex main_revised"
echo "  (or upload paper/ to Overleaf and set main_revised.tex as the main document)"
