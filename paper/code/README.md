# CNC Operating State Classification — GPU Experiment Scripts

## Overview
These scripts run the full-capacity experiments for the ASME IMECE 2026 paper:
1. **5-fold CV** across all models (RF, SVM, 1D CNN, Vanilla BiLSTM, BiLSTM-Attn H=32, BiLSTM-Attn H=128/L=2)
2. **Multi-seed stability** (3 seeds) for the full-capacity BiLSTM-Attention
3. **Ablation study** (6 sensor configurations) with the full-capacity model
4. **W&B Bayesian sweep** (150 runs) to verify/reproduce the best hyperparameters

## Setup

```bash
# 1. Clone or copy this folder to the GPU machine
# 2. Install dependencies
pip install -r requirements.txt

# 3. Login to W&B (for sweep only)
wandb login
```

## File Structure
```
code/
├── data_loader.py          # Shared data loading (CSV → sliding windows)
├── models.py               # All model definitions (RF, SVM, CNN, LSTM, LSTM-Attn)
├── run_fullcapacity_cv.py  # Main experiment: 5-fold CV + multi-seed + ablation
├── wandb_sweep.yaml        # W&B sweep configuration
├── wandb_sweep_runner.py   # Called by wandb agent for each trial
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Running the Experiments

### Step 1: Full-Capacity Cross-Validation (≈30-60 min on GPU)

```bash
# With GPU (recommended)
python run_fullcapacity_cv.py --data_dir /path/to/sensor_data --gpu 0

# CPU fallback (much slower)
python run_fullcapacity_cv.py --data_dir /path/to/sensor_data --gpu -1

# Custom settings
python run_fullcapacity_cv.py \
    --data_dir /path/to/sensor_data \
    --gpu 0 \
    --epochs 100 \
    --patience 20 \
    --batch_size 64 \
    --lr 1e-3 \
    --output_dir ./results

# Skip baselines if you only want the full-capacity model
python run_fullcapacity_cv.py \
    --data_dir /path/to/sensor_data \
    --gpu 0 \
    --skip_baselines
```

**What it produces:**
- `results/cv_results_fullcap.csv` — Model comparison table (accuracy, F1, params, p-values)
- `results/multiseed_fullcap.csv` — Multi-seed stability results
- `results/ablation_fullcap.csv` — Ablation study results
- `results/full_results.json` — Everything in one JSON (including confusion matrices, per-class metrics, training histories)
- `results/best_model_fullcap.pt` — Best model checkpoint

### Step 2: W&B Hyperparameter Sweep (≈2-4 hours for 150 runs on GPU)

```bash
# Set the data directory
export SENSOR_DATA_DIR=/path/to/sensor_data

# Create the sweep (returns a SWEEP_ID)
wandb sweep wandb_sweep.yaml

# Launch the agent (replace SWEEP_ID)
wandb agent YOUR_USERNAME/PROJECT_NAME/SWEEP_ID

# For multi-GPU parallelism (in separate terminals):
CUDA_VISIBLE_DEVICES=0 wandb agent YOUR_USERNAME/PROJECT_NAME/SWEEP_ID
CUDA_VISIBLE_DEVICES=1 wandb agent YOUR_USERNAME/PROJECT_NAME/SWEEP_ID
```

**What it produces:**
- W&B dashboard with all 150 runs
- Parallel coordinates plot for hyperparameter importance
- Best config and corresponding test accuracy
- Confusion matrices and per-class metrics for each run

### Step 3: Generate Updated Paper Figures

After experiments finish, use the results to regenerate publication figures:
```bash
# TODO: Run gen_paper_figures.py with the new results
# (We'll create this script next if needed)
```

## Sensor Data Format
The `sensor_data/` folder should contain 125 CSV files:
- 25 files each for: `on_*.csv`, `off_*.csv`, `idle_*.csv`, `endmill_*.csv`, `endmill2_*.csv`
- Each CSV has columns: `Timestamp, Accel_X, Accel_Y, Accel_Z, Gyro_X, Gyro_Y, Gyro_Z`
- ~500 rows per file at 119 Hz sampling rate

## Expected Results
From our reduced-capacity CPU runs:
- RF: 99.82%, SVM: 99.82%, 1D CNN: 99.47%, Vanilla BiLSTM: 93.33%, BiLSTM-Attn (H=32): 98.67%
- Full W&B sweep best: 99.52% (H=128, L=2, lr=2.88e-3, bs=128, AdamW)

The full-capacity GPU runs should reproduce or improve on these numbers.

## Notes
- The full-capacity model (H=128, L=2) has ~330K parameters vs ~10K for H=32
- Per-channel z-score normalization is applied automatically (critical for LSTM convergence)
- Early stopping prevents overfitting; patience=15 by default
- All random seeds are fixed for reproducibility
