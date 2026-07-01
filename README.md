# CNC Operating State Classification with BiLSTM-Attention

Code and data for the ASME IMECE 2026 paper:

> **Desktop CNC Milling Machine Operating State Classification Using Inertial
> Vibration Data and BiLSTM-Attention**
> Stephen S. Eacuello, Department of Industrial Systems Engineering,
> University of Rhode Island. Paper No. IMECE2026-193236.

Five operating states of a desktop CNC mill (a CoastRunner CR-1) are classified
from a **single low-cost 6-axis IMU** (Arduino Nano 33 BLE Sense / LSM9DS1),
logged at an effective **9.53 Hz**. A bidirectional LSTM with an additive
attention layer (H=128, 2 layers, ~536K parameters) is compared against
classical (Random Forest, SVM), convolutional (1D CNN), recurrent (vanilla
BiLSTM), and Transformer baselines under both stratified and recording-level
(GroupKFold) cross-validation, plus low-data and low-SNR stress tests.

## Operating states (5 classes)

| Label      | CSV prefix    | Description                     |
|------------|---------------|---------------------------------|
| Engraving  | `on_`         | Spindle engraving pass          |
| Off        | `off_`        | Machine powered off             |
| Idle       | `idle_`       | Powered, spindle idle           |
| EndMill    | `endmill_`    | End-milling cut                 |
| DeepMill   | `endmill2_`   | Deep end-milling cut            |

25 recordings per class × 500 time steps × 6 channels
(`Accel_X/Y/Z`, `Gyro_X/Y/Z`) → 125 recordings. Sliding windows (length 100,
stride 50) yield **1,125 windows** (225 per class).

## Repository layout

```
.
├── run_all.sh              # One-command reproduction of all results + figures
├── requirements.txt        # Pinned Python dependencies
├── sensor_data/            # 125 raw sensor CSVs (the dataset)
├── scripts/
│   └── generate_fft_psd.py # PSD figure
└── paper/
    ├── main_revised.tex    # Revised manuscript (set as main doc on Overleaf)
    ├── references.bib
    ├── code/               # Experiment + model + figure scripts
    │   ├── data_loader.py          # CSV -> sliding windows / features
    │   ├── models.py               # RF, SVM, CNN, BiLSTM, BiLSTM-Attn
    │   ├── run_fullcapacity_cv.py  # 5-fold CV, ablation, multi-seed
    │   ├── run_groupkfold_cv.py    # recording-level (leave-recording-out) CV
    │   ├── run_stress_tests.py     # low-data + low-SNR stress study
    │   ├── run_transformer_baseline.py
    │   ├── run_tier2_experiments.py # learning curve + INT8 ONNX
    │   └── gen_*.py                 # figure generators
    ├── results/            # Precomputed result JSON/CSV + trained model
    └── figures/            # Publication figures (PDF/PNG)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```
Python 3.10+. A CUDA GPU is recommended (the reported runs used an RTX A6000,
PyTorch 2.5.1 + CUDA 12.1); set `CUDA_VISIBLE_DEVICES=""` to force CPU.

## Reproduce everything

```bash
chmod +x run_all.sh
./run_all.sh
```
This regenerates every result file in `paper/results/` and every figure in
`paper/figures/` from the raw data. To run a single experiment instead:

```bash
cd paper/code
SENSOR_DATA_DIR=../../sensor_data python3 run_groupkfold_cv.py
python3 run_stress_tests.py --data_dir ../../sensor_data --output_dir ../results
python3 run_stress_tests.py --data_dir ../../sensor_data --quick   # fast smoke test
```

## Key results (deterministic; seeds fixed)

| Evaluation                      | BiLSTM-Attn (H=128) |
|---------------------------------|---------------------|
| 5-fold stratified CV            | 99.11% ± 0.80%      |
| GroupKFold (recording-level)    | 98.40% ± 1.79%      |
| INT8 ONNX (latency / size)      | 2.58 ms / 545 KB    |

Under GroupKFold the best baselines are the 1D CNN (99.47%) and Transformer
(99.29%); the deep model's distinct advantage is **robustness under noise**
(see the stress-test study, `run_stress_tests.py`).

## Citation

If you use this code or data, please cite the IMECE 2026 paper above. See also
the related multimodal study (independent dataset):

> Eacuello, Prasad, Sodhi, "Multimodal Sensor Fusion and Temporal Deep Learning
> for CNC Toolpath and Condition Classification: A Cross-Validated Ablation
> Study," *Sensors* 26(8):2405, 2026. doi:10.3390/s26082405

## License

Released under the MIT License (see `LICENSE`).
