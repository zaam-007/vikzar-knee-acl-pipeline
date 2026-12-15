# Vikzar Knee Simulation Pipeline (ACL Load Estimation)

End-to-end musculoskeletal simulation and fast surrogate pipeline estimating peak anterior cruciate ligament (ACL) load with a calibrated ±95% error band from public `OpenCap` recordings, validated against `OpenSim` (`Knee_Model_V2`).

---

## Quick Start (<15 Minutes on a Fresh Machine)

### 1. Prerequisites
- **Miniconda / Anaconda** (Python 3.10+)
- *(Optional, only if re-running the 310 OpenSim physics simulations)*: OpenSim 4.6 (`opensim-cmd.exe`) and `Knee_Model_V2`

### 2. Create Environment & Install Dependencies
```bash
conda create -n vikzar_acl python=3.10 -y
conda activate vikzar_acl
pip install numpy pandas scikit-learn matplotlib pyyaml
```

### 3. Train / Verify Surrogate & Ablation Tables (~10 seconds)
```bash
python step2_train_surrogate.py --data gate3_physics_dataset.csv --out gate3_results
```
This regenerates:
- `gate3_results/wearable_acl_surrogates.pkl` (all wearable tiers + calibrated ±95% bands)
- `gate3_results/best_acl_surrogate.pkl` (full-physics upper bound)
- `gate3_results/surrogate_model_comparison.csv`
- `gate3_results/wearable_sensor_ablation.csv` (strictly leakage-free)
- `gate3_results/imu_noise_sensitivity.csv` (3D 2-IMU angle noise sweep)
- `gate3_results/worst_cases_heldout.csv` (top 10 held-out failures by name)
- `gate3_results/gate3_*.png` (overview, parity/residuals, ablation/importance plots)

### 4. Run Zero-Touch Inference on Any Unseen Public OpenCap File (<2 seconds)
Point `run_pipeline.py` at any unseen OpenCap `.mot` kinematics file or trial/subject folder:
```bash
python run_pipeline.py --input path/to/unseen_opencap_trial.mot --out gate4_output --compare-tiers
```
**Outputs:**
- Console readout: estimated peak ACL load (N and ×BW), ±95% error band, risk tier (`Low` / `Moderate` / `High`), maneuver detection (`Straight-line running` vs `Side-step cut`), and any out-of-distribution warnings.
- `gate4_output/acl_estimate.json` — full structured output.
- `gate4_output/acl_estimate_summary.png` — visual load band plot.

---

## Repository Structure
```text
├── README.md                              # This file
├── environment.yml                        # Reproducible Conda environment spec
├── step1_run_physics_sweep.py             # Generates 310 OpenSim 6-DOF Knee_Model_V2 cases
├── step2_train_surrogate.py               # Trains surrogates, leakage-free ablation & noise sweep
├── run_pipeline.py                        # Zero-touch Gate 4 CLI for unseen OpenCap recordings
├── gate3_physics_dataset.csv              # 310 converged OpenSim simulations (23 train / 8 test subj)
├── gate3_results/                         # Saved models (.pkl), CSV tables, and figures
└── reports/
    ├── error_analysis.md                  # Deliverable #2: Held-out error + named worst cases
    ├── hardware_recommendation.md         # Deliverable #3: Thigh IMU Yes/No + grams/battery
    └── executive_memo.md                  # Deliverable #5: 2-page non-engineer memo
```

## Key Results Summary (8 Unseen Test Subjects, $n = 80$)
- **Current hardware (`2_Shin_Plus_EMG`):** MAE `188.7 N`, RMSE `253.6 N`, ±95% band `±497.0 N`, Tier Acc `75.0%`
- **+ Thigh IMU (`3_Shin_Thigh_EMG`):** MAE `94.7 N` (**-50%**), RMSE `165.7 N`, ±95% band `±324.6 N`, Tier Acc `90.0%`
- **Lab upper bound (`4_Full_Physics_Inputs`):** MAE `65.5 N`, RMSE `106.7 N`, ±95% band `±209.2 N`, Tier Acc `97.5%`
- **Hardware verdict:** **YES** — integrate a 6-axis IMU chip onto the existing thigh EMG strap PCB (~1–2 g, ~1–3% battery).
