# Gate 4 Deliverable #3: Hardware Recommendation — Adding a Thigh IMU

## Recommendation: **YES — Add a 6-axis IMU chip onto the existing thigh EMG strap PCB**
Do **not** build a separate standalone thigh pod. Integrating a low-power MEMS IMU (e.g., Bosch BMI270 or TDK ICM-42688-P) onto the **existing thigh EMG strap PCB** captures the entire accuracy jump for **~1–2 g** and **~1–3% battery cost**, with zero extra straps or charging steps for the athlete.

---

## 1. Quantitative Sensitivity Evidence (Held-Out Subjects, $n = 80$)

### A. Leakage-Free Wearable Ablation (Pre-Simulation Observables Only)
| Hardware Configuration | MAE (N) | RMSE (N) | $R^2$ | ±95% Band (N) | Risk-Tier Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Current Vikzar** (`2_Shin_Plus_EMG`: shin IMU + thigh EMG) | 188.7 | 253.6 | 0.428 | ±497.0 | 75.0% |
| **Recommended** (`3_Shin_Thigh_EMG`: + thigh IMU) | **94.7** | **165.7** | **0.756** | **±324.6** | **90.0%** |
| **Improvement from adding Thigh IMU** | **-94.0 N (-49.8%)** | **-87.9 N (-34.7%)** | **+0.328** | **-172.4 N** | **+15.0 pp** |
| *Lab Upper Bound* (`4_Full_Physics_Inputs`) | 65.5 | 106.7 | 0.899 | ±209.2 | 97.5% |

**Why the jump is so large:** A single shin pod cannot observe knee flexion angle or isolate thigh-vs-shin rotation during a cut (`R² = 0.43–0.53`, ±450–497 N band—too wide to separate moderate from high ACL loads reliably). Adding a thigh IMU resolves sagittal knee flexion and cut mechanics, **cutting MAE in half** and lifting risk-tier accuracy from **75% → 90%**.

### B. 3D Knee Angle Noise Sensitivity (If 2-IMU IK Also Estimates Valgus & Rotation)
If the shin + thigh IMU pair also feeds real-time 3D valgus and internal rotation into the model, realistic sensor noise still preserves strong gains over current hardware:

| 2-IMU 3D Valgus/Rotation Noise ($\sigma$) | MAE (N) | RMSE (N) | $R^2$ | ±95% Band (N) | Tier Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `±5°` (conservative real-world 2-IMU) | 86.0 | 146.3 | 0.809 | ±286.3 | 90.3% |
| `±3°` (well-calibrated 2-IMU / OpenSimLive) | 78.0 | 130.3 | 0.847 | ±254.5 | 92.4% |
| `±2°` (tight calibration / low artifact) | 60.2 | 93.9 | 0.919 | ±183.5 | 93.4% |
| *`±0°` (noiseless OpenSim oracle — NOT realizable)* | *34.5* | *50.8* | *0.977* | *±99.6* | *96.3%* |

---

## 2. Engineering Trade-Off: Grams, Battery & UX

| Integration Path | Added Mass | Added Power / Battery Impact | BLE / Sync Complexity | Recommendation |
| :--- | :---: | :---: | :---: | :---: |
| **Option A: IMU chip on existing thigh EMG strap PCB** (e.g., BMI270 / ICM-42688-P) | **~1–2 g** (chip + passives; reuses housing, strap, battery) | **~0.5–1.5 mA** at 100–500 Hz (**~1–3%** battery life reduction on a 150–300 mAh LiPo) | Shares existing strap MCU/BLE link; requires timestamp sync with shin pod (<5 ms) | **YES — Build this** |
| **Option B: Separate standalone thigh IMU pod** | **~10–15 g** (enclosure + LiPo + strap) | Dedicated battery & charger | 3rd BLE peripheral + extra athlete donning step | **NO** |

### Practical Hardware Notes for Next Revision
1. **Sampling rate:** 100–200 Hz on the thigh IMU is sufficient for knee kinematics (even if the shin pod runs at 1,000 Hz for impact detection), keeping BLE bandwidth and power minimal.
2. **Time synchronization:** Shin pod and thigh strap timestamps must be synchronized within **<5 ms** so relative knee flexion/valgus angles are not distorted during rapid 150–250 ms cutting stance phases.
3. **Placement repeatability:** A 1-second standing calibration pose (neutral stance) at session start is strongly recommended to zero out strap placement offset.
