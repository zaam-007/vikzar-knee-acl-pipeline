# Gate 4 Deliverable #2: Held-Out Error Analysis

## 1. Named Reference & Evaluation Protocol
- **Reference Ground Truth:** `Knee_Model_V2` (validated 6-DOF OpenSim knee-ligament model, `runner18_scaled_fixed{15,30,45,60}.osim`, ForwardTool) total peak ACL force (`aACL + pACL`, in Newtons).
- **Dataset:** 310 converged OpenSim simulations (100% convergence; median runtime 29.7 s/case, mean 69.6 s/case) spanning body mass, running (`0°`), side-step cutting (`15°–60°`), approach speed (`2.5–6.2 m/s`), stance knee flexion (`15°–60°`), and fatigue (`0–1`).
- **Subject-Level Holdout:** 230 training cases across **23 OpenCap subjects**; **80 held-out test cases across 8 completely unseen subjects** (`subject19, 38, 53, 67, 68, 70, 72, 89`, 10 cases each — 56 cuts, 24 straight runs). Verified zero subject overlap.

---

## 2. Surrogate Model Benchmark (Held-Out Subjects, Full Physics Inputs, $n = 80$)
| Model | 5-Fold GroupCV RMSE (N) | Held-Out MAE (N) | Held-Out RMSE (N) | MAPE (%) | $R^2$ | ±95% Error Band (N) | Risk-Tier Acc (%) | Latency (ms/case) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGBR (Selected)** | 113.2 | **65.5** | **106.7** | **7.7%** | **0.899** | **±209.2** | **97.5%** | 0.044 |
| RandomForest | 109.2 | 75.2 | 123.0 | 8.3% | 0.865 | ±240.8 | 96.3% | 0.594 |
| Ridge | 141.6 | 123.0 | 167.5 | 14.8% | 0.750 | ±328.2 | 88.8% | 0.011 |
| MLP | 160.4 | 147.0 | 203.0 | 19.2% | 0.634 | ±397.6 | 80.0% | 0.011 |

- **Speedup vs. OpenSim:** `0.044 ms` vs. `29,660 ms` median (>600,000× faster).
- **Sprint vs. Side-Step Cut Gut Check (Held-Out):**
  - Straight running mean: **577.1 N** (OpenSim) vs. **614.1 N** (Surrogate).
  - Side-step cutting mean: **886.0 N** (OpenSim) vs. **871.0 N** (Surrogate).
  - Separation (`Cut − Run`): **+308.9 N** (OpenSim) vs. **+256.9 N** (Surrogate).

---

## 3. Leakage-Free Wearable Sensor Ablation (Held-Out Subjects, $n = 80$)
*All tiers strictly exclude post-simulation OpenSim outputs (`peak_valgus_deg`, `peak_rot_deg`, `peak_ant_tx_mm`).*

| Sensor Tier | Features | MAE (N) | RMSE (N) | MAPE (%) | $R^2$ | ±95% Band (N) | Tier Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Shin_Only_Proxy` | 4 | 173.8 | 229.3 | 24.2% | 0.532 | ±449.5 | 76.3% |
| `2_Shin_Plus_EMG` *(Current Vikzar)* | 6 | 188.7 | 253.6 | 25.5% | 0.428 | ±497.0 | 75.0% |
| **`3_Shin_Thigh_EMG`** *(+ Thigh IMU)* | **8** | **94.7** | **165.7** | **10.7%** | **0.756** | **±324.6** | **90.0%** |
| `4_Full_Physics_Inputs` *(Lab Upper Bound)* | 11 | 65.5 | 106.7 | 7.7% | 0.899 | ±209.2 | 97.5% |

*Honest note on Tier 2:* Adding `quad_act` and `fatigue` to shin-only proxies slightly degraded held-out RMSE (`229.3 → 253.6 N`) because without knee flexion and cut angle, EMG/fatigue adds variance without resolving joint geometry.

---

## 4. Worst-Case Held-Out Failures (Listed by Name)
| Case ID | Subject | Maneuver | Speed (m/s) | Cut (°) | Flex (°) | Fatigue | OpenSim ACL (N) | Pred ACL (N) | Error (N) | Likely Cause |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `G3_238_subject67_cut` | subject67 | cutting | 4.16 | 53.7 | 45 | 0.28 | 1252.1 | 921.5 | **-330.6** | Sharp cut at 45° flexion with high valgus/shear interaction under-predicted |
| `G3_301_subject70_run` | subject70 | running | 5.55 | 0.0 | 60 | 0.90 | 461.2 | 783.4 | **+322.2** | High-speed fatigued straight run at 60° flexion; surrogate over-weighted speed/fatigue |
| `G3_306_subject70_cut` | subject70 | cutting | 3.96 | 32.8 | 30 | 0.25 | 1466.3 | 1150.0 | **-316.3** | Heavy-subject extreme ACL peak (>1450 N) near upper tail of training data |
| `G3_307_subject70_cut` | subject70 | cutting | 4.16 | 42.6 | 30 | 0.40 | 1648.3 | 1368.6 | **-279.7** | Extreme peak (>1600 N) at shallow 30° flexion; tree regression compresses tail peaks |
| `G3_268_subject53_cut` | subject53 | cutting | 5.56 | 32.0 | 30 | 0.14 | 1445.2 | 1199.4 | **-245.8** | High-speed 30° cut; peak compression in upper tail |
| `G3_305_subject70_cut` | subject70 | cutting | 5.26 | 51.6 | 60 | 0.45 | 1105.3 | 1338.5 | **+233.1** | Deep 60° flexion protects ACL more than surrogate estimated for heavy subject |
| `G3_075_subject89_cut` | subject89 | cutting | 4.99 | 55.3 | 45 | 0.24 | 606.2 | 797.7 | **+191.5** | Sharp cut with unusually low true ACL load; over-predicted |
| `G3_235_subject67_cut` | subject67 | cutting | 6.13 | 56.8 | 30 | 0.04 | 1636.5 | 1449.1 | **-187.4** | Upper-tail peak (>1600 N) slightly compressed |
| `G3_255_subject68_cut` | subject68 | cutting | 6.01 | 56.8 | 30 | 0.32 | 1647.2 | 1460.2 | **-187.0** | Upper-tail peak (>1600 N) slightly compressed |
| `G3_167_subject38_cut` | subject38 | cutting | 6.01 | 53.9 | 15 | 0.35 | 885.8 | 1070.5 | **+184.8** | Shallow 15° high-speed cut; surrogate over-predicted |

### Key Takeaway on Failure Modes
1. **Tail Compression (>1,400 N):** `HistGBR` systematically under-predicts the highest ACL peaks (`subject70`, `subject67`, `subject68`) by `185–330 N`. Even so, every single >1,250 N case was still correctly flagged as **High (>=800 N)**.
2. **Real-World IMU Gap:** These numbers are measured against `Knee_Model_V2` using OpenCap kinematics/synthetic IMU proxies. Real shin/thigh IMUs add soft-tissue artifact, placement offset, and drift—real-world error bands will be wider until validated on a public *real* IMU + optical mocap dataset.
