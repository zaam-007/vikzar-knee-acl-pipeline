# Estimating Knee Ligament Load from Wearable Sensors: 30-Day Feasibility Memo

**To:** Vikzar Leadership & Hardware/Product Team  
**From:** Knee Simulation Sprint  
**Date:** Day 30 (Gate 4)  
**Subject:** Can we estimate ACL load from public sensor data, how honest is the error, and should we add a thigh motion sensor?

---

## 1. Bottom Line Up Front
**Yes — the simulation pipeline is viable to build on, *provided* we add a motion sensor (IMU) to the existing thigh EMG strap.**

Using open-source musculoskeletal physics (`OpenSim` + `Knee_Model_V2`) and public athlete recordings (`OpenCap`), we built a zero-touch pipeline that turns an unseen movement recording into a peak ACL load estimate and uncertainty band in under 1 second. On 8 unseen test athletes (80 trials):
- **With current hardware (shin pod + thigh EMG):** Error is **±497 N** (`MAE = 189 N`, `R² = 0.43`, 75% load-tier accuracy). That is too noisy to reliably separate moderate from high ligament loads.
- **Adding a motion chip to the existing thigh strap:** Error drops sharply to **±325 N** (`MAE = 95 N` — **cut in half**; `R² = 0.76`, **90% load-tier accuracy**). Because Vikzar already puts an EMG strap on the thigh, adding a tiny IMU chip to that PCB costs only **~1–2 grams** and **~1–3% battery life**.
- **Lab upper bound (full 3D knee forces):** Error reaches **±209 N** (`MAE = 65 N`, `R² = 0.90`, 97.5% tier accuracy).

---

## 2. What This Model Can Be Trusted For
1. **Separating high-risk cutting from straight-line running:** On unseen athletes, the pipeline cleanly separates straight running (mean ~614 N) from side-step cutting (mean ~871 N), matching the physics model's ~309 N gap.
2. **Coarse mechanical load tiering (Low / Moderate / High):** With a thigh IMU, the pipeline correctly classifies 9 out of 10 trials into Low (`<400 N`), Moderate (`400–800 N`), or High (`≥800 N`) mechanical load bands. Every extreme cut (`>1,250 N`) in our test set was correctly flagged as High.
3. **Relative trend tracking over time:** Comparing an athlete's cutting load distribution against their own baseline across sessions—exactly the "is the trend getting worse?" question physios care about.
4. **Hardware sensitivity decisions:** Quantifying how much accuracy each sensor adds before committing PCB and firmware engineering.

---

## 3. What This Model Cannot Be Trusted For
1. **Predicting or diagnosing ACL injuries:** Mechanical load is a risk factor, not an injury prediction. We have no longitudinal injury outcome data, and this model must never be presented to clubs as an injury predictor or clinical diagnostic.
2. **Exact Newton-level accuracy on extreme cuts:** Even our best lab-input surrogate has a ±209 N band and under-predicts the highest peaks (`1,450–1,650 N`, e.g., `subject67` and `subject70`) by `185–330 N`. With wearable-only inputs, the band is ±325 N.
3. **Shin-only sideways collapse (valgus) & twist:** A shin pod alone measures only one segment below the knee. It cannot reliably see inward knee collapse or thigh-shin twist—the exact motions that overload the ACL.
4. **Immediate deployment to real players without real-IMU validation:** This month used public `OpenCap` recordings and physics-derived wearable proxies. Real on-body IMUs introduce skin/soft-tissue wobble, strap slippage, and magnetic drift. Real-world error will be wider than ±325 N until calibrated on real IMU hardware.

---

## 4. Hardware Recommendation & What to Build Next

### Hardware Decision: **YES — Integrate a 6-axis IMU on the Thigh EMG Strap**
| Configuration | Avg Error (MAE) | 95% Error Band | Tier Accuracy | Added Weight / Battery |
| :--- | :---: | :---: | :---: | :---: |
| Current (Shin Pod + Thigh EMG) | 189 N | ±497 N | 75% | Baseline |
| **Add IMU chip to Thigh EMG PCB** | **95 N (-50%)** | **±325 N** | **90%** | **+1–2 g, ~1–3% battery** |
| If 2-IMU also resolves 3D valgus (±3–5°) | 78–86 N | ±254–286 N | 90–92% | Same hardware + IK calibration |

*Engineering requirement:* Keep thigh IMU sampling modest (100–200 Hz), synchronize shin and thigh timestamps within **<5 ms**, and include a 1-second neutral standing pose at session start to zero strap placement angle.

### Next 3 Milestones (Months 2–4)
1. **Validate on public *real* IMU + optical mocap data (Weeks 5–6):** Run this exact pipeline on a public dataset with real shin/thigh IMUs (e.g., Camargo or OpenSimLive) to measure true on-body sensor error before touching internal athlete data.
2. **Prototype thigh-IMU strap revision (Weeks 6–10):** Add a 6-axis MEMS IMU (e.g., BMI270 / ICM-42688-P) to the thigh EMG PCB with `<5 ms` BLE timestamp sync to the shin pod.
3. **Shadow-test on internal Vikzar recordings (Months 3–4):** Point the validated pipeline at internal club drills to build athlete-specific load baselines alongside Raz's existing proxy metrics—always displaying the stated error band alongside the number.
