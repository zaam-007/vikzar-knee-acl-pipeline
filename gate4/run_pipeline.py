"""Gate 4 Deliverable #1: Zero-touch end-to-end ACL load estimation pipeline.

Accepts an unseen public OpenCap recording (.mot kinematics file or OpenCap trial/subject
directory), extracts kinematics & wearable proxy features automatically with zero manual
steps, runs the calibrated Level-3 ACL load surrogate (trained on Knee_Model_V2 OpenSim
simulations), checks out-of-distribution bounds, and outputs:
  - Peak ACL Load estimate (N and xBW) with +/-95% held-out error band
  - Risk tier (Low / Moderate / High) & maneuver gut-check (Running vs. Side-step Cut)
  - Plain-language interpretation + JSON report + summary plot

Usage:
  python run_pipeline.py --input path/to/opencap_trial.mot
  python run_pipeline.py --input path/to/opencap_subject_or_trial_dir --tier 3_Shin_Thigh_EMG
"""

import argparse
import glob
import json
import math
import os
import pickle
import sys
import time
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False


DEFAULT_MODEL_BUNDLE = os.path.join("gate3_results", "wearable_acl_surrogates.pkl")


def find_mot_file(input_path):
    """Locate an OpenCap .mot kinematics file from a file path or directory."""
    if os.path.isfile(input_path):
        if input_path.lower().endswith(".mot"):
            return input_path
        raise ValueError(f"Expected an OpenCap .mot kinematics file or directory, got: {input_path}")

    if not os.path.isdir(input_path):
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    # Prefer OpenCap Kinematics .mot files (exclude ForceReporter / ground-reaction / load files)
    candidates = glob.glob(os.path.join(input_path, "**", "*.mot"), recursive=True)
    kin_candidates = [
        p for p in sorted(candidates)
        if not any(bad in os.path.basename(p).lower() for bad in ("load", "grf", "force", "states"))
    ]
    if not kin_candidates:
        kin_candidates = sorted(candidates)
    if not kin_candidates:
        raise FileNotFoundError(f"No .mot kinematics file found inside: {input_path}")
    return kin_candidates[0]


def load_metadata(input_path, mot_path):
    """Search trial and parent directories for OpenCap metadata.yaml (mass_kg, height_m)."""
    search_dirs = [
        os.path.dirname(os.path.abspath(mot_path)),
        os.path.dirname(os.path.dirname(os.path.abspath(mot_path))),
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(mot_path)))),
        os.path.abspath(input_path) if os.path.isdir(input_path) else os.path.dirname(os.path.abspath(input_path)),
    ]
    for d in search_dirs:
        mpath = os.path.join(d, "metadata.yaml")
        if os.path.isfile(mpath):
            if yaml is not None:
                with open(mpath, "r", encoding="utf-8") as f:
                    meta = yaml.safe_load(f) or {}
            else:
                meta = {}
                with open(mpath, "r", encoding="utf-8") as f:
                    for line in f:
                        if ":" in line:
                            k, v = line.split(":", 1)
                            meta[k.strip()] = v.strip()
            if "mass_kg" in meta and "height_m" in meta:
                return float(meta["mass_kg"]), float(meta["height_m"]), mpath
    return None, None, None


def parse_mot(mot_path):
    """Parse an OpenSim/OpenCap .mot file into (header_info, col_names, numpy_array)."""
    with open(mot_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    in_degrees = True
    end_idx = None
    for i, line in enumerate(lines):
        low = line.strip().lower()
        if low.startswith("indegrees"):
            in_degrees = "yes" in low or "true" in low
        if low == "endheader":
            end_idx = i
            break
    if end_idx is None:
        raise ValueError(f"Invalid .mot file (missing endheader): {mot_path}")

    cols = lines[end_idx + 1].strip().split()
    data_rows = []
    for line in lines[end_idx + 2 :]:
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) == len(cols):
            data_rows.append([float(x) for x in parts])

    if len(data_rows) < 5:
        raise ValueError(f"Too few frames ({len(data_rows)}) in .mot file: {mot_path}")
    return {"in_degrees": in_degrees}, cols, np.array(data_rows, dtype=float)


def extract_trial_features(mot_path, mass_kg, height_m, fatigue=0.30, leg="r"):
    """Extract wearable-observable kinematics & proxy features from an OpenCap .mot recording."""
    hdr, cols, arr = parse_mot(mot_path)
    col_map = {c.lower(): i for i, c in enumerate(cols)}

    t = arr[:, col_map.get("time", 0)]
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        dt = 0.01

    # 1. Pelvis horizontal velocity -> approach speed & cut angle (heading change)
    tx_idx = col_map.get("pelvis_tx")
    tz_idx = col_map.get("pelvis_tz")
    if tx_idx is not None and tz_idx is not None:
        vx = np.gradient(arr[:, tx_idx], t)
        vz = np.gradient(arr[:, tz_idx], t)
        speed_ts = np.sqrt(vx**2 + vz**2)
        speed_mps = float(np.percentile(speed_ts, 90))

        # Heading change between first 25% and last 25% of active motion frames
        active = speed_ts > max(0.5, 0.35 * speed_mps)
        if np.sum(active) >= 6:
            idx_act = np.where(active)[0]
            q = max(2, len(idx_act) // 4)
            v_start = np.array([np.mean(vx[idx_act[:q]]), np.mean(vz[idx_act[:q]])])
            v_end = np.array([np.mean(vx[idx_act[-q:]]), np.mean(vz[idx_act[-q:]])])
            n1, n2 = np.linalg.norm(v_start), np.linalg.norm(v_end)
            if n1 > 0.2 and n2 > 0.2:
                cos_a = float(np.clip(np.dot(v_start, v_end) / (n1 * n2), -1.0, 1.0))
                cut_angle_deg = float(np.degrees(np.arccos(cos_a)))
            else:
                cut_angle_deg = 0.0
        else:
            cut_angle_deg = 0.0
    else:
        speed_mps = 3.5
        cut_angle_deg = 0.0

    # 2. Knee flexion angle during active stance (in degrees)
    knee_key = f"knee_angle_{leg}"
    if knee_key not in col_map:
        knee_key = "knee_angle_r" if "knee_angle_r" in col_map else ("knee_angle_l" if "knee_angle_l" in col_map else None)
    if knee_key is not None:
        k_flex = np.abs(arr[:, col_map[knee_key]])
        if not hdr["in_degrees"]:
            k_flex = np.degrees(k_flex)
        # Representative loaded stance flexion (median of mid-range flexion, clipped to physiological stance)
        stance_vals = k_flex[(k_flex >= 5.0) & (k_flex <= 90.0)]
        knee_flex_deg = float(np.median(stance_vals)) if len(stance_vals) > 0 else float(np.median(k_flex))
    else:
        knee_flex_deg = 30.0

    # 3. Biomechanical wearable proxies consistent with Gate 3 physics scaling
    bw = mass_kg * 9.81
    speed_norm = max(speed_mps, 0.5) / 4.5
    cut_sin = math.sin(math.radians(min(cut_angle_deg, 90.0)))
    f_comp_N = float(np.clip((1.5 + 1.05 * speed_norm + 0.35 * cut_sin) * bw, 900.0, 2600.0))
    quad_act = float(np.clip(0.30 + 0.28 * speed_norm + 0.24 * fatigue, 0.20, 0.95))

    maneuver = "Side-step cut" if cut_angle_deg >= 12.0 else "Straight-line running / sprint"

    return {
        "mass_kg": round(mass_kg, 2),
        "height_m": round(height_m, 3),
        "speed_mps": round(speed_mps, 3),
        "cut_angle_deg": round(cut_angle_deg, 2),
        "knee_flex_deg": round(knee_flex_deg, 2),
        "f_comp_N": round(f_comp_N, 2),
        "quad_act": round(quad_act, 3),
        "fatigue": round(fatigue, 3),
        "detected_maneuver": maneuver,
        "duration_s": round(float(t[-1] - t[0]), 3),
        "n_frames": int(len(t)),
    }


def check_ood(features, feature_ranges):
    """Return list of out-of-distribution warnings when trial inputs exceed training bounds."""
    warnings = []
    for k, bounds in feature_ranges.items():
        if k not in features:
            continue
        val = float(features[k])
        lo, hi = float(bounds["min"]), float(bounds["max"])
        if val < lo or val > hi:
            warnings.append(f"{k}={val:.2f} outside training range [{lo:.2f}, {hi:.2f}]")
    return warnings


def risk_tier_label(acl_n):
    if acl_n < 400.0:
        return "Low (<400 N)"
    if acl_n < 800.0:
        return "Moderate (400-800 N)"
    return "High (>=800 N)"


def save_summary_plot(result, out_png):
    """Save a clear visual summary of the estimated ACL load and +/-95% error band."""
    if not HAS_PLT:
        return
    pred = result["peak_acl_N"]
    band = result["band95_N"]
    lo = max(0.0, pred - band)
    hi = pred + band

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.axvspan(0, 400, color="#2ca02c", alpha=0.14, label="Low (<400 N)")
    ax.axvspan(400, 800, color="#ff7f0e", alpha=0.14, label="Moderate (400–800 N)")
    ax.axvspan(800, max(1800, hi + 150), color="#d62728", alpha=0.12, label="High (>=800 N)")

    ax.errorbar(
        [pred],
        [0],
        xerr=[[pred - lo], [hi - pred]],
        fmt="o",
        color="#1f3b73",
        ecolor="#1f3b73",
        elinewidth=3.0,
        capsize=8,
        markersize=10,
        label=f"Estimate: {pred:.0f} N (±{band:.0f} N, 95% band)",
    )
    ax.axvline(577.1, color="#2ca02c", linestyle="--", lw=1.1, label="Held-out Running Mean (577 N)")
    ax.axvline(886.0, color="#d62728", linestyle="--", lw=1.1, label="Held-out Cutting Mean (886 N)")

    ax.set_yticks([])
    ax.set_xlim(0, max(1800, hi + 150))
    ax.set_xlabel("Estimated Peak ACL Load (N)")
    ax.set_title(
        f"ACL Load Estimate ({result['tier']}) — {result['detected_maneuver']}\n"
        f"{pred:.0f} N  [95% band: {lo:.0f}–{hi:.0f} N]  |  Tier: {result['risk_tier']}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gate 4 Zero-Touch Pipeline: Unseen OpenCap recording -> ACL load estimate + error band."
    )
    parser.add_argument("--input", required=True, help="Path to unseen OpenCap .mot file or trial/subject folder")
    parser.add_argument("--model-bundle", default=DEFAULT_MODEL_BUNDLE, help="Path to wearable_acl_surrogates.pkl")
    parser.add_argument(
        "--tier",
        default="3_Shin_Thigh_EMG",
        choices=["1_Shin_Only_Proxy", "2_Shin_Plus_EMG", "3_Shin_Thigh_EMG"],
        help="Wearable sensor tier to evaluate (default: 3_Shin_Thigh_EMG)",
    )
    parser.add_argument("--mass", type=float, default=None, help="Override subject mass (kg) if metadata.yaml absent")
    parser.add_argument("--height", type=float, default=None, help="Override subject height (m) if metadata.yaml absent")
    parser.add_argument("--fatigue", type=float, default=0.30, help="Estimated fatigue index [0..1] (default: 0.30)")
    parser.add_argument("--leg", default="r", choices=["r", "l"], help="Target stance leg (default: r)")
    parser.add_argument("--out", default="gate4_output", help="Output directory for JSON report and summary plot")
    parser.add_argument("--compare-tiers", action="store_true", help="Also print 1-IMU and 2-IMU+EMG estimates")
    return parser.parse_args()


def main():
    t0 = time.perf_counter()
    args = parse_args()

    if not os.path.isfile(args.model_bundle):
        print(f"ERROR: Model bundle not found: {args.model_bundle}", file=sys.stderr)
        print("Run step2_train_surrogate.py first to generate wearable_acl_surrogates.pkl.", file=sys.stderr)
        sys.exit(1)

    mot_path = find_mot_file(args.input)
    meta_mass, meta_height, meta_path = load_metadata(args.input, mot_path)

    mass_kg = args.mass if args.mass is not None else (meta_mass if meta_mass is not None else 70.0)
    height_m = args.height if args.height is not None else (meta_height if meta_height is not None else 1.75)
    used_default_anthro = (args.mass is None and meta_mass is None)

    feats = extract_trial_features(mot_path, mass_kg, height_m, fatigue=args.fatigue, leg=args.leg)

    with open(args.model_bundle, "rb") as f:
        bundle = pickle.load(f)

    art = bundle[args.tier]
    model = art["model"]
    req_cols = art["features"]
    mets = art["metrics_heldout"]

    import pandas as pd
    X_row = pd.DataFrame([{c: feats[c] for c in req_cols}])
    pred_acl = float(model.predict(X_row)[0])
    band95 = float(mets["band95_N"])
    lo_acl = max(0.0, pred_acl - band95)
    hi_acl = pred_acl + band95
    bw_ratio = pred_acl / (mass_kg * 9.81)
    ood_warnings = check_ood(feats, art["feature_ranges"])
    if used_default_anthro:
        ood_warnings.append("metadata.yaml not found; defaulted to mass=70.0 kg, height=1.75 m (pass --mass/--height to override)")

    tier_lbl = risk_tier_label(pred_acl)
    runtime_s = time.perf_counter() - t0

    result = {
        "input_mot": os.path.abspath(mot_path),
        "metadata_source": meta_path or "CLI/default",
        "tier": args.tier,
        "model_name": art["model_name"],
        "reference": art["reference"],
        "detected_maneuver": feats["detected_maneuver"],
        "peak_acl_N": round(pred_acl, 1),
        "peak_acl_BW": round(bw_ratio, 2),
        "band95_N": round(band95, 1),
        "interval_95_N": [round(lo_acl, 1), round(hi_acl, 1)],
        "heldout_mae_N": mets["mae_N"],
        "heldout_rmse_N": mets["rmse_N"],
        "risk_tier": tier_lbl,
        "extracted_features": feats,
        "ood_warnings": ood_warnings,
        "runtime_s": round(runtime_s, 3),
    }

    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "acl_estimate.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    png_path = os.path.join(args.out, "acl_estimate_summary.png")
    save_summary_plot(result, png_path)

    print("=" * 68)
    print("VIKZAR KNEE SIMULATION PIPELINE — PEAK ACL LOAD ESTIMATE")
    print("=" * 68)
    print(f"Input file       : {mot_path}")
    print(f"Subject anthro   : mass={mass_kg:.1f} kg, height={height_m:.2f} m ({'metadata.yaml' if meta_path else 'default/CLI'})")
    print(f"Detected motion  : {feats['detected_maneuver']}  (speed={feats['speed_mps']:.2f} m/s, cut={feats['cut_angle_deg']:.1f} deg, knee_flex={feats['knee_flex_deg']:.1f} deg)")
    print(f"Sensor tier      : {args.tier} ({art['model_name']})")
    print(f"Reference model  : {art['reference']}")
    print("-" * 68)
    print(f"ESTIMATED PEAK ACL LOAD : {pred_acl:.0f} N  ({bw_ratio:.2f} x BW)")
    print(f"95% ERROR BAND          : +/- {band95:.0f} N   [{lo_acl:.0f} N to {hi_acl:.0f} N]")
    print(f"MECHANICAL LOAD TIER    : {tier_lbl}")
    print(f"RUNTIME                 : {runtime_s:.2f} s")
    print("-" * 68)
    if ood_warnings:
        print("WARNINGS / CAVEATS:")
        for w in ood_warnings:
            print(f"  [!] {w}")
    else:
        print("Domain check     : All inputs within Gate 3 training distribution.")

    if args.compare_tiers:
        print("\n--- Sensor Tier Comparison on This Trial ---")
        for tname in ["1_Shin_Only_Proxy", "2_Shin_Plus_EMG", "3_Shin_Thigh_EMG"]:
            ta = bundle[tname]
            Xt = pd.DataFrame([{c: feats[c] for c in ta["features"]}])
            pt = float(ta["model"].predict(Xt)[0])
            bt = float(ta["metrics_heldout"]["band95_N"])
            print(f"  {tname:20s}: {pt:6.0f} N  +/- {bt:4.0f} N  ({risk_tier_label(pt)})")

    print("\nPlain-language meaning:")
    print(
        f"  This trial falls in the {tier_lbl} mechanical ACL load band relative to held-out "
        f"OpenCap running (mean 577 N) and side-step cutting (mean 886 N) simulations. "
        f"It is a biomechanical load estimate with +/-{band95:.0f} N uncertainty—NOT an injury prediction."
    )
    print(f"\nSaved JSON report : {json_path}")
    if HAS_PLT:
        print(f"Saved summary plot: {png_path}")


if __name__ == "__main__":
    main()
