"""Gate 3 Step 1: Generate 300+ OpenSim 6-DOF knee simulations across real OpenCap subjects,
speeds, cut angles (running 0 deg + side-step cutting 15-60 deg), knee flexion angles, and fatigue.

Uses validated Knee_Model_V2 (runner18_scaled_fixed{15,30,45,60}.osim) with pre-settled
equilibrium states, 3D ExternalLoads in femur_r frame, and ControlSetController vasti activations.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import os
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
import yaml


DEFAULT_OPENSIM_CMD = r"C:\VIKZ\OpenSim 4.6\bin\opensim-cmd.exe"
DEFAULT_KNEE_MODEL_DIR = r"C:\VIKZ\gate1_folder\Knee_Model_V2"
DEFAULT_OPENCAP_DIR = r"C:\VIKZ\FieldStudy_OpenCap"
DEFAULT_SETTLED_DIR = r"C:\VIKZ\Gate3_Data\settled_states"
DEFAULT_RUNS_DIR = r"C:\VIKZ\Gate3_Data\sim_runs"
DEFAULT_OUT_CSV = r"C:\VIKZ\Gate3_Data\gate3_physics_dataset.csv"

FLEX_ANGLES = [15, 30, 45, 60]
PULSE_DURATION = 0.25
DT = 0.005


def load_opencap_subjects(opencap_dir, n_train=22, n_test=8, seed=42):
    """Load real subject anthropometry from FieldStudy_OpenCap metadata and split by subject."""
    metas = sorted(glob.glob(os.path.join(opencap_dir, "subject*", "metadata.yaml")))
    rows = []
    for mpath in metas:
        subj = os.path.basename(os.path.dirname(mpath))
        with open(mpath, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        rows.append(
            {
                "subject": subj,
                "mass_kg": float(d["mass_kg"]),
                "height_m": float(d["height_m"]),
                "sex": str(d.get("sex", "u")).lower(),
            }
        )
    df = pd.DataFrame(rows)
    # Stratified sort by mass_kg so train and test span the full body-mass range
    df = df.sort_values("mass_kg").reset_index(drop=True)
    idx = np.linspace(0, len(df) - 1, n_train + n_test, dtype=int)
    selected = df.iloc[idx].copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(selected))
    test_idx = set(perm[:n_test])
    selected["split"] = ["test" if i in test_idx else "train" for i in range(len(selected))]
    return selected


def build_case_matrix(subjects_df, cases_per_subject=10, seed=42):
    """Design 300+ biomechanically realistic running (0 deg) and cutting (15-60 deg) cases."""
    rng = np.random.default_rng(seed)
    cases = []
    case_idx = 0

    for _, srow in subjects_df.iterrows():
        subj = srow["subject"]
        mass = srow["mass_kg"]
        height = srow["height_m"]
        bw = mass * 9.81

        for k in range(cases_per_subject):
            # 1/3 straight running (cut_angle=0), 2/3 side-step cutting (15-60 deg)
            is_cut = k >= (cases_per_subject // 3)
            maneuver = "cutting" if is_cut else "running"
            cut_angle = float(rng.uniform(15.0, 60.0)) if is_cut else 0.0
            speed = float(rng.uniform(2.5, 6.2))
            fatigue = float(rng.uniform(0.0, 1.0))

            # Fatigue & cutting bias toward shallower knee flexion angles
            if is_cut:
                probs = np.array([0.38, 0.37, 0.18, 0.07]) if fatigue > 0.5 else np.array([0.28, 0.37, 0.25, 0.10])
            else:
                probs = np.array([0.15, 0.35, 0.35, 0.15])
            flex_deg = int(rng.choice(FLEX_ANGLES, p=probs))

            # Biomechanical load synthesis scaled to subject BW & height (Moon 2023 / Weinhandl 2013)
            speed_norm = speed / 4.5
            cut_sin = np.sin(np.radians(cut_angle))

            # Axial tibiofemoral compression (1.5 - 3.3 BW, capped at 2600 N for contact stability)
            f_comp_bw = (1.5 + 1.05 * speed_norm + 0.35 * cut_sin) * rng.uniform(0.92, 1.08)
            f_comp_N = float(np.clip(f_comp_bw * bw, 900.0, 2600.0))

            # Anterior tibial shear (quad pull + braking deceleration + fatigue loss of control)
            f_ant_bw = (0.22 + 0.26 * speed_norm + 0.30 * cut_sin + 0.15 * fatigue) * rng.uniform(0.90, 1.10)
            f_ant_N = float(np.clip(f_ant_bw * bw, 120.0, 950.0))

            # External knee valgus torque (Nm): minimal in straight running, sharp in cutting + fatigue
            m_val_base = (0.04 + 0.48 * cut_sin) * (speed_norm ** 1.25) * (1.0 + 0.25 * fatigue)
            m_val_Nm = float(np.clip(m_val_base * mass * height * 0.40 * rng.uniform(0.88, 1.12), 2.0, 60.0))

            # Internal tibial rotation torque (Nm)
            m_ir_base = (0.03 + 0.30 * cut_sin) * speed_norm * (1.0 + 0.18 * fatigue)
            m_ir_Nm = float(np.clip(m_ir_base * mass * 0.45 * rng.uniform(0.88, 1.12), 1.0, 26.0))

            # Quadriceps (vasti) EMG activation: increases with speed & fatigue-induced quad dominance
            quad_act = float(np.clip(0.30 + 0.28 * speed_norm + 0.24 * fatigue + rng.uniform(-0.06, 0.06), 0.20, 0.95))

            cases.append(
                {
                    "case_id": f"G3_{case_idx:03d}_{subj}_{maneuver[:3]}",
                    "subject": subj,
                    "split": srow["split"],
                    "mass_kg": mass,
                    "height_m": height,
                    "sex": srow["sex"],
                    "maneuver": maneuver,
                    "speed_mps": round(speed, 3),
                    "cut_angle_deg": round(cut_angle, 2),
                    "fatigue": round(fatigue, 3),
                    "knee_flex_deg": flex_deg,
                    "f_comp_N": round(f_comp_N, 2),
                    "f_ant_N": round(f_ant_N, 2),
                    "m_valgus_Nm": round(m_val_Nm, 2),
                    "m_ir_Nm": round(m_ir_Nm, 2),
                    "quad_act": round(quad_act, 3),
                }
            )
            case_idx += 1

    return pd.DataFrame(cases)


def run_opensim_case(row, paths, clean_tmp=True):
    """Execute one settled ForwardTool OpenSim simulation and extract peak ligament/contact/DOF outputs."""
    cid = row["case_id"]
    deg = int(row["knee_flex_deg"])
    cdir = os.path.join(paths["runs_dir"], cid)
    os.makedirs(cdir, exist_ok=True)

    model_path = os.path.join(paths["knee_model_dir"], f"runner18_scaled_fixed{deg}.osim")
    init_sto = os.path.join(paths["settled_dir"], f"init_state_{deg}.sto")

    t = np.arange(0.0, PULSE_DURATION + 1e-9, DT)
    pulse = np.sin(np.pi * t / PULSE_DURATION)
    theta = np.radians(deg)

    # Rotate tibia-frame forces/torques into femur_r frame (matches Knee_Model_V2 apLaxPrep/ieLaxPrep)
    f_ant = row["f_ant_N"] * pulse
    f_comp = row["f_comp_N"] * pulse
    vx = f_ant * np.cos(theta) + f_comp * np.sin(theta)
    vy = -f_ant * np.sin(theta) + f_comp * np.cos(theta)
    vz = np.zeros_like(t)

    # Knee valgus torque (-tx in femur_r) and internal tibial rotation torque (+ty in femur_r)
    tx = -row["m_valgus_Nm"] * pulse * np.cos(theta) + row["m_ir_Nm"] * pulse * np.sin(theta)
    ty = row["m_valgus_Nm"] * pulse * np.sin(theta) + row["m_ir_Nm"] * pulse * np.cos(theta)
    tz = np.zeros_like(t)

    # Tibial plateau point expressed in femur_r (from apLaxPrep.m / ieLaxPrep.m)
    px = -0.006 - 0.064 * np.sin(theta)
    py = -0.449 - 0.064 * np.cos(theta)
    pz = 0.0

    mot_p = os.path.join(cdir, "load.mot")
    with open(mot_p, "w", encoding="utf-8") as f:
        f.write(f"load\nversion=1\nnRows={len(t)}\nnColumns=10\ninDegrees=yes\nendheader\n")
        f.write(
            "time\tfemur_r_force_vx\tfemur_r_force_vy\tfemur_r_force_vz\t"
            "femur_r_force_px\tfemur_r_force_py\tfemur_r_force_pz\t"
            "femur_r_torque_x\tfemur_r_torque_y\tfemur_r_torque_z\n"
        )
        for i in range(len(t)):
            f.write(
                f"{t[i]:.4f}\t{vx[i]:.4f}\t{vy[i]:.4f}\t{vz[i]:.4f}\t"
                f"{px:.6f}\t{py:.6f}\t{pz:.6f}\t{tx[i]:.4f}\t{ty[i]:.4f}\t{tz[i]:.4f}\n"
            )

    ctrl_p = os.path.join(cdir, "controls.sto")
    with open(ctrl_p, "w", encoding="utf-8") as f:
        f.write(f"controls\nversion=1\nnRows={len(t)}\nnColumns=4\ninDegrees=no\nendheader\n")
        f.write("time\tvas_med_r\tvas_int_r\tvas_lat_r\n")
        for ti, p in zip(t, pulse):
            a = max(0.01, row["quad_act"] * p)
            f.write(f"{ti:.4f}\t{a:.4f}\t{a:.4f}\t{a:.4f}\n")

    ext_p = os.path.join(cdir, "ext_loads.xml")
    with open(ext_p, "w", encoding="utf-8") as f:
        f.write(
            f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="30000"><ExternalLoads name="cut"><objects>
<ExternalForce name="knee_load"><isDisabled>false</isDisabled><applied_to_body>tibia_r</applied_to_body>
<force_expressed_in_body>femur_r</force_expressed_in_body><point_expressed_in_body>femur_r</point_expressed_in_body>
<force_identifier>femur_r_force_v</force_identifier><point_identifier>femur_r_force_p</point_identifier><torque_identifier>femur_r_torque_</torque_identifier>
</ExternalForce></objects><datafile>{mot_p}</datafile><lowpass_cutoff_frequency_for_load_kinematics>-1</lowpass_cutoff_frequency_for_load_kinematics></ExternalLoads></OpenSimDocument>"""
        )

    fd_p = os.path.join(cdir, "fd_setup.xml")
    with open(fd_p, "w", encoding="utf-8") as f:
        f.write(
            f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40600"><ForwardTool name="{cid}">
<model_file>{model_path}</model_file><results_directory>{cdir}</results_directory>
<initial_time>0</initial_time><final_time>{PULSE_DURATION:.2f}</final_time>
<maximum_number_of_integrator_steps>15000</maximum_number_of_integrator_steps>
<integrator_error_tolerance>1e-3</integrator_error_tolerance>
<states_file>{init_sto}</states_file>
<AnalysisSet name="Analyses"><objects><ForceReporter name="ForceReporter">
<on>true</on><start_time>0</start_time><end_time>{PULSE_DURATION:.2f}</end_time><step_interval>10</step_interval><in_degrees>true</in_degrees>
</ForceReporter></objects></AnalysisSet>
<ControllerSet name="Controllers"><objects><ControlSetController name="quad_ctrl">
<enabled>true</enabled><controls_file>{ctrl_p}</controls_file>
</ControlSetController></objects></ControllerSet>
<external_loads_file>{ext_p}</external_loads_file></ForwardTool></OpenSimDocument>"""
        )

    t0 = time.time()
    res = subprocess.run(
        [paths["opensim_cmd"], "run-tool", fd_p], cwd=paths["knee_model_dir"], capture_output=True, text=True
    )
    sim_time_s = time.time() - t0

    fr_path = os.path.join(cdir, f"{cid}_ForceReporter_forces.sto")
    st_path = os.path.join(cdir, f"{cid}_states_degrees.mot")
    if res.returncode != 0 or not os.path.isfile(fr_path) or not os.path.isfile(st_path):
        return {**row, "sim_ok": False, "sim_time_s": sim_time_s, "err": res.stderr[-200:]}

    with open(fr_path, "r", encoding="utf-8") as f:
        flines = f.readlines()
    fh = next(i for i, l in enumerate(flines) if l.strip().lower() == "endheader")
    fcols = flines[fh + 1].strip().split("\t")
    farr = np.array([[float(x) for x in r.split()] for r in flines[fh + 2 :] if r.strip()])

    ft = farr[:, 0]
    a_acl = farr[:, fcols.index("aACL")]
    p_acl = farr[:, fcols.index("pACL")]
    tot_acl = a_acl + p_acl
    mcl = farr[:, fcols.index("aMCL")] + farr[:, fcols.index("iMCL")] + farr[:, fcols.index("pMCL")]
    med_tf_y = np.abs(farr[:, fcols.index("medial_tf.tibia_r.force.Y")])
    lat_tf_y = np.abs(farr[:, fcols.index("lateral_tf.tibia_r.force.Y")])
    vas_tot = farr[:, fcols.index("vas_med_r")] + farr[:, fcols.index("vas_int_r")] + farr[:, fcols.index("vas_lat_r")]

    with open(st_path, "r", encoding="utf-8") as f:
        slines = f.readlines()
    sh = next(i for i, l in enumerate(slines) if l.strip().lower() == "endheader")
    scols = slines[sh + 1].strip().split("\t")
    sarr = np.array([[float(x) for x in r.split()] for r in slines[sh + 2 :] if r.strip()])

    def _col(sub):
        match = [c for c in scols if sub in c and c.endswith("/value")]
        return sarr[:, scols.index(match[0])] if match else np.zeros(len(sarr))

    k_add = _col("knee_add_r")
    k_rot = _col("knee_rot_r")
    k_tx = _col("knee_tx_r") * 1000.0  # mm

    out = {
        **row,
        "sim_ok": True,
        "sim_time_s": round(sim_time_s, 2),
        "peak_acl_N": round(float(tot_acl.max()), 2),
        "peak_aACL_N": round(float(a_acl.max()), 2),
        "peak_pACL_N": round(float(p_acl.max()), 2),
        "acl_impulse_Ns": round(float(np.trapezoid(tot_acl, ft)), 2),
        "peak_mcl_N": round(float(mcl.max()), 2),
        "peak_tf_contact_N": round(float((med_tf_y + lat_tf_y).max()), 2),
        "peak_vas_force_N": round(float(vas_tot.max()), 2),
        "peak_valgus_deg": round(float(np.max(np.abs(k_add - k_add[0]))), 2),
        "peak_rot_deg": round(float(np.max(np.abs(k_rot - k_rot[0]))), 2),
        "peak_ant_tx_mm": round(float(np.max(k_tx - k_tx[0])), 2),
        "err": "",
    }
    if clean_tmp:
        shutil.rmtree(cdir, ignore_errors=True)
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Gate 3 Step 1: Run OpenSim 6-DOF knee physics sweep.")
    parser.add_argument("--pilot", action="store_true", help="Run only 4 pilot cases (1 per flexion angle)")
    parser.add_argument("--opensim-cmd", default=DEFAULT_OPENSIM_CMD)
    parser.add_argument("--knee-model-dir", default=DEFAULT_KNEE_MODEL_DIR)
    parser.add_argument("--opencap-dir", default=DEFAULT_OPENCAP_DIR)
    parser.add_argument("--settled-dir", default=DEFAULT_SETTLED_DIR)
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out-csv", default=DEFAULT_OUT_CSV)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = {
        "opensim_cmd": args.opensim_cmd,
        "knee_model_dir": args.knee_model_dir,
        "opencap_dir": args.opencap_dir,
        "settled_dir": args.settled_dir,
        "runs_dir": args.runs_dir,
    }
    subjects_df = load_opencap_subjects(args.opencap_dir, n_train=22, n_test=8, seed=42)
    cases_df = build_case_matrix(subjects_df, cases_per_subject=10, seed=42)
    if args.pilot:
        cases_df = cases_df.groupby("knee_flex_deg").first().reset_index()
    else:
        cases_df = cases_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"Running {len(cases_df)} OpenSim simulations ({subjects_df['split'].value_counts().to_dict()} subjects)...")
    t_start = time.time()
    results = []
    workers = 4 if args.pilot else args.workers

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_opensim_case, row.to_dict(), paths, not args.pilot) for _, row in cases_df.iterrows()]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 30 == 0 or done == len(cases_df):
                ok_n = sum(r["sim_ok"] for r in results)
                print(f"  Progress: {done}/{len(cases_df)} ({ok_n} ok) in {time.time() - t_start:.1f}s", flush=True)

    out_df = pd.DataFrame(results).sort_values("case_id").reset_index(drop=True)
    if not args.pilot:
        out_df.to_csv(args.out_csv, index=False)
        print(f"Saved {len(out_df)} cases to {args.out_csv}")
    else:
        print(
            out_df[
                [
                    "case_id",
                    "knee_flex_deg",
                    "maneuver",
                    "speed_mps",
                    "cut_angle_deg",
                    "fatigue",
                    "peak_acl_N",
                    "peak_mcl_N",
                    "peak_valgus_deg",
                    "peak_ant_tx_mm",
                    "sim_ok",
                ]
            ]
        )


if __name__ == "__main__":
    main()
