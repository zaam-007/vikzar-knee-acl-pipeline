STEPS TO RUN:

1. Clone the Repository
bash
git clone <YOUR_GITHUB_REPO_URL>
cd <YOUR_REPO_FOLDER>
2. Create the Python Environment & Install Dependencies

Using Conda (recommended):

bash
conda create -n vikzar_acl python=3.10 -y
conda activate vikzar_acl
pip install numpy pandas scikit-learn matplotlib pyyaml

(Or with plain Python 3.10+ without Conda: python -m venv venv, activate it, and run the same pip install line.)

3. Run the Pipeline on the Included Sample OpenCap File (<2 sec)
bash
python run_pipeline.py --input sample_data --out gate4_output --compare-tiers
4. Run on Any Unseen Public OpenCap File (<2 sec)

Point --input at any OpenCap .mot kinematics file or trial/subject folder:

bash
python run_pipeline.py --input "path/to/unseen_opencap_trial.mot" --out gate4_output --compare-tiers

Expected outputs:

Terminal readout: Peak ACL Load (N & ×BW), ±95% error band, load tier (Low / Moderate / High), maneuver detection, and any out-of-distribution warnings.
gate4_output/acl_estimate.json (structured results)
gate4_output/acl_estimate_summary.png (visual load-band chart)

**Note: Download the OpenCap field study dataset before, from the excel you shared with me**
