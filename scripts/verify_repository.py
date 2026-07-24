from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = [
    'models/preprocessor.joblib',
    'models/linear_models.joblib',
    'models/processed_arrays.npz',
    'results/phase1/06_export/phase1_gate.json',
    'results/phase2a/phase2a_gate.json',
    'results/phase2b_targeted/phase2b_targeted_gate.json',
    'results/phase2c_workload_replay/phase2c_gate.json',
    'tables/final/plaintext_operating_profiles.csv',
    'tables/final/ckks_fidelity_summary.csv',
    'tables/final/adaptive_ablation_summary.csv',
]
missing=[p for p in EXPECTED if not (ROOT/p).exists()]
statuses={
    'phase1': json.loads((ROOT/'results/phase1/06_export/phase1_gate.json').read_text())['status'],
    'phase2a': json.loads((ROOT/'results/phase2a/phase2a_gate.json').read_text())['status'],
    'phase2b_targeted': json.loads((ROOT/'results/phase2b_targeted/phase2b_targeted_gate.json').read_text())['status'],
    'phase2c': json.loads((ROOT/'results/phase2c_workload_replay/phase2c_gate.json').read_text())['status'],
}
print(json.dumps({'missing':missing,'gate_statuses':statuses},indent=2))
if missing: sys.exit(1)
