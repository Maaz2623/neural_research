import argparse, subprocess, sys
parser = argparse.ArgumentParser(); parser.add_argument("experiment_id"); args = parser.parse_args()
configs = {
    "M00-MARKOV-NEXT-V1": ("scripts/run_experiment.py", "experiment_configs/m00_markov_next_symbol.json"),
    "M00-DELAYED-COPY-MATCHED-PARAMS-V3": ("scripts/run_neural_baselines.py", "experiment_configs/m00_delayed_copy_matched_v3.json"),
    "M00-COPY-LENGTH-GENERALIZATION-V1": ("scripts/run_neural_baselines.py", "experiment_configs/m00_copy_length_generalization.json"),
    "M00-COPY-POSITION-EXTRAPOLATION-V2": ("scripts/run_neural_baselines.py", "experiment_configs/m00_copy_position_extrapolation_v2.json"),
    "M00-COPY-RELATIVE-POSITION-V3": ("scripts/run_neural_baselines.py", "experiment_configs/m00_copy_relative_position_v3.json"),
    "M02-MLP-XOR-V1": ("scripts/run_classification_baselines.py", "experiment_configs/m02_mlp_xor.json"),
    "M01-FAST-WEIGHT-ASSOCIATIVE-V1": ("scripts/run_fast_weight_experiment.py", None),
    "M01-DELTA-STEP-SWEEP-V2": ("scripts/run_delta_step_sweep.py", None),
    "M01-FAST-WEIGHT-ROBUSTNESS-V2": ("scripts/run_fast_weight_robustness.py", None),
}
if args.experiment_id not in configs:
    raise SystemExit("Unknown experiment_id; consult experiment_configs.")
script, config = configs[args.experiment_id]
command = [sys.executable, script] + ([] if config is None else ["--config", config])
subprocess.run(command, check=True)
