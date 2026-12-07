"""Run the small CPU sequence baseline suite."""
import subprocess, sys
subprocess.run([sys.executable, "scripts/run_neural_baselines.py"], check=True)
