import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
files = sorted((root / "results/raw").glob("*.json"))
if not files:
    print("No recorded results yet.")
for path in files:
    r = json.loads(path.read_text(encoding="utf-8"))
    config = r.get("config", {})
    print(path.name, config.get("architecture", config.get("experiment_id", "unknown")),
          config.get("benchmark", "unlabeled"), r.get("summary", "see run rows"))
