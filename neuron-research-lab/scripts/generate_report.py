from pathlib import Path
root = Path(__file__).resolve().parents[1]
for f in sorted((root / "experiments").glob("**/*.md")):
    print(f.relative_to(root))
