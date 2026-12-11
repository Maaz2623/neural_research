from __future__ import annotations

import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_natural_text_gated_retrieval_lm_v01 import (  # noqa: E402
    PackedNgramIndex,
    TrainingOnlyNgramIndex,
)


def main() -> None:
    torch.set_num_threads(2)
    data = (ROOT / "datasets/generated/frankenstein_byte/frankenstein.txt").read_bytes()
    train = list(data[: int(len(data) * 0.9)])
    rng = random.Random(1901)
    starts = [rng.randrange(100, len(train) - 100) for _ in range(16)]
    positions = [start + step for start in starts for step in range(1, 96)]
    process = psutil.Process()
    results = {}
    for name, cls in [
        ("tuple_counter_v01", TrainingOnlyNgramIndex),
        ("packed_numpy_v01", PackedNgramIndex),
    ]:
        gc.collect()
        before = process.memory_info().rss
        index = cls(4)
        build_seconds = index.build(train)
        after = process.memory_info().rss
        latencies = []
        for _ in range(5):
            t0 = time.perf_counter()
            dist, stats = index.features(positions, train, exclude_current=True)
            latencies.append(time.perf_counter() - t0)
        results[name] = {
            "build_seconds": build_seconds,
            "rss_delta_bytes": max(0, after - before),
            "feature_seconds_mean": float(np.mean(latencies)),
            "feature_seconds_sd": float(np.std(latencies, ddof=1)),
            "feature_positions": len(positions),
            "unique_contexts": len(index.counts),
            "dist": dist,
            "stats": stats,
        }
        del index
        gc.collect()

    np.testing.assert_allclose(
        results["tuple_counter_v01"]["dist"].numpy(),
        results["packed_numpy_v01"]["dist"].numpy(),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        results["tuple_counter_v01"]["stats"].numpy(),
        results["packed_numpy_v01"]["stats"].numpy(),
        rtol=1e-6,
        atol=1e-7,
    )
    for row in results.values():
        row.pop("dist")
        row.pop("stats")
    print(json.dumps({"feature_parity": True, "results": results}, indent=2))


if __name__ == "__main__":
    main()
