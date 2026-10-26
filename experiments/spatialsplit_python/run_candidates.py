"""Measure the final candidate serially, keeping cold and warm caches separate."""

import json
import os
import subprocess
import sys
from pathlib import Path

task = Path(__file__).resolve().parent
cases = [
    (2000, "candidate-small", "small", "4"),
    *[(0, f"candidate-cold-r{i}", f"cold-r{i}", "4") for i in range(1, 4)],
    *[(0, f"candidate-warm-r{i}", "cold-r1", "4") for i in range(1, 4)],
    (0, "candidate-warm-serial", "cold-r1", "1"),
]
for size, tag, cache, workers in cases:
    env = os.environ | {"BENCH_CASE": "candidate", "BENCH_SIZE": str(size), "BENCH_TAG": tag,
                        "CACHE_NAME": cache, "WORKERS": workers}
    print(f"START {tag}", flush=True)
    with (task / f"{tag}.log").open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-B", str(task / "benchmark.py")],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    report = json.loads((task / f"{tag}.json").read_text(encoding="utf-8"))
    print(json.dumps({k: report[k] for k in ("tag", "seconds", "peak_rss_gib", "equality")}), flush=True)
