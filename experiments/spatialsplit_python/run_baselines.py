"""Measure the frozen baseline sequentially in fresh processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

task = Path(__file__).resolve().parent
for size, tag in [(2000, "baseline-small"), *[(0, f"baseline-full-r{i}") for i in range(1, 4)]]:
    env = os.environ | {"BENCH_CASE": "baseline", "BENCH_SIZE": str(size), "BENCH_TAG": tag}
    print(f"START {tag}", flush=True)
    with (task / f"{tag}.log").open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-B", str(task / "benchmark.py")],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    report = json.loads((task / f"{tag}.json").read_text(encoding="utf-8"))
    print(json.dumps({k: report[k] for k in ("tag", "seconds", "peak_rss_gib", "equality")}), flush=True)
