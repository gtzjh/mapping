#!/usr/bin/env bash
# 云端 GPU 持续负载：使用 PyTorch 循环矩阵乘法，目标为持续高于 50% 的利用率。
# 从任意目录运行 bash /项目路径/keepgpualive.sh；每 30 秒报告运行状态。
# 矩阵规模、设备和批次在下方 Python 大写配置中调整；Ctrl+C 停止。
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PATH="/opt/conda/condabin:$PATH"
source ./init.sh

exec python -u - <<'PY'
"""Keep CUDA busy using a fixed set of matrices."""

from datetime import datetime
import time

import torch

GPU_DEVICE = 0  # CUDA 设备序号；当前云端只有一张 A100。
MATRIX_SIZE = 4096  # 方阵边长；三个 float32 方阵约占 192 MiB。
SYNC_BATCHES = 64  # 每次同步前连续提交的矩阵乘法次数。
LOG_INTERVAL_SECONDS = 30  # 状态报告间隔，单位：秒。


def main() -> None:
    """Run continuous CUDA work until interrupted."""
    device = torch.device(f"cuda:{GPU_DEVICE}")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    left = torch.randn((MATRIX_SIZE, MATRIX_SIZE), device=device)
    right = torch.randn_like(left)
    output = torch.empty_like(left)
    completed = 0
    next_report = time.monotonic() + LOG_INTERVAL_SECONDS
    print(
        f"{datetime.now().isoformat(timespec='seconds')} "
        f"GPU load started: {torch.cuda.get_device_name(device)}, "
        f"matrix={MATRIX_SIZE}, target utilization >= 50%; Ctrl+C stops."
    )
    with torch.inference_mode():
        while True:
            for _ in range(SYNC_BATCHES):
                torch.mm(left, right, out=output)
            torch.cuda.synchronize(device)
            completed += SYNC_BATCHES
            if time.monotonic() >= next_report:
                print(
                    f"{datetime.now().isoformat(timespec='seconds')} "
                    f"GPU load active: completed products={completed}."
                )
                next_report = time.monotonic() + LOG_INTERVAL_SECONDS


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("GPU load stopped.")
PY
