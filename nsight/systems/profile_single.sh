#!/usr/bin/env bash
set -euo pipefail
cd /root/ai-lab
precision=${1:-BF16}
case "$precision" in FP32|TF32|FP16|BF16) ;; *) echo "Expected FP32, TF32, FP16 or BF16" >&2; exit 2;; esac
out="$PWD/nsight/systems"
exec /root/.local/share/nsight_systems/nsys profile \
  --trace=cuda,nvtx,cudnn,cublas --cuda-graph-trace=graph --sample=none \
  --gpuctxsw=true --gpu-metrics-devices=0 --gpu-metrics-frequency=10000 \
  --gpu-metrics-set="file:$out/gh100-single.config" \
  -o "$out/single_${precision}_$(date +%Y%m%d_%H%M%S)" \
  "$PWD/.venv/bin/python" -u "$PWD/experiments/datatype_test.py" "$precision"
