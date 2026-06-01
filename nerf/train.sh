#!/bin/bash
# NeRF 训练 (nerfstudio nerfacto) — MPS 兼容
# 用法: bash nerf/train.sh <component_id>
#   e.g. bash nerf/train.sh 0
# 环境: conda activate rome3d

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMP="${1:-0}"
DATA_DIR="$ROOT/Rome16K/colmap/component_${COMP}/ns_data"
OUT_DIR="$ROOT/nerf/outputs/component_${COMP}"

echo "=== NeRF 训练: Component ${COMP} ==="
echo "数据: $DATA_DIR"
echo "输出: $OUT_DIR"

conda run -n rome3d ns-train nerfacto \
  --data "$DATA_DIR" \
  --output-dir "$OUT_DIR" \
  --pipeline.model.use-appearance-embedding True \
  --pipeline.model.camera-optimizer.mode SO3xR3 \
  --max-num-iterations 30000 \
  --steps-per-save 5000 \
  --steps-per-eval-image 2500 \
  --viewer.quit-on-train-completion True

echo ""
echo "训练完成! 评估指标:"
conda run -n rome3d ns-eval \
  --load-config "$OUT_DIR/nerfacto/$(ls -t "$OUT_DIR/nerfacto/" | head -1)/config.yml" \
  --output-path "$OUT_DIR/metrics.json"

cat "$OUT_DIR/metrics.json"
