#!/bin/bash
# 准备单个 component 的完整数据（下载图片 + 转换格式）
# 用法: bash scripts/prepare_component.sh <component_id> <flickr_api_key> <flickr_api_secret>
#   e.g. bash scripts/prepare_component.sh 0 abc123 xyz456

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMP="${1:-0}"
API_KEY="${2:?需要 Flickr API Key}"
API_SECRET="${3:-}"

BUNDLE_OUT="$ROOT/Rome16K/bundle/components/bundle.${COMP}.0.0.0.out"
BUNDLE_TXT="$ROOT/Rome16K/bundle/components/bundle.${COMP}.0.0.0.txt"
IMAGES_DIR="$ROOT/Rome16K/images/component_${COMP}"
COLMAP_DIR="$ROOT/Rome16K/colmap/component_${COMP}"

echo "=== 准备 Component ${COMP} ==="

# 1. 下载图片
echo "[1/3] 从 Flickr 下载图片 → $IMAGES_DIR"
conda run -n rome3d python "$ROOT/scripts/download_images.py" \
  --list  "$BUNDLE_TXT" \
  --out   "$IMAGES_DIR" \
  --api-key "$API_KEY" \
  --api-secret "$API_SECRET" \
  --workers 8

# 2. 转换格式
echo "[2/3] 转换 Bundle → COLMAP → $COLMAP_DIR"
conda run -n rome3d python "$ROOT/scripts/bundle_to_colmap.py" \
  --bundle "$BUNDLE_OUT" \
  --list   "$BUNDLE_TXT" \
  --images "$IMAGES_DIR" \
  --out    "$COLMAP_DIR"

# 3. nerfstudio 数据预处理（验证格式）
echo "[3/3] nerfstudio 格式校验"
conda run -n rome3d ns-process-data colmap \
  --data "$COLMAP_DIR" \
  --output-dir "$COLMAP_DIR/ns_data" \
  --no-gpu

echo ""
echo "完成! 数据已就绪: $COLMAP_DIR/ns_data"
echo "下一步运行训练: bash nerf/train.sh ${COMP} 或 bash 3dgs/train.sh ${COMP}"
