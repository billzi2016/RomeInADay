#!/bin/bash
# 环境安装 — conda rome3d + nerfstudio（可选）
# 用法: bash setup.sh

set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== 创建 conda 环境 rome3d (Python 3.11) ==="
conda create -n rome3d python=3.11 -y

echo "=== 安装核心依赖 ==="
conda run -n rome3d pip install \
  faiss-cpu opencv-python numpy tqdm \
  matplotlib requests plotly pyvista \
  open3d

echo "=== 安装 nerfstudio（NeRF + 3DGS，可选）==="
conda run -n rome3d pip install nerfstudio gsplat

echo ""
echo "=== 验证 MPS ==="
conda run -n rome3d python -c "import torch; print('MPS 可用:', torch.backends.mps.is_available())"

echo ""
echo "安装完成！激活环境: conda activate rome3d"
echo ""
echo "下一步:"
echo "  1. 定位:  python scripts/localize.py"
echo "  2. 可视化: python scripts/open3d_viewer.py"
echo "  3. 训练 NeRF:  bash nerf/train.sh 0"
echo "  4. 训练 3DGS:  bash 3dgs/train.sh 0"
