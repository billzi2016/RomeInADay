#!/bin/bash
# 环境安装 — Python 虚拟环境 + nerfstudio + gsplat
# 用法: bash setup.sh

set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== 创建虚拟环境 ==="
python3 -m venv .venv
source .venv/bin/activate

echo "=== 升级 pip ==="
pip install --upgrade pip

echo "=== 安装 nerfstudio（含 nerfacto + splatfacto）==="
pip install nerfstudio

echo "=== 安装 gsplat（独立 3DGS 库）==="
pip install gsplat

echo "=== 安装脚本依赖 ==="
pip install requests

echo ""
echo "=== 验证 MPS ==="
python -c "import torch; print('MPS 可用:', torch.backends.mps.is_available())"

echo ""
echo "=== 验证 nerfstudio ==="
ns-train --help > /dev/null && echo "nerfstudio OK"

echo ""
echo "安装完成! 激活环境: source .venv/bin/activate"
echo ""
echo "下一步:"
echo "  1. 获取 Flickr API Key: https://www.flickr.com/services/apps/create/apply/"
echo "  2. 下载图片 + 转换格式:"
echo "     bash scripts/prepare_component.sh 0 <API_KEY> <API_SECRET>"
echo "  3. 训练 NeRF:  bash nerf/train.sh 0"
echo "  4. 训练 3DGS:  bash 3dgs/train.sh 0"
