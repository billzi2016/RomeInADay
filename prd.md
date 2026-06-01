# PRD：Rome16K 新视角合成

## 目标

基于 Rome16K 数据集，分别用 NeRF 和 3D Gaussian Splatting 实现罗马场景的三维重建与新视角合成，全程使用成熟库、兼容 Apple Silicon（MPS）。

---

## 库选型

### NeRF — nerfstudio

- 仓库：https://github.com/nerfstudio-project/nerfstudio
- 安装：`pip install nerfstudio`
- 选用模型：`nerfacto`（Instant-NGP 风格，速度快、质量好）
- MPS 支持：原生支持 Apple MPS，训练时自动检测设备
- 优点：数据处理、训练、渲染一条龙，内置 COLMAP 对接

### 3DGS — gsplat

- 仓库：https://github.com/nerfstudio-project/gsplat
- 安装：`pip install gsplat`
- MPS 支持：纯 PyTorch 实现，不依赖 CUDA 自定义算子，MPS 可用
- 优点：比原版 3DGS 更轻量、跨平台，nerfstudio 的 `splatfacto` 模型底层即为此库
- 替代：也可通过 nerfstudio 的 `splatfacto` 模型调用，界面统一

---

## 数据准备

Rome16K 已包含 SfM 结果（`bundle/` 目录），无需重跑 COLMAP，直接转换格式即可。

### 格式转换

```bash
# nerfstudio 提供 bundler 转换工具
ns-process-data images \
  --data Rome16K/db \
  --output-dir nerf/data \
  --sfm-tool bundler \
  --bundle-path Rome16K/bundle/bundle.out
```

转换产物：`nerf/data/transforms.json`（相机位姿）+ 图像

3DGS 同样使用此转换结果（格式相同）。

---

## NeRF 实现方案

**目录**：`nerf/`

### 训练

```bash
cd nerf
ns-train nerfacto \
  --data data/ \
  --output-dir outputs/ \
  --pipeline.model.use-appearance-embedding True \
  --max-num-iterations 30000
```

- `use-appearance-embedding`：处理 Rome16K 多来源图片的光照差异
- 训练约 1～2 小时（M 系列芯片）

### 渲染新视角

```bash
ns-render camera-path \
  --load-config outputs/nerfacto/*/config.yml \
  --camera-path-filename data/camera_path.json \
  --output-path renders/output.mp4
```

### 评估

```bash
ns-eval --load-config outputs/nerfacto/*/config.yml --output-path metrics.json
```

输出 PSNR / SSIM / LPIPS 指标。

---

## 3DGS 实现方案

**目录**：`3dgs/`

### 方案 A：通过 nerfstudio（推荐，界面统一）

```bash
cd 3dgs
ns-train splatfacto \
  --data ../nerf/data \
  --output-dir outputs/ \
  --max-num-iterations 30000
```

### 方案 B：直接用 gsplat 脚本

```python
# 3dgs/train.py
import torch
from gsplat import rasterization

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# 加载 transforms.json 中的相机参数和初始点云
# 训练循环：优化高斯位置、缩放、旋转、颜色、透明度
```

### 渲染

```bash
ns-render camera-path \
  --load-config outputs/splatfacto/*/config.yml \
  --camera-path-filename ../nerf/data/camera_path.json \
  --output-path renders/output.mp4
```

---

## 目录结构

```
RomeInADay-Scratch/
├── Rome16K/              # 原始数据集
│   ├── bundle/           # SfM 重建结果
│   ├── db/               # 数据库图像
│   ├── query/            # 查询图像
│   └── README.txt
├── nerf/                 # NeRF 工作区
│   ├── data/             # 转换后的训练数据（transforms.json + 图像）
│   ├── outputs/          # 训练输出（模型权重、config）
│   └── renders/          # 渲染视频
├── 3dgs/                 # 3DGS 工作区
│   ├── outputs/          # 训练输出
│   └── renders/          # 渲染视频
├── algo.md               # 算法选型说明
└── prd.md                # 本文件
```

---

## 环境安装

```bash
# 创建虚拟环境
python -m venv .venv && source .venv/bin/activate

# 安装 nerfstudio（含 nerfacto + splatfacto）
pip install nerfstudio

# 安装 gsplat（若单独使用方案 B）
pip install gsplat

# 验证 MPS 可用
python -c "import torch; print(torch.backends.mps.is_available())"
```

---

## 里程碑

| 阶段 | 任务 | 产物 |
|------|------|------|
| 数据准备 | bundle → transforms.json 转换 | `nerf/data/` |
| NeRF 训练 | nerfacto 30k 步 | 模型权重 + PSNR 指标 |
| 3DGS 训练 | splatfacto 30k 步 | 点云模型 + PSNR 指标 |
| 对比评估 | 两者 PSNR / SSIM / LPIPS 对比 | 评估报告 |
| 渲染输出 | 相同相机路径渲染视频 | 两段 mp4 对比视频 |
