# Rome16K 数据集适用算法

## 1. 图像定位（Location Recognition）

给定一张查询图片，判断它在哪里拍摄——这是 Rome16K 数据集的原始用途。

| 算法 | 说明 |
|------|------|
| Prioritized Feature Matching | 原论文算法，基于 SIFT 特征与优先级搜索策略 |
| Bag of Words（BoW） | 视觉词典 + 倒排索引，经典基线方法 |
| NetVLAD | 深度学习版 VLAD 描述子，图像检索主流方案 |
| HLoc（SuperPoint + SuperGlue） | 层次化定位流程，目前精度最高 |

---

## 2. 三维重建（Structure-from-Motion）

从多张二维图片恢复三维结构和相机位姿。数据集本身已包含 SfM 重建结果，可作为基准对比。

| 算法 | 说明 |
|------|------|
| COLMAP | 当前最主流的 SfM 工具，支持稠密重建 |
| OpenMVG | 学术界常用，模块化设计，易于扩展 |
| VisualSFM | 较早的经典实现，支持 GPU 加速特征提取 |

---

## 3. 图神经网络多图匹配

将图像间的特征匹配关系建模为图问题，适合大规模场景下的鲁棒匹配。

| 算法 | 说明 |
|------|------|
| GNN for Multi-image Matching | daniilidis-group 提出，All-Graphs-Lead-to-Rome 论文直接使用了本数据集 |
| SuperGlue | 基于 GNN 的特征匹配网络，替代传统最近邻匹配 |

---

## 4. 新视角合成（NeRF / 3DGS）

利用 SfM 提供的相机位姿训练神经场，生成新视角图像或实时渲染场景。

| 算法 | 说明 |
|------|------|
| NeRF / Instant-NGP | 神经辐射场，从稠密多视角图像重建场景 |
| 3D Gaussian Splatting | 基于高斯点云的显式表达，渲染速度更快，支持实时预览 |

---

## 参考资料

- 数据集主页：https://www.cs.cornell.edu/projects/p2f/
- 原始论文：Li et al., *Location Recognition using Prioritized Feature Matching*, ECCV 2010
- GNN 多图匹配：https://github.com/daniilidis-group/all-graphs-lead-to-rome
