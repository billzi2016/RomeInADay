"""
Rome16K 定位结果可视化

生成四张图:
  1. 三维点云俯视图 + 数据库相机位置
  2. 查询图定位结果（成功/失败）分布
  3. 定位成功率饼图
  4. 相机高度分布直方图

用法:
  python scripts/visualize.py \
    --bundle   Rome16K/bundle/bundle.db.out \
    --poses    results/poses.json \
    --out      results/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无头模式，保存文件不弹窗
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D


# ─── 复用 bundle 解析（轻量版，只取相机和点坐标）──────────────────────────

def parse_bundle_lite(bundle_path: Path):
    """只解析相机中心和三维点，跳过描述子"""
    with open(bundle_path) as f:
        lines = f.read().splitlines()

    idx = 0
    while not lines[idx][0].isdigit():
        idx += 1
    n_cams, n_pts = map(int, lines[idx].split()); idx += 1

    cam_centers = []
    for _ in range(n_cams):
        f_k1_k2 = lines[idx].split(); idx += 1
        R = np.array([list(map(float, lines[idx + r].split())) for r in range(3)]); idx += 3
        t = np.array(list(map(float, lines[idx].split()))); idx += 1
        f_val = float(f_k1_k2[0])
        if f_val != 0:
            cam_centers.append(-R.T @ t)  # 世界坐标系中的相机中心

    pts = []
    for _ in range(n_pts):
        xyz = list(map(float, lines[idx].split())); idx += 1
        idx += 1  # rgb
        parts = lines[idx].split(); idx += 1
        nv = int(parts[0])
        idx  # views 行已在上面读过
        pts.append(xyz)

    return np.array(cam_centers, dtype=np.float32), np.array(pts, dtype=np.float32)


def remove_outliers(pts, percentile=98):
    """按坐标范围裁剪离群点"""
    lo = np.percentile(pts, 100 - percentile, axis=0)
    hi = np.percentile(pts,       percentile, axis=0)
    mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    return pts[mask]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default="Rome16K/bundle/bundle.db.out")
    parser.add_argument("--poses",  default="results/poses.json")
    parser.add_argument("--out",    default="results")
    parser.add_argument("--subsample", type=int, default=80000, help="点云采样数量")
    args = parser.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # ── 加载数据 ──────────────────────────────────────────────────────────
    print("解析 Bundle（仅相机 + 点坐标）...")
    cam_centers, pt_xyz = parse_bundle_lite(Path(args.bundle))
    print(f"  数据库相机: {len(cam_centers):,}  三维点: {len(pt_xyz):,}")

    # 去离群点 + 下采样
    pt_xyz = remove_outliers(pt_xyz)
    if len(pt_xyz) > args.subsample:
        idx = np.random.choice(len(pt_xyz), args.subsample, replace=False)
        pt_xyz = pt_xyz[idx]

    # 加载定位结果
    poses = {}
    if Path(args.poses).exists():
        poses = json.loads(Path(args.poses).read_text())
    success_centers = np.array([v["center"] for v in poses.values() if v.get("success")])
    fail_names      = [k for k, v in poses.items() if not v.get("success")]
    n_success = len(success_centers)
    n_fail    = len(fail_names)
    n_total   = n_success + n_fail

    print(f"  定位结果: 成功 {n_success} / 失败 {n_fail} / 合计 {n_total}")

    # ── 图 1+2：俯视图（XZ平面）──────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor("white")

    for ax in axes:
        ax.set_facecolor("white")
        ax.tick_params(colors="#444444")
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")

    # 左：点云 + 数据库相机
    ax = axes[0]
    ax.scatter(pt_xyz[:, 0], pt_xyz[:, 2],
               s=0.3, c="#58a6ff", alpha=0.15, linewidths=0, rasterized=True)
    ax.scatter(cam_centers[:, 0], cam_centers[:, 2],
               s=4, c="#f0883e", alpha=0.6, label=f"DB cameras ({len(cam_centers):,})", zorder=3)
    ax.set_title("Point Cloud + DB Camera Positions (top-down)", color="black", fontsize=13)
    ax.set_xlabel("X", color="#444444"); ax.set_ylabel("Z", color="#444444")
    ax.legend(facecolor="white", edgecolor="#cccccc", labelcolor="black", fontsize=9)

    # right: point cloud + query localization results
    ax = axes[1]
    ax.scatter(pt_xyz[:, 0], pt_xyz[:, 2],
               s=0.3, c="#58a6ff", alpha=0.15, linewidths=0, rasterized=True)
    if n_success > 0:
        ax.scatter(success_centers[:, 0], success_centers[:, 2],
                   s=40, c="#3fb950", alpha=0.9, label=f"Localized ({n_success})",
                   marker="^", zorder=5, edgecolors="white", linewidths=0.4)
    patch_fail = mpatches.Patch(color="#f85149", label=f"Failed ({n_fail})")
    handles = [patch_fail]
    if n_success > 0:
        handles = [mpatches.Patch(color="#3fb950", label=f"Localized ({n_success})"), patch_fail]
    ax.set_title("Query Localization Results (top-down)", color="black", fontsize=13)
    ax.set_xlabel("X", color="#444444"); ax.set_ylabel("Z", color="#444444")
    ax.legend(handles=handles, facecolor="white", edgecolor="#cccccc",
              labelcolor="black", fontsize=9)

    plt.tight_layout(pad=2)
    p1 = out_dir / "viz_topdown.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"保存: {p1}")

    # ── 图 2：统计面板 ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    # 饼图
    ax = axes[0]
    ax.set_facecolor("white")
    if n_total > 0:
        wedges, texts, autotexts = ax.pie(
            [n_success, n_fail],
            labels=["Success", "Failed"],
            colors=["#3fb950", "#f85149"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": "white", "fontsize": 12},
            wedgeprops={"linewidth": 1.5, "edgecolor": "white"},
        )
        for at in autotexts:
            at.set_fontsize(11)
    ax.set_title(f"Localization Rate  ({n_success}/{n_total})", color="black", fontsize=13)

    # camera height distribution (Y axis)
    ax = axes[1]
    ax.set_facecolor("white")
    ax.tick_params(colors="#444444")
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")

    y_db = cam_centers[:, 1]
    y_db_clean = y_db[(y_db > np.percentile(y_db, 2)) & (y_db < np.percentile(y_db, 98))]
    ax.hist(y_db_clean, bins=60, color="#58a6ff", alpha=0.7, label="DB cameras")

    if n_success > 0:
        y_q = success_centers[:, 1]
        ax.hist(y_q, bins=20, color="#3fb950", alpha=0.85, label="Localized queries")

    ax.set_title("Camera Height Distribution (Y axis)", color="black", fontsize=13)
    ax.set_xlabel("Y coordinate", color="#444444")
    ax.set_ylabel("Count", color="#444444")
    ax.legend(facecolor="white", edgecolor="#cccccc", labelcolor="black", fontsize=9)

    plt.tight_layout(pad=2)
    p2 = out_dir / "viz_stats.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"保存: {p2}")

    # ── 图 3：3D 散点（matplotlib 3D，500 相机 + 10k 点）────────────────
    fig = plt.figure(figsize=(10, 8))
    fig.patch.set_facecolor("white")
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.set_facecolor("white")

    sub_pts = pt_xyz[np.random.choice(len(pt_xyz), min(10000, len(pt_xyz)), replace=False)]
    ax3.scatter(sub_pts[:, 0], sub_pts[:, 2], sub_pts[:, 1],
                s=0.5, c="#58a6ff", alpha=0.2, linewidths=0, rasterized=True)

    sub_cam = cam_centers[np.random.choice(len(cam_centers), min(500, len(cam_centers)), replace=False)]
    ax3.scatter(sub_cam[:, 0], sub_cam[:, 2], sub_cam[:, 1],
                s=8, c="#f0883e", alpha=0.8, zorder=4)

    if n_success > 0:
        ax3.scatter(success_centers[:, 0], success_centers[:, 2], success_centers[:, 1],
                    s=50, c="#3fb950", alpha=0.95, marker="^", zorder=6,
                    edgecolors="white", linewidths=0.5)

    ax3.set_title("Rome16K 3D Scene", color="black", fontsize=13)
    ax3.xaxis.pane.fill = False; ax3.yaxis.pane.fill = False; ax3.zaxis.pane.fill = False
    ax3.tick_params(colors="gray", labelsize=7)
    ax3.set_xlabel("X", color="#444444", fontsize=8)
    ax3.set_ylabel("Z", color="#444444", fontsize=8)
    ax3.set_zlabel("Y", color="#444444", fontsize=8)

    p3 = out_dir / "viz_3d.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"保存: {p3}")

    print(f"\n全部可视化完成，保存在 {out_dir}/")
    print(f"  viz_topdown.png  — top-down point cloud + camera positions")
    print(f"  viz_stats.png    — success rate pie + height histogram")
    print(f"  viz_3d.png       — 3D scatter plot")


if __name__ == "__main__":
    main()
