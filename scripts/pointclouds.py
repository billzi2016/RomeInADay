"""
从多个固定角度渲染点云，每个角度输出一张独立图片到 pointclouds/。

用法:
  python scripts/pointclouds.py \
    --bundle Rome16K/bundle/bundle.db.out \
    --poses  results/poses.json \
    --out    pointclouds/
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


VIEWS = [
    ("top",          90,   0),
    ("front",        15,   0),
    ("back",         15, 180),
    ("left",         15,  90),
    ("right",        15, 270),
    ("iso_ne",       35,  45),
    ("iso_nw",       35, 135),
    ("iso_se",       35, -45),
    ("iso_sw",       35, -135),
    ("low_front",     5,   0),
    ("high_oblique", 60,  30),
]


def parse_bundle_lite(bundle_path: Path):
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
        if float(f_k1_k2[0]) != 0:
            cam_centers.append(-R.T @ t)

    pts = []
    for _ in range(n_pts):
        xyz = list(map(float, lines[idx].split())); idx += 1
        rgb = list(map(int, lines[idx].split())); idx += 1
        parts = lines[idx].split(); idx += 1
        pts.append((xyz, rgb))

    return np.array(cam_centers, dtype=np.float32), pts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",  default="Rome16K/bundle/bundle.db.out")
    parser.add_argument("--poses",   default="results/poses.json")
    parser.add_argument("--out",     default="pointclouds/")
    parser.add_argument("--pts",     type=int, default=80000)
    parser.add_argument("--cams",    type=int, default=800)
    parser.add_argument("--dpi",     type=int, default=180)
    args = parser.parse_args()

    import json
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    print("解析 Bundle...")
    cam_centers, raw_pts = parse_bundle_lite(Path(args.bundle))

    xyz_all = np.array([p[0] for p in raw_pts], dtype=np.float32)
    rgb_all = np.array([p[1] for p in raw_pts], dtype=np.uint8)

    # 去离群
    lo = np.percentile(xyz_all, 3, axis=0)
    hi = np.percentile(xyz_all, 97, axis=0)
    mask = np.all((xyz_all >= lo) & (xyz_all <= hi), axis=1)
    xyz_all = xyz_all[mask]; rgb_all = rgb_all[mask]

    # 下采样
    idx = np.random.choice(len(xyz_all), min(args.pts, len(xyz_all)), replace=False)
    xyz = xyz_all[idx]
    rgb = rgb_all[idx] / 255.0

    # 数据库相机
    n_cam = min(args.cams, len(cam_centers))
    cam_idx = np.random.choice(len(cam_centers), n_cam, replace=False)
    cam_sub = cam_centers[cam_idx]

    # 定位结果
    success_centers = np.empty((0, 3))
    if Path(args.poses).exists():
        poses = json.loads(Path(args.poses).read_text())
        sc = [v["center"] for v in poses.values() if v.get("success")]
        if sc:
            success_centers = np.array(sc)

    print(f"渲染 {len(VIEWS)} 个角度...")

    for name, elev, azim in VIEWS:
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        # 城市点云（真实 RGB，点够大才看得见结构）
        ax.scatter(xyz[:, 0], xyz[:, 2], xyz[:, 1],
                   s=2.0, c=rgb, alpha=0.7, linewidths=0, rasterized=True)

        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X", labelpad=4, fontsize=9, color="#555555")
        ax.set_ylabel("Z", labelpad=4, fontsize=9, color="#555555")
        ax.set_zlabel("Y", labelpad=4, fontsize=9, color="#555555")
        ax.tick_params(labelsize=7, colors="#777777")
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("#eeeeee")
        ax.yaxis.pane.set_edgecolor("#eeeeee")
        ax.zaxis.pane.set_edgecolor("#eeeeee")
        ax.grid(True, linewidth=0.4, color="#eeeeee")

        ax.set_title(f"Rome16K point cloud — {name}  (elev={elev}° azim={azim}°)",
                     fontsize=12, color="#222222", pad=10)

        out_path = out_dir / f"{name}.png"
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)
        print(f"  {out_path}")

    print(f"\n完成，{len(VIEWS)} 张图保存在 {out_dir}/")


if __name__ == "__main__":
    main()
