"""
生成可交互的 3D 点云 HTML，在浏览器中自由旋转/缩放探索。

用法:
  pip install plotly
  python scripts/explore.py \
    --bundle Rome16K/bundle/bundle.db.out \
    --poses  results/poses.json \
    --out    results/explore.html

打开 results/explore.html 即可在浏览器中探索。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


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


def remove_outliers(pts, percentile=97):
    lo = np.percentile(pts, 100 - percentile, axis=0)
    hi = np.percentile(pts, percentile, axis=0)
    mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    return pts[mask]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",   default="Rome16K/bundle/bundle.db.out")
    parser.add_argument("--poses",    default="results/poses.json")
    parser.add_argument("--out",      default="results/explore.html")
    parser.add_argument("--pts",      type=int, default=120000, help="点云采样数")
    parser.add_argument("--cams",     type=int, default=1000,   help="数据库相机采样数")
    args = parser.parse_args()

    print("解析 Bundle...")
    cam_centers, raw_pts = parse_bundle_lite(Path(args.bundle))
    print(f"  相机: {len(cam_centers):,}  原始 3D 点: {len(raw_pts):,}")

    # 点云坐标 + RGB 颜色
    xyz_all = np.array([p[0] for p in raw_pts], dtype=np.float32)
    rgb_all = np.array([p[1] for p in raw_pts], dtype=np.uint8)

    # 去离群 + 下采样
    mask = np.all(
        (xyz_all >= np.percentile(xyz_all, 3, axis=0)) &
        (xyz_all <= np.percentile(xyz_all, 97, axis=0)),
        axis=1,
    )
    xyz_all = xyz_all[mask]; rgb_all = rgb_all[mask]
    idx = np.random.choice(len(xyz_all), min(args.pts, len(xyz_all)), replace=False)
    xyz = xyz_all[idx]; rgb = rgb_all[idx]

    colors = [f"rgb({r},{g},{b})" for r, g, b in rgb]

    # 加载定位结果
    poses = {}
    if Path(args.poses).exists():
        poses = json.loads(Path(args.poses).read_text())
    success_centers = np.array([v["center"] for v in poses.values() if v.get("success")])

    # 数据库相机（下采样）
    n_cam = min(args.cams, len(cam_centers))
    cam_idx = np.random.choice(len(cam_centers), n_cam, replace=False)
    cam_sub = cam_centers[cam_idx]

    fig = go.Figure()

    # 1. 点云（真实 RGB）—— 默认显示，点够大才能看到城市结构
    fig.add_trace(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 2], z=xyz[:, 1],
        mode="markers",
        marker=dict(size=2.5, color=colors, opacity=0.85),
        name=f"Point cloud ({len(xyz):,})",
        hoverinfo="skip",
    ))

    # 2. 数据库相机（默认隐藏，点图例可显示）
    fig.add_trace(go.Scatter3d(
        x=cam_sub[:, 0], y=cam_sub[:, 2], z=cam_sub[:, 1],
        mode="markers",
        marker=dict(size=2, color="#f0883e", symbol="circle", opacity=0.6),
        name=f"DB cameras ({n_cam:,})",
        hoverinfo="skip",
        visible="legendonly",
    ))

    # 3. 成功定位查询（默认隐藏）
    if len(success_centers) > 0:
        fig.add_trace(go.Scatter3d(
            x=success_centers[:, 0], y=success_centers[:, 2], z=success_centers[:, 1],
            mode="markers",
            marker=dict(size=3, color="#3fb950", symbol="circle", opacity=0.8),
            name=f"Localized queries ({len(success_centers)})",
            hoverinfo="skip",
            visible="legendonly",
        ))

    fig.update_layout(
        title=dict(text="Rome16K — Interactive 3D Point Cloud", font=dict(size=18)),
        scene=dict(
            xaxis=dict(title="X", showbackground=False, gridcolor="#dddddd"),
            yaxis=dict(title="Z", showbackground=False, gridcolor="#dddddd"),
            zaxis=dict(title="Y", showbackground=False, gridcolor="#dddddd"),
            bgcolor="white",
            aspectmode="data",
        ),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#cccccc", borderwidth=1),
        paper_bgcolor="white",
        margin=dict(l=0, r=0, t=50, b=0),
        width=1400,
        height=900,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")
    print(f"交互式 HTML 已保存: {out}")
    print("用浏览器打开即可自由旋转/缩放探索")


if __name__ == "__main__":
    main()
