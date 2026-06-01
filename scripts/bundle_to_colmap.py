"""
将 Bundler .out 格式转换为 COLMAP sparse 格式，供 nerfstudio 读取。

用法:
  python scripts/bundle_to_colmap.py \
    --bundle Rome16K/bundle/components/bundle.0.0.0.0.out \
    --list   Rome16K/bundle/components/bundle.0.0.0.0.txt \
    --images Rome16K/images \
    --out    Rome16K/colmap/component_0

产物:
  <out>/sparse/0/cameras.txt
  <out>/sparse/0/images.txt
  <out>/sparse/0/points3D.txt
  <out>/images/  (符号链接到原始图片目录)
"""

import argparse
import math
import shutil
from pathlib import Path


def parse_bundle(bundle_path: Path):
    lines = bundle_path.read_text().splitlines()
    idx = 0
    assert lines[idx].startswith("# Bundle"), f"格式错误: {lines[idx]}"
    idx += 1
    n_cams, n_points = map(int, lines[idx].split())
    idx += 1

    cameras = []
    for _ in range(n_cams):
        f, k1, k2 = map(float, lines[idx].split()); idx += 1
        R = []
        for _ in range(3):
            R.append(list(map(float, lines[idx].split()))); idx += 1
        t = list(map(float, lines[idx].split())); idx += 1
        cameras.append({"f": f, "k1": k1, "k2": k2, "R": R, "t": t})

    points = []
    for _ in range(n_points):
        xyz = list(map(float, lines[idx].split())); idx += 1
        rgb = list(map(int, lines[idx].split())); idx += 1
        view_line = lines[idx].split(); idx += 1
        n_views = int(view_line[0])
        views = []
        for v in range(n_views):
            cam_idx = int(view_line[1 + v * 4])
            key_idx = int(view_line[2 + v * 4])
            x = float(view_line[3 + v * 4])
            y = float(view_line[4 + v * 4])
            views.append((cam_idx, key_idx, x, y))
        points.append({"xyz": xyz, "rgb": rgb, "views": views})

    return cameras, points


def parse_list(list_path: Path) -> list[str]:
    names = []
    for line in list_path.read_text().splitlines():
        fname = line.split()[0]
        names.append(Path(fname).name)  # e.g. 12345@N01_9876.jpg
    return names


def write_colmap(cameras, points, image_names, out_dir: Path, images_dir: Path):
    sparse_dir = out_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # cameras.txt — 每个图像单独一个 SIMPLE_RADIAL 相机
    with open(sparse_dir / "cameras.txt", "w") as f:
        f.write("# Camera list: CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        for i, cam in enumerate(cameras):
            if cam["f"] == 0:
                continue
            # 用占位尺寸 1024x768，nerfstudio 会从 EXIF 或图片读取实际尺寸
            f.write(f"{i+1} SIMPLE_RADIAL 1024 768 {cam['f']} 512 384 {cam['k1']}\n")

    # images.txt
    with open(sparse_dir / "images.txt", "w") as f:
        f.write("# Image list: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        for i, (cam, name) in enumerate(zip(cameras, image_names)):
            if cam["f"] == 0:
                f.write("\n")
                continue
            R = cam["R"]
            # 旋转矩阵 → 四元数
            trace = R[0][0] + R[1][1] + R[2][2]
            if trace > 0:
                s = 0.5 / math.sqrt(trace + 1.0)
                qw = 0.25 / s
                qx = (R[2][1] - R[1][2]) * s
                qy = (R[0][2] - R[2][0]) * s
                qz = (R[1][0] - R[0][1]) * s
            elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
                s = 2.0 * math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2])
                qw = (R[2][1] - R[1][2]) / s
                qx = 0.25 * s
                qy = (R[0][1] + R[1][0]) / s
                qz = (R[0][2] + R[2][0]) / s
            elif R[1][1] > R[2][2]:
                s = 2.0 * math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2])
                qw = (R[0][2] - R[2][0]) / s
                qx = (R[0][1] + R[1][0]) / s
                qy = 0.25 * s
                qz = (R[1][2] + R[2][1]) / s
            else:
                s = 2.0 * math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1])
                qw = (R[1][0] - R[0][1]) / s
                qx = (R[0][2] + R[2][0]) / s
                qy = (R[1][2] + R[2][1]) / s
                qz = 0.25 * s
            tx, ty, tz = cam["t"]
            f.write(f"{i+1} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {i+1} {name}\n")
            f.write("\n")  # 空行（无 2D 点观测列表）

    # points3D.txt
    with open(sparse_dir / "points3D.txt", "w") as f:
        f.write("# 3D point list: POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        for i, pt in enumerate(points):
            x, y, z = pt["xyz"]
            r, g, b = pt["rgb"]
            track = " ".join(f"{v[0]+1} {v[1]}" for v in pt["views"])
            f.write(f"{i+1} {x} {y} {z} {r} {g} {b} 1.0 {track}\n")

    # images 软链接
    link = out_dir / "images"
    if not link.exists():
        link.symlink_to(images_dir.resolve())

    print(f"COLMAP sparse 模型已写入: {sparse_dir}")
    print(f"  相机数: {len([c for c in cameras if c['f'] != 0])}")
    print(f"  3D 点数: {len(points)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--list", required=True)
    parser.add_argument("--images", required=True, help="图片目录")
    parser.add_argument("--out", required=True, help="COLMAP 输出目录")
    args = parser.parse_args()

    cameras, points = parse_bundle(Path(args.bundle))
    image_names = parse_list(Path(args.list))
    write_colmap(cameras, points, image_names, Path(args.out), Path(args.images))


if __name__ == "__main__":
    main()
