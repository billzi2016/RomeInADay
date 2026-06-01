"""
Rome16K Open3D 交互式点云查看器

环境:
  conda activate rome3d   # Python 3.11 + open3d

用法:
  python scripts/open3d_viewer.py          # 显示景点菜单，交互选择
  python scripts/open3d_viewer.py --scene colosseum
  python scripts/open3d_viewer.py --scene trevi
  python scripts/open3d_viewer.py --scene all

操作（窗口内）:
  左键拖拽   旋转      右键拖拽   平移
  滚轮       缩放      R          重置视角
  +  /  -   点大小    Q / ESC    退出
"""

import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from tqdm import tqdm


# ─── 已知景点名称（通过 Flickr 照片 ID 确认）────────────────────────────────
KNOWN_SCENES = {
    "4.4": "Colosseum (斗兽场)",
    "4.0": "Trevi Fountain (特莱维喷泉)",
    "9.0": "St. Peter's Basilica (圣彼得大教堂)",
    "5.2": "Component 5.2",
    "4.2": "Component 4.2",
    "6.0": "Component 6.0",
    "0.2": "Component 0.2",
    "5.0": "Component 5.0",
}

SCENE_ALIASES = {
    "colosseum":  "4.4",
    "trevi":      "4.0",
    "vatican":    "9.0",
    "peter":      "9.0",
}

# 经验值：解析速度约 200k 点/秒
PARSE_SPEED_PTS_PER_SEC = 200_000


# ─── 扫描所有 components ─────────────────────────────────────────────────────

def scan_components(components_dir: Path) -> list[dict]:
    """
    扫描 bundle/components/ 目录，读取每个 component 的相机数和 3D 点数。
    返回按 3D 点数降序排列的列表。
    """
    all_files = sorted(components_dir.glob("bundle.*.out"))
    results = []
    for out_file in tqdm(all_files, desc="扫描 components", unit="file"):
        stem = out_file.stem  # e.g. bundle.4.4.0.0
        parts = stem.split(".")
        comp_id = f"{parts[1]}.{parts[2]}"  # e.g. "4.4"

        # 只读文件头两行，快速获取 n_cams, n_pts
        try:
            with open(out_file) as f:
                line = f.readline()
                while not line[0].isdigit():
                    line = f.readline()
                n_cams, n_pts = map(int, line.split())
        except Exception:
            continue

        name = KNOWN_SCENES.get(comp_id, f"Component {comp_id}")
        eta_sec = max(1, int(n_pts / PARSE_SPEED_PTS_PER_SEC))
        results.append({
            "id":      comp_id,
            "name":    name,
            "path":    out_file,
            "n_cams":  n_cams,
            "n_pts":   n_pts,
            "eta_sec": eta_sec,
        })

    results.sort(key=lambda x: x["n_pts"], reverse=True)
    return results


def print_menu(scenes: list[dict], full_bundle_info: dict):
    print()
    print("━" * 68)
    print("  Rome16K — 可用景点")
    print("━" * 68)
    print(f"  {'#':<4} {'景点':<36} {'相机':>6} {'3D点':>10}  ETA")
    print("─" * 68)

    print(f"  {'0':<4} {'[ALL] 全量合并（所有景点）':<36} "
          f"{full_bundle_info['n_cams']:>6,} "
          f"{full_bundle_info['n_pts']:>10,}  "
          f"~{full_bundle_info['eta_sec']}s")
    print("─" * 68)

    for i, s in enumerate(scenes, 1):
        print(f"  {i:<4} {s['name']:<36} {s['n_cams']:>6,} {s['n_pts']:>10,}  ~{s['eta_sec']}s")

    print("━" * 68)
    print()


# ─── Bundle 解析（带进度条 + ETA）───────────────────────────────────────────

def parse_bundle(bundle_path: Path) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    with open(bundle_path) as f:
        lines = f.readlines()
    t_read = time.time() - t0

    idx = 0
    while not lines[idx][0].isdigit():
        idx += 1
    n_cams, n_pts = map(int, lines[idx].split()); idx += 1
    print(f"  文件读取 {t_read:.1f}s  |  相机 {n_cams:,}  |  3D点 {n_pts:,}")

    idx += n_cams * 5  # 跳过相机块

    xyz = np.empty((n_pts, 3), dtype=np.float32)
    rgb = np.empty((n_pts, 3), dtype=np.uint8)

    with tqdm(total=n_pts, desc="  解析 3D 点", unit="pts", unit_scale=True,
              bar_format="{l_bar}{bar:30}{r_bar}") as pbar:
        for i in range(n_pts):
            xyz[i] = lines[idx].split();     idx += 1
            rgb[i] = lines[idx].split()[:3]; idx += 1
            idx += 1  # views 行
            pbar.update(1)

    print(f"  总用时 {time.time()-t0:.1f}s")
    return xyz, rgb


# ─── 去离群点 ─────────────────────────────────────────────────────────────────

def remove_outliers(xyz, rgb, percentile=98):
    lo = np.percentile(xyz, 100 - percentile, axis=0)
    hi = np.percentile(xyz,       percentile, axis=0)
    mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    print(f"  去离群：移除 {(~mask).sum():,} 个  剩余 {mask.sum():,} 个")
    return xyz[mask], rgb[mask]


# ─── Open3D 查看器 ────────────────────────────────────────────────────────────

def view(xyz, rgb, title: str, point_size: float = 1.5):
    print(f"\n构建点云对象 ({len(xyz):,} 点)...")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)

    print(f"打开窗口：{title}")
    print("  左键=旋转  右键=平移  滚轮=缩放  R=重置  +/-=点大小  Q=退出\n")

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"Rome16K — {title}", width=1440, height=900)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = point_size
    opt.light_on = False

    def inc_pt(vis):
        o = vis.get_render_option(); o.point_size = min(o.point_size + 0.5, 10.0); return False
    def dec_pt(vis):
        o = vis.get_render_option(); o.point_size = max(o.point_size - 0.5, 0.5); return False

    vis.register_key_callback(ord("+"), inc_pt)
    vis.register_key_callback(ord("-"), dec_pt)
    vis.run()
    vis.destroy_window()


# ─── 主程序 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Rome16K Open3D 点云查看器")
    parser.add_argument("--scene", default=None,
        help="场景名称或编号：colosseum / trevi / vatican / all / 1-N（菜单序号）")
    parser.add_argument("--data-dir", default="Rome16K",
        help="Rome16K 数据目录（默认 Rome16K/）")
    parser.add_argument("--point-size", type=float, default=1.5)
    parser.add_argument("--no-outlier-removal", action="store_true")
    args = parser.parse_args()

    data_dir       = Path(args.data_dir)
    components_dir = data_dir / "bundle" / "components"
    full_bundle    = data_dir / "bundle" / "bundle.db.out"

    # 扫描所有 components
    scenes = scan_components(components_dir)

    # 全量 bundle 信息（只读头部）
    with open(full_bundle) as f:
        line = f.readline()
        while not line[0].isdigit():
            line = f.readline()
        fn_cams, fn_pts = map(int, line.split())
    full_info = {
        "n_cams":  fn_cams,
        "n_pts":   fn_pts,
        "eta_sec": max(1, int(fn_pts / PARSE_SPEED_PTS_PER_SEC)),
        "path":    full_bundle,
        "name":    "All scenes",
    }

    # 解析 --scene 参数
    chosen = None
    if args.scene is None:
        # 显示菜单，交互选择
        print_menu(scenes, full_info)
        while chosen is None:
            raw = input("输入编号（0=全量，1-N=具体景点）: ").strip()
            if raw == "0":
                chosen = full_info
            elif raw.isdigit() and 1 <= int(raw) <= len(scenes):
                chosen = scenes[int(raw) - 1]
            else:
                print("请输入有效编号")
    else:
        key = args.scene.lower()
        if key == "all":
            chosen = full_info
        elif key in SCENE_ALIASES:
            comp_id = SCENE_ALIASES[key]
            chosen = next((s for s in scenes if s["id"] == comp_id), None)
        elif key.isdigit() and 1 <= int(key) <= len(scenes):
            chosen = scenes[int(key) - 1]
        if chosen is None:
            print(f"未找到场景 '{args.scene}'，显示菜单：")
            print_menu(scenes, full_info)
            return

    print(f"\n加载：{chosen['name']}")
    print(f"预计解析时间：~{chosen['eta_sec']}s\n")

    xyz, rgb = parse_bundle(chosen["path"])

    if not args.no_outlier_removal:
        xyz, rgb = remove_outliers(xyz, rgb)

    view(xyz, rgb, chosen["name"], args.point_size)


if __name__ == "__main__":
    main()
