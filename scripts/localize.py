"""
基于 Rome16K 的图像定位（Image Localization）

流程:
  1. 解析 bundle.db.out，建立 3D 点 → 描述子索引（FAISS IVF-PQ）
  2. 读取查询图 SIFT 特征
  3. 近似最近邻搜索，得到 2D-3D 对应关系
  4. RANSAC + EPnP 估计相机位姿

用法:
  pip install faiss-cpu opencv-python numpy tqdm
  python scripts/localize.py \
    --bundle  Rome16K/bundle/bundle.db.out \
    --db-list Rome16K/list.db.txt \
    --db-keys Rome16K/db \
    --query-keys Rome16K/query \
    --query-list Rome16K/list.query.txt \
    --out results/

参考:
  Li et al., "Location Recognition using Prioritized Feature Matching", ECCV 2010
"""

import argparse
import gzip
import math
import struct
import time
from pathlib import Path

import cv2
import faiss
import numpy as np
from tqdm import tqdm


# ─── 解析 SIFT key 文件 ────────────────────────────────────────────────────

def load_key(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """返回 (keypoints [N,4], descriptors [N,128] float32)"""
    with gzip.open(path, "rt") as f:
        n, dim = map(int, f.readline().split())
        kpts, descs = [], []
        for _ in range(n):
            y, x, scale, ori = map(float, f.readline().split())
            kpts.append([x, y, scale, ori])
            desc = []
            while len(desc) < dim:
                desc.extend(map(int, f.readline().split()))
            descs.append(desc[:dim])
    return np.array(kpts, dtype=np.float32), np.array(descs, dtype=np.float32)


# ─── 解析 Bundler .out ─────────────────────────────────────────────────────

def parse_bundle(bundle_path: Path):
    """
    返回:
      cameras: list of dict {f, R[3x3], t[3]}
      points:  list of dict {xyz[3], views: [(cam_idx, key_idx, x, y)]}
    """
    with open(bundle_path) as f:
        lines = f.read().splitlines()

    idx = 0
    while not lines[idx][0].isdigit():
        idx += 1
    n_cams, n_pts = map(int, lines[idx].split()); idx += 1

    cameras = []
    for _ in range(n_cams):
        f_k1_k2 = list(map(float, lines[idx].split())); idx += 1
        R = [list(map(float, lines[idx + r].split())) for r in range(3)]; idx += 3
        t = list(map(float, lines[idx].split())); idx += 1
        cameras.append({"f": f_k1_k2[0], "R": np.array(R), "t": np.array(t)})

    points = []
    for _ in range(n_pts):
        xyz = list(map(float, lines[idx].split())); idx += 1
        idx += 1  # rgb
        parts = lines[idx].split(); idx += 1
        nv = int(parts[0])
        views = []
        for v in range(nv):
            ci = int(parts[1 + v * 4])
            ki = int(parts[2 + v * 4])
            px = float(parts[3 + v * 4])
            py = float(parts[4 + v * 4])
            views.append((ci, ki, px, py))
        points.append({"xyz": np.array(xyz, dtype=np.float32), "views": views})

    return cameras, points


# ─── 构建 FAISS 索引 ───────────────────────────────────────────────────────

def build_index(points, db_keys_dir: Path, db_names: list[str], max_pts: int = None):
    """
    从 3D 点的观测图中加载 SIFT 描述子，构建 FAISS IVF-PQ 索引。

    返回:
      index: faiss.Index
      pt_ids: np.ndarray [M] — 每条描述子对应的 3D 点 ID
      pt_xyz: np.ndarray [M,3] — 对应 3D 坐标
    """
    print("加载数据库 SIFT 描述子（按 3D 点组织）...")
    # 为每张 db 图建立 key_idx → descriptor 的懒加载缓存
    db_descs_cache = {}

    all_descs, all_xyz, all_ptids = [], [], []
    pts = points if max_pts is None else points[:max_pts]

    for pid, pt in enumerate(tqdm(pts, desc="构建索引")):
        for (cam_idx, key_idx, _, _) in pt["views"][:1]:  # 每个 3D 点取一个代表视角
            if cam_idx not in db_descs_cache:
                name = Path(db_names[cam_idx]).stem  # e.g. 12345@N01_9876
                key_path = db_keys_dir / f"{name}.key.gz"
                if not key_path.exists():
                    db_descs_cache[cam_idx] = None
                    break
                _, descs = load_key(key_path)
                db_descs_cache[cam_idx] = descs
            descs = db_descs_cache.get(cam_idx)
            if descs is None or key_idx >= len(descs):
                break
            all_descs.append(descs[key_idx])
            all_xyz.append(pt["xyz"])
            all_ptids.append(pid)
            break

    if not all_descs:
        raise RuntimeError("未能加载任何描述子，请检查 db/ 目录和 bundle 文件是否匹配")

    descs = np.stack(all_descs).astype(np.float32)
    xyz   = np.stack(all_xyz).astype(np.float32)
    ptids = np.array(all_ptids, dtype=np.int32)

    print(f"  有效 3D 点描述子: {len(descs):,}")

    # IVF-PQ 索引：nlist=nprobe 可权衡速度/精度
    dim = 128
    nlist = min(4096, len(descs) // 40)
    m = 32  # PQ 子空间数
    index = faiss.IndexIVFPQ(faiss.IndexFlatL2(dim), dim, nlist, m, 8)
    index.train(descs)
    index.add(descs)
    index.nprobe = 64  # 搜索 64 个 Voronoi 单元

    return index, ptids, xyz


# ─── 单张查询定位 ──────────────────────────────────────────────────────────

def localize_one(query_key: Path, index, ptids, pt_xyz, cameras, k: int = 5):
    """
    返回 (success, R_est[3x3], t_est[3]) 或 (False, None, None)
    """
    kpts, descs = load_key(query_key)
    if len(descs) == 0:
        return False, None, None

    # 2D-3D 匹配：FAISS ANN
    D, I = index.search(descs, k)

    pts2d, pts3d = [], []
    for qi in range(len(descs)):
        for j in range(k):
            if I[qi, j] < 0:
                continue
            pts2d.append(kpts[qi, :2])
            pts3d.append(pt_xyz[ptids[I[qi, j]]])
            break  # 每个查询特征只取最近邻

    if len(pts2d) < 6:
        return False, None, None

    pts2d = np.array(pts2d, dtype=np.float64)
    pts3d = np.array(pts3d, dtype=np.float64)

    # EPnP + RANSAC（OpenCV）
    # 内参未知时用单位焦距近似；如 list.query.txt 有焦距则可传入
    f_approx = max(kpts[:, 0].max(), kpts[:, 1].max())
    K = np.array([[f_approx, 0, kpts[:, 0].mean()],
                  [0, f_approx, kpts[:, 1].mean()],
                  [0, 0, 1]], dtype=np.float64)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d, pts2d, K, None,
        iterationsCount=1000,
        reprojectionError=8.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_EPNP,
    )

    if not ok or inliers is None or len(inliers) < 6:
        return False, None, None

    R, _ = cv2.Rodrigues(rvec)
    return True, R, tvec.ravel()


# ─── 主流程 ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",      default="Rome16K/bundle/bundle.db.out")
    parser.add_argument("--db-list",     default="Rome16K/list.db.txt")
    parser.add_argument("--db-keys",     default="Rome16K/db")
    parser.add_argument("--query-keys",  default="Rome16K/query")
    parser.add_argument("--query-list",  default="Rome16K/list.query.txt")
    parser.add_argument("--out",         default="results")
    parser.add_argument("--max-pts",     type=int, default=None, help="限制索引 3D 点数（调试用）")
    parser.add_argument("--max-query",   type=int, default=None, help="限制查询数量")
    args = parser.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # 读取 db 图像名列表
    db_names = [l.split()[0] for l in Path(args.db_list).read_text().splitlines()]

    # 读取查询列表
    query_lines = Path(args.query_list).read_text().splitlines()
    if args.max_query:
        query_lines = query_lines[:args.max_query]

    print(f"数据库图像: {len(db_names):,}  查询图像: {len(query_lines):,}")

    # 解析 Bundle
    print("解析 Bundle 文件...")
    t0 = time.time()
    cameras, points = parse_bundle(Path(args.bundle))
    print(f"  相机: {len(cameras):,}  3D 点: {len(points):,}  ({time.time()-t0:.1f}s)")

    # 构建 FAISS 索引
    index, ptids, pt_xyz = build_index(
        points, Path(args.db_keys), db_names, args.max_pts
    )

    # 定位
    success, total = 0, 0
    results = []
    poses = {}  # name -> {"R": ..., "t": ..., "center": ...}
    print("\n开始定位查询图像...")
    for line in tqdm(query_lines):
        name = Path(line.split()[0]).stem
        key_path = Path(args.query_keys) / f"{name}.key.gz"
        if not key_path.exists():
            continue
        total += 1
        ok, R, t = localize_one(key_path, index, ptids, pt_xyz, cameras)
        if ok:
            success += 1
            results.append(f"{name} SUCCESS")
            # 相机中心 = -R^T t
            center = (-R.T @ t).tolist()
            poses[name] = {"success": True, "center": center,
                           "R": R.tolist(), "t": t.tolist()}
        else:
            results.append(f"{name} FAIL")
            poses[name] = {"success": False}

    # 输出结果
    import json
    rate = success / total * 100 if total > 0 else 0
    print(f"\n定位成功率: {success}/{total} = {rate:.1f}%")
    (out_dir / "localization_results.txt").write_text("\n".join(results))
    (out_dir / "poses.json").write_text(json.dumps(poses, indent=2))
    print(f"结果已保存: {out_dir}/localization_results.txt")


if __name__ == "__main__":
    main()
