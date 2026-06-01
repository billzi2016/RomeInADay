"""
从 Flickr 下载 Rome16K 数据集的图片。

用法:
  python scripts/download_images.py \
    --list Rome16K/bundle/components/bundle.0.0.0.0.txt \
    --out  Rome16K/images \
    --api-key YOUR_FLICKR_API_KEY \
    --api-secret YOUR_FLICKR_API_SECRET

Flickr API Key 免费申请: https://www.flickr.com/services/apps/create/apply/
"""

import argparse
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


def parse_list(list_file: Path) -> list[tuple[str, str]]:
    """解析 bundle .txt 列表，返回 [(user_id, photo_id), ...]"""
    results = []
    for line in list_file.read_text().splitlines():
        fname = line.split()[0]  # e.g. images/12345@N01_9876543210.jpg
        stem = Path(fname).stem   # 12345@N01_9876543210
        match = re.match(r"(.+)_(\d+)$", stem)
        if match:
            results.append((match.group(1), match.group(2)))
    return results


def get_photo_url(photo_id: str, api_key: str, size: str = "b") -> str | None:
    """
    用 Flickr API 获取图片直链。
    size: 'b'=1024px, 'c'=800px, 'z'=640px, 'o'=original
    """
    url = "https://api.flickr.com/services/rest/"
    params = {
        "method": "flickr.photos.getSizes",
        "api_key": api_key,
        "photo_id": photo_id,
        "format": "json",
        "nojsoncallback": 1,
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        if data.get("stat") != "ok":
            return None
        sizes = {s["label"]: s["source"] for s in data["sizes"]["size"]}
        # 优先取 Large，回退到 Medium
        for label in ["Large", "Large 1600", "Medium 640", "Medium"]:
            if label in sizes:
                return sizes[label]
    except Exception:
        pass
    return None


def download_one(args):
    user_id, photo_id, out_dir, api_key = args
    dest = out_dir / f"{user_id}_{photo_id}.jpg"
    if dest.exists():
        return photo_id, "skipped"
    img_url = get_photo_url(photo_id, api_key)
    if not img_url:
        return photo_id, "no_url"
    try:
        r = requests.get(img_url, timeout=30)
        if r.status_code == 200:
            dest.write_bytes(r.content)
            return photo_id, "ok"
        return photo_id, f"http_{r.status_code}"
    except Exception as e:
        return photo_id, f"error_{e}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", required=True, help="bundle .txt 图像列表路径")
    parser.add_argument("--out", required=True, help="图片保存目录")
    parser.add_argument("--api-key", required=True, help="Flickr API Key")
    parser.add_argument("--api-secret", default="", help="Flickr API Secret（可选）")
    parser.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    args = parser.parse_args()

    list_file = Path(args.list)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    photos = parse_list(list_file)
    print(f"共 {len(photos)} 张图片")

    tasks = [(u, p, out_dir, args.api_key) for u, p in photos]
    ok = skipped = failed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_one, t): t for t in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            photo_id, status = future.result()
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                print(f"  [{i}/{len(tasks)}] {photo_id}: {status}")
            if i % 20 == 0:
                print(f"  进度 {i}/{len(tasks)} — 成功 {ok} 跳过 {skipped} 失败 {failed}")
            time.sleep(0.05)  # 避免触发 Flickr 频率限制

    print(f"\n完成: 成功 {ok} / 跳过 {skipped} / 失败 {failed}")


if __name__ == "__main__":
    main()
