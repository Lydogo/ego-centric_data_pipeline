#!/usr/bin/env python3
"""
将 processed/segments/action_parquets/ 中的 episode parquet 文件
整理为 LeRobot v2.1 数据集目录结构。

输入目录中的 parquet 文件命名约定: episode_{N}.parquet (N 为连续编号)
输出路径: <output_dir>/data/chunk-{chunk:03d}/episode_{idx:06d}.parquet
每 1000 个 episode 为一个 chunk (chunk-000, chunk-001, ...)

运行方式:
    python lerobot_data_generate.py <input_dir> <output_dir>

示例:
    python lerobot_data_generate.py \\
        example/processed/segments/action_parquets \\
        output
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

CHUNKS_SIZE = 1000


def collect_parquets(input_dir: Path) -> list[tuple[int, Path]]:
    """扫描目录下的 episode_*.parquet 文件，按 episode 编号排序返回。"""
    pattern = re.compile(r"episode_(\d+)\.parquet$")
    parquets: list[tuple[int, Path]] = []

    for f in input_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            parquets.append((int(m.group(1)), f))

    parquets.sort(key=lambda x: x[0])
    return parquets


def main():
    parser = argparse.ArgumentParser(
        description="将 action_parquets 整理为 LeRobot v2.1 数据目录格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="chunk 大小固定为 1000，超过 1000 个 episode 自动分 chunk。",
    )
    parser.add_argument("input_dir", type=str, help="源 parquet 目录 (如 processed/segments/action_parquets)")
    parser.add_argument("output_dir", type=str, help="LeRobot 数据集根目录 (如 output)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        print(f"错误: 输入目录不存在: {input_dir}", file=sys.stderr)
        sys.exit(1)

    parquets = collect_parquets(input_dir)
    if not parquets:
        print(f"错误: 在 {input_dir} 下未找到 episode_*.parquet 文件", file=sys.stderr)
        sys.exit(1)

    data_dir = output_dir / "data"
    if data_dir.is_dir():
        shutil.rmtree(data_dir)

    print(f"找到 {len(parquets)} 个 parquet 文件")

    for new_idx, (orig_idx, src_path) in enumerate(parquets):
        chunk_idx = new_idx // CHUNKS_SIZE
        chunk_dir = output_dir / "data" / f"chunk-{chunk_idx:03d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        dst_path = chunk_dir / f"episode_{new_idx:06d}.parquet"
        shutil.copy2(src_path, dst_path)

        if new_idx % 200 == 0 or new_idx == len(parquets) - 1:
            print(f"  [{new_idx:>6d}] {src_path.name} -> {dst_path.relative_to(output_dir)}")

    total_chunks = (len(parquets) - 1) // CHUNKS_SIZE + 1
    print(f"\n完成: {len(parquets)} episodes -> {total_chunks} chunk(s)")
    print(f"输出目录: {output_dir / 'data'}")


if __name__ == "__main__":
    main()
