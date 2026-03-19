#!/usr/bin/env python3
"""
将 processed/segments/video/ 中切分好的视频文件
整理为 LeRobot v2.1 数据集目录结构。

输入目录中的视频文件命名约定: episode_{seg_id}.mp4
输出路径: <output_dir>/videos/chunk-{chunk:03d}/{video_key}/episode_{idx:06d}.mp4
每 1000 个 episode 为一个 chunk (chunk-000, chunk-001, ...)

视频文件的排序方式与 hdf5_to_parquet.py 对 h5 文件的排序方式一致
（Python sorted() 字符串排序），以保证 episode_index 与 parquet 数据一一对应。

运行方式:
    python lerobot_video_generate.py <input_dir> <output_dir>

示例:
    python lerobot_video_generate.py \\
        example/processed/segments/video \\
        output

    # 自定义视频特征名
    python lerobot_video_generate.py \\
        example/processed/segments/video \\
        output \\
        --video-key observation.images.cam_front
"""

import argparse
import shutil
import sys
from pathlib import Path

CHUNKS_SIZE = 1000


def collect_videos(input_dir: Path) -> list[Path]:
    """扫描目录下的 .mp4 文件，按 episode 编号数值排序返回。"""
    import re
    pattern = re.compile(r"episode_(\d+)\.mp4$")
    videos: list[tuple[int, Path]] = []
    for f in input_dir.iterdir():
        m = pattern.match(f.name)
        if m and f.is_file():
            videos.append((int(m.group(1)), f))
    videos.sort(key=lambda x: x[0])
    return [p for _, p in videos]


def main():
    parser = argparse.ArgumentParser(
        description="将切分好的视频整理为 LeRobot v2.1 视频目录格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="chunk 大小固定为 1000，超过 1000 个 episode 自动分 chunk。",
    )
    parser.add_argument("input_dir", type=str, help="源视频目录 (如 processed/segments/video)")
    parser.add_argument("output_dir", type=str, help="LeRobot 数据集根目录 (如 output)")
    parser.add_argument(
        "--video-key",
        type=str,
        default="observation.images.cam_high",
        help="视频特征名 (默认: observation.images.cam_high)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    video_key = args.video_key

    if not input_dir.is_dir():
        print(f"错误: 输入目录不存在: {input_dir}", file=sys.stderr)
        sys.exit(1)

    videos = collect_videos(input_dir)
    if not videos:
        print(f"错误: 在 {input_dir} 下未找到 .mp4 文件", file=sys.stderr)
        sys.exit(1)

    videos_out_dir = output_dir / "videos"
    if videos_out_dir.is_dir():
        shutil.rmtree(videos_out_dir)

    print(f"找到 {len(videos)} 个视频文件")
    print(f"视频特征名: {video_key}")

    for ep_idx, src_path in enumerate(videos):
        chunk_idx = ep_idx // CHUNKS_SIZE
        dst_dir = output_dir / "videos" / f"chunk-{chunk_idx:03d}" / video_key
        dst_dir.mkdir(parents=True, exist_ok=True)

        dst_path = dst_dir / f"episode_{ep_idx:06d}.mp4"
        shutil.copy2(src_path, dst_path)

        if ep_idx % 200 == 0 or ep_idx == len(videos) - 1:
            print(f"  [{ep_idx:>6d}] {src_path.name} -> {dst_path.relative_to(output_dir)}")

    total_chunks = (len(videos) - 1) // CHUNKS_SIZE + 1
    print(f"\n完成: {len(videos)} videos -> {total_chunks} chunk(s)")
    print(f"输出目录: {output_dir / 'videos'}")


if __name__ == "__main__":
    main()
