#!/usr/bin/env python3
"""
修正 Pico tracking data 的时间戳偏移。

Pico 追踪管线存在约 140ms 延迟，本脚本将所有 tracking 帧的 timeStampNs
提前指定的偏移量，使时间戳直接反映真实事件时间。

仅修改 tracking 帧（第 2 行起）的 timeStampNs 字段，
第 1 行（camera info）作为时间基准保持不变。
使用正则替换以保留原始 JSON 中其他字段的精确格式。
"""

import argparse
import json
import re
import sys
from pathlib import Path


def _find_tracking_txt(data_dir: Path) -> Path:
    """在数据目录下查找 trackingData_*.txt 文件。"""
    files = list(data_dir.glob("trackingData_*.txt"))
    if not files:
        print(f"错误: 在 {data_dir} 下未找到 trackingData_*.txt 文件", file=sys.stderr)
        sys.exit(1)
    return files[0]


def correct_tracking_file(input_path: str | Path, output_path: str | Path,
                          time_offset_s: float) -> tuple[int, float, float]:
    """Shift tracking frame timestamps by -offset to compensate pipeline latency.

    Uses regex replacement to preserve the exact JSON formatting of all other
    fields (avoids float precision / scientific notation changes from re-serialization).

    Returns (frame_count, first_relative_time, last_relative_time).
    """
    offset_ns = int(time_offset_s * 1e9)

    with open(input_path, 'r') as f:
        lines = f.readlines()

    if len(lines) < 2:
        raise ValueError(f"Tracking file too short ({len(lines)} lines)")

    cam_info = json.loads(lines[0])
    base_ts = cam_info['timeStampNs']

    ts_pattern = re.compile(r'"timeStampNs"\s*:\s*(\d+)')

    modified_lines = [lines[0]]
    frame_count = 0
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            modified_lines.append(line)
            continue

        match = ts_pattern.search(stripped)
        if match:
            old_ts = int(match.group(1))
            new_ts = old_ts - offset_ns
            new_line = ts_pattern.sub(f'"timeStampNs":{new_ts}', stripped)
            modified_lines.append(new_line + '\n')
            frame_count += 1
        else:
            modified_lines.append(line)

    with open(output_path, 'w') as f:
        f.writelines(modified_lines)

    first_frame_ts = json.loads(modified_lines[1])['timeStampNs']
    last_frame_ts = json.loads(modified_lines[-1].strip())['timeStampNs']
    first_t = (first_frame_ts - base_ts) / 1e9
    last_t = (last_frame_ts - base_ts) / 1e9

    return frame_count, first_t, last_t


def correct(data_dir: str, output: str, time_offset: float = 0.14):
    """Pipeline 入口：查找 tracking 文件并修正时间戳，输出到指定路径。"""
    data_dir = Path(data_dir)
    tracking_path = _find_tracking_txt(data_dir)

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"输入: {tracking_path}")
    print(f"输出: {out_path}")
    print(f"偏移: {time_offset}s ({int(time_offset * 1e9)}ns)")

    frame_count, first_t, last_t = correct_tracking_file(
        tracking_path, out_path, time_offset)

    print(f"修正 {frame_count} 帧, 时间范围: {first_t:.3f}s ~ {last_t:.3f}s")


def main():
    parser = argparse.ArgumentParser(
        description="修正 Pico tracking data 时间戳偏移")
    parser.add_argument("data_dir", type=str,
                        help="采集会话目录（含 trackingData_*.txt）")
    parser.add_argument("-o", "--output", required=True,
                        help="修正后文件的输出路径（必须指定，不修改源文件）")
    parser.add_argument("--time-offset", type=float, default=0.14,
                        help="从时间戳减去的偏移量（秒），默认 0.14s (140ms)")
    args = parser.parse_args()

    correct(args.data_dir, args.output, args.time_offset)


if __name__ == "__main__":
    main()
