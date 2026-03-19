#!/usr/bin/env python3
"""
Pico EgoData → LeRobot v2.1 一键处理流水线

用法:
  python run_pipeline.py /home/ljx/projects/pico_egadata_pipline/example/inputs/2026-03-18-16-55-57-PA9410MGK8110108G /home/ljx/projects/pico_egadata_pipline/example/outputs --skip-idle --mode hand
  python run_pipeline.py /path/to/raw_data /path/to/lerobot_output --skip-idle --mode hand
  python run_pipeline.py /path/to/raw_data /path/to/lerobot_output --start-from 3

流水线步骤:
  1. tracking TXT → HDF5  &  视频去畸变  (可并行)
  2. 按标注切分 → episode 视频 + 动作 H5
  3. H5 → Parquet + tasks.jsonl
  4. 整理为 LeRobot data/ & videos/  (可并行)
  5. 生成 LeRobot meta/
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"

STEPS = {
    1: "Tracking→HDF5 & 视频去畸变",
    2: "按标注切分 episodes",
    3: "H5→Parquet",
    4: "整理 LeRobot data/ & videos/",
    5: "生成 LeRobot meta/",
}


def _run(cmd: list[str], step_label: str) -> None:
    """运行子进程，失败时终止流水线。"""
    print(f"\n{'─'*60}")
    print(f"  ▶ {step_label}")
    print(f"  $ {' '.join(cmd)}")
    print(f"{'─'*60}\n")
    t0 = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n✗ 步骤失败 (exit {result.returncode}): {step_label}", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"\n✓ {step_label}  ({elapsed:.1f}s)")


def _run_parallel(tasks: list[tuple[list[str], str]]) -> None:
    """并行运行多个子进程，任一失败则终止。"""
    procs: list[tuple[subprocess.Popen, str, float]] = []
    for cmd, label in tasks:
        print(f"\n{'─'*60}")
        print(f"  ▶ {label}")
        print(f"  $ {' '.join(cmd)}")
        print(f"{'─'*60}\n")
        proc = subprocess.Popen(cmd)
        procs.append((proc, label, time.time()))

    for proc, label, t0 in procs:
        rc = proc.wait()
        elapsed = time.time() - t0
        if rc != 0:
            print(f"\n✗ 步骤失败 (exit {rc}): {label}", file=sys.stderr)
            for p, _, _ in procs:
                if p.poll() is None:
                    p.terminate()
            sys.exit(rc)
        print(f"\n✓ {label}  ({elapsed:.1f}s)")


def step1(data_dir: Path, py: str) -> None:
    """1a: trackingData → HDF5  |  1b: 视频去畸变  (并行)"""
    _run_parallel([
        (
            [py, str(SCRIPTS_DIR / "01_trackingdata_to_hdf5.py"), str(data_dir)],
            "Step 1a: TrackingData → HDF5",
        ),
        (
            [py, str(SCRIPTS_DIR / "01_video_undistort.py"), str(data_dir)],
            "Step 1b: 视频去畸变",
        ),
    ])


def step2(data_dir: Path, segments_dir: Path, py: str, *, skip_idle: bool, skip_inspect: bool) -> None:
    """2: 按标注切分 episodes"""
    cmd = [py, str(SCRIPTS_DIR / "02_video_hdf5_segment.py"), str(data_dir), str(segments_dir)]
    if skip_idle:
        cmd.append("--skip-idle")
    if skip_inspect:
        cmd.append("--skip-inspect")
    _run(cmd, "Step 2: 按标注切分 episodes")


def step3(data_dir: Path, segments_dir: Path, py: str, *, mode: str, force_fps: float | None = None) -> None:
    """3: H5 → Parquet"""
    cmd = [py, str(SCRIPTS_DIR / "03_hdf5_to_parquet.py"), str(data_dir), str(segments_dir),
           "--mode", mode]
    if force_fps is not None:
        cmd += ["--force-fps", str(force_fps)]
    _run(cmd, "Step 3: H5 → Parquet")


def step4(segments_dir: Path, output_dir: Path, py: str, *, video_key: str) -> None:
    """4a: data generate  |  4b: video generate  (并行)"""
    parquets_dir = segments_dir / "action_parquets"
    video_dir = segments_dir / "video"
    _run_parallel([
        (
            [py, str(SCRIPTS_DIR / "04_lerobot_data_generate.py"),
             str(parquets_dir), str(output_dir)],
            "Step 4a: 整理 LeRobot data/",
        ),
        (
            [py, str(SCRIPTS_DIR / "04_lerobot_video_generate.py"),
             str(video_dir), str(output_dir), "--video-key", video_key],
            "Step 4b: 整理 LeRobot videos/",
        ),
    ])


def step5(
    segments_dir: Path,
    output_dir: Path,
    py: str,
    *,
    robot_type: str,
    fps: int,
    video_codec: str,
    video_pix_fmt: str,
) -> None:
    """5: 生成 LeRobot meta/"""
    tasks_file = segments_dir / "action_parquets" / "tasks.jsonl"
    cmd = [
        py, str(SCRIPTS_DIR / "04_lerobot_meta_generate.py"),
        str(output_dir),
        "--tasks-file", str(tasks_file),
        "--robot-type", robot_type,
        "--fps", str(fps),
        "--video-codec", video_codec,
        "--video-pix-fmt", video_pix_fmt,
    ]
    _run(cmd, "Step 5: 生成 LeRobot meta/")


def main():
    parser = argparse.ArgumentParser(
        description="Pico EgoData → LeRobot v2.1 一键处理流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s /data/session_001 /output/lerobot_dataset
  %(prog)s /data/session_001 /output/lerobot_dataset --skip-idle --mode hand
  %(prog)s /data/session_001 /output/lerobot_dataset --start-from 3
        """,
    )
    parser.add_argument("data_dir", type=str, help="原始数据采集目录 (含 CameraRecord*.mp4, trackingData_*.txt 等)")
    parser.add_argument("output_dir", type=str, help="LeRobot 数据集输出目录")

    g_seg = parser.add_argument_group("Step 2 切分选项")
    g_seg.add_argument("--skip-idle", action="store_true", help="跳过 Idle 类型片段")
    g_seg.add_argument("--skip-inspect", action="store_true", help="跳过 Inspect 类型片段")

    g_parquet = parser.add_argument_group("Step 3 Parquet 选项")
    g_parquet.add_argument("--mode", choices=["hand", "gripper"], default="gripper",
                           help="训练数据模式 (默认: gripper)")
    g_parquet.add_argument("--force-fps", type=float, default=None,
                           help="强制将时间戳替换为均匀 N fps 间隔 (如 30)")

    g_lerobot = parser.add_argument_group("Step 4-5 LeRobot 选项")
    g_lerobot.add_argument("--video-key", default="observation.images.cam_high",
                           help="LeRobot 视频特征名 (默认: observation.images.cam_high)")
    g_lerobot.add_argument("--robot-type", default="pico_ego", help="机器人类型 (默认: pico_ego)")
    g_lerobot.add_argument("--fps", type=int, default=30, help="数据集帧率 (默认: 30)")
    g_lerobot.add_argument("--video-codec", default="av1", help="视频编码 (默认: av1)")
    g_lerobot.add_argument("--video-pix-fmt", default="yuv420p", help="视频像素格式 (默认: yuv420p)")

    g_ctrl = parser.add_argument_group("流程控制")
    g_ctrl.add_argument("--start-from", type=int, choices=[1, 2, 3, 4, 5], default=1,
                        help="从第 N 步开始执行 (跳过之前的步骤，用于断点续跑)")
    g_ctrl.add_argument("--stop-after", type=int, choices=[1, 2, 3, 4, 5], default=5,
                        help="执行到第 N 步后停止")
    g_ctrl.add_argument("--debug", action="store_true",
                        help="保留 _segments 中间产物目录 (默认流水线结束后删除)")
    g_ctrl.add_argument("--python", default=sys.executable,
                        help=f"Python 解释器路径 (默认: {sys.executable})")

    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    segments_dir = output_dir / "_segments"
    py = args.python

    if not data_dir.is_dir():
        print(f"错误: 输入目录不存在: {data_dir}", file=sys.stderr)
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = args.start_from
    stop = args.stop_after

    print("=" * 60)
    print("  Pico EgoData → LeRobot v2.1 Pipeline")
    print("=" * 60)
    print(f"  输入目录:  {data_dir}")
    print(f"  输出目录:  {output_dir}")
    print(f"  中间产物:  {segments_dir}")
    print(f"  执行范围:  Step {start} → Step {stop}")
    print(f"  模式:      {args.mode}")
    print(f"  Python:    {py}")
    print("=" * 60)

    total_t0 = time.time()

    if start <= 1 <= stop:
        step1(data_dir, py)

    if start <= 2 <= stop:
        step2(data_dir, segments_dir, py, skip_idle=args.skip_idle, skip_inspect=args.skip_inspect)

    if start <= 3 <= stop:
        step3(data_dir, segments_dir, py, mode=args.mode, force_fps=args.force_fps)

    if start <= 4 <= stop:
        step4(segments_dir, output_dir, py, video_key=args.video_key)

    if start <= 5 <= stop:
        step5(
            segments_dir, output_dir, py,
            robot_type=args.robot_type,
            fps=args.fps,
            video_codec=args.video_codec,
            video_pix_fmt=args.video_pix_fmt,
        )

    if not args.debug and segments_dir.is_dir():
        import shutil
        shutil.rmtree(segments_dir)
        print(f"\n  已清理中间产物: {segments_dir}")

    total_elapsed = time.time() - total_t0
    print(f"\n{'='*60}")
    print(f"  ✓ 流水线完成!  总耗时: {total_elapsed:.1f}s")
    print(f"  LeRobot 数据集: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
