#!/usr/bin/env python3
"""
Pico EgoData → LeRobot v2.1 一键处理流水线

用法:
  # 单个会话
  python run_pipeline.py /path/to/session_dir /path/to/output --camera-params /path/to/camera_params.json --skip-idle --mode hand

  # 批量处理：自动遍历父目录下的所有子文件夹
  python run_pipeline.py /path/to/parent_dir /path/to/output --camera-params /path/to/camera_params.json --batch --skip-idle --mode hand

  # 批量处理 + 自动合并为一个数据集
  python run_pipeline.py /path/to/parent_dir /path/to/output --camera-params /path/to/camera_params.json --batch --auto-merge --skip-idle --mode hand

  # 断点续跑
  python run_pipeline.py /path/to/raw_data /path/to/output --camera-params /path/to/camera_params.json --start-from 3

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


def step1(data_dir: Path, middle_dir: Path, py: str, *, camera_params: str) -> None:
    """1a: trackingData → HDF5  |  1b: 视频去畸变  (并行)"""
    middle_dir.mkdir(parents=True, exist_ok=True)
    _run_parallel([
        (
            [py, str(SCRIPTS_DIR / "01_trackingdata_to_hdf5.py"), str(data_dir),
             "-o", str(middle_dir)],
            "Step 1a: TrackingData → HDF5",
        ),
        (
            [py, str(SCRIPTS_DIR / "01_video_undistort.py"), str(data_dir),
             "--camera-params", camera_params,
             "-o", str(middle_dir / "Undistorted_CameraRecord.mp4")],
            "Step 1b: 视频去畸变",
        ),
    ])


def step2(data_dir: Path, segments_dir: Path, middle_dir: Path, py: str, *, skip_idle: bool, skip_inspect: bool) -> None:
    """2: 按标注切分 episodes"""
    cmd = [py, str(SCRIPTS_DIR / "02_video_hdf5_segment.py"), str(data_dir), str(segments_dir),
           "--middle-dir", str(middle_dir)]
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


def _is_raw_data_dir(path: Path) -> bool:
    """判断目录是否为原始采集会话目录（包含视频或追踪数据文件）。"""
    indicators = (
        list(path.glob("CameraRecord*.mp4"))
        + list(path.glob("trackingData_*.txt"))
    )
    return len(indicators) > 0


def _discover_session_dirs(parent: Path) -> list[Path]:
    """在父目录下发现所有原始采集会话子目录，按名称排序。"""
    sessions = sorted(
        d for d in parent.iterdir()
        if d.is_dir() and not d.name.startswith(".") and _is_raw_data_dir(d)
    )
    return sessions


def run_single(args, data_dir: Path, output_dir: Path) -> None:
    """对单个采集会话目录执行流水线。"""
    segments_dir = output_dir / "_segments"
    middle_dir = output_dir / "_middle"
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
    print(f"  中间产物:  {middle_dir} / {segments_dir}")
    print(f"  执行范围:  Step {start} → Step {stop}")
    print(f"  模式:      {args.mode}")
    print(f"  相机参数:  {args.camera_params}")
    print(f"  Python:    {py}")
    print("=" * 60)

    total_t0 = time.time()

    if start <= 1 <= stop:
        step1(data_dir, middle_dir, py, camera_params=args.camera_params)

    if start <= 2 <= stop:
        step2(data_dir, segments_dir, middle_dir, py,
              skip_idle=args.skip_idle, skip_inspect=args.skip_inspect)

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

    if not args.debug:
        import shutil
        for tmp_dir in (middle_dir, segments_dir):
            if tmp_dir.is_dir():
                shutil.rmtree(tmp_dir)
                print(f"\n  已清理中间产物: {tmp_dir}")

    total_elapsed = time.time() - total_t0
    print(f"\n{'='*60}")
    print(f"  ✓ 流水线完成!  总耗时: {total_elapsed:.1f}s")
    print(f"  LeRobot 数据集: {output_dir}")
    print(f"{'='*60}")


def run_batch(args) -> None:
    """批量模式：遍历父目录下所有采集会话子目录，逐个处理。"""
    parent_dir = Path(args.data_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    py = args.python

    if not parent_dir.is_dir():
        print(f"错误: 输入目录不存在: {parent_dir}", file=sys.stderr)
        sys.exit(1)

    sessions = _discover_session_dirs(parent_dir)
    if not sessions:
        print(f"错误: 在 {parent_dir} 下未找到任何有效的采集会话目录", file=sys.stderr)
        print("  (有效目录应包含 CameraRecord*.mp4 / trackingData_*.txt)",
              file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("  Pico EgoData → LeRobot v2.1 Pipeline  [批量模式]")
    print("=" * 60)
    print(f"  父目录:    {parent_dir}")
    print(f"  输出根目录: {output_root}")
    print(f"  发现会话:  {len(sessions)} 个")
    for i, s in enumerate(sessions, 1):
        print(f"    {i}. {s.name}")
    print(f"  模式:      {args.mode}")
    print(f"  Python:    {py}")
    print("=" * 60)

    batch_t0 = time.time()
    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []
    session_output_dirs: list[Path] = []

    for idx, session_dir in enumerate(sessions, 1):
        session_output = output_root / session_dir.name

        print(f"\n{'#'*60}")
        print(f"  [{idx}/{len(sessions)}] 处理: {session_dir.name}")
        print(f"{'#'*60}")

        try:
            run_single(args, session_dir, session_output)
            succeeded.append(session_dir.name)
            session_output_dirs.append(session_output)
        except SystemExit as e:
            if e.code != 0:
                failed.append((session_dir.name, f"exit code {e.code}"))
                print(f"\n⚠ 会话 {session_dir.name} 处理失败，继续下一个...")
            else:
                succeeded.append(session_dir.name)
                session_output_dirs.append(session_output)
        except Exception as e:
            failed.append((session_dir.name, str(e)))
            print(f"\n⚠ 会话 {session_dir.name} 处理异常: {e}，继续下一个...")

    # 自动合并
    merge_ok = False
    if args.auto_merge:
        if len(session_output_dirs) >= 2:
            merged_dir = output_root / "_merged"
            print(f"\n{'#'*60}")
            print(f"  合并 {len(session_output_dirs)} 个数据集 → {merged_dir}")
            print(f"{'#'*60}")

            merge_cmd = [
                py, str(SCRIPTS_DIR / "05_merge_lerobot_datasets.py"),
                "--input-dirs", *[str(d) for d in session_output_dirs],
                "--output-dir", str(merged_dir),
                "--force",
            ]
            merge_result = subprocess.run(merge_cmd)
            if merge_result.returncode == 0:
                merge_ok = True
            else:
                print(f"\n⚠ 数据集合并失败 (exit {merge_result.returncode})", file=sys.stderr)
        elif len(session_output_dirs) == 1:
            print(f"\n⚠ 仅 1 个会话成功，跳过合并 (合并至少需要 2 个数据集)")
        else:
            print(f"\n⚠ 无成功会话，跳过合并")

    batch_elapsed = time.time() - batch_t0
    print(f"\n{'='*60}")
    print(f"  批量处理完成!  总耗时: {batch_elapsed:.1f}s")
    print(f"  成功: {len(succeeded)}/{len(sessions)}")
    if succeeded:
        for name in succeeded:
            print(f"    ✓ {name}")
    if failed:
        print(f"  失败: {len(failed)}/{len(sessions)}")
        for name, reason in failed:
            print(f"    ✗ {name}: {reason}")
    if args.auto_merge:
        if merge_ok:
            print(f"  合并数据集: {output_root / '_merged'}")
        elif len(session_output_dirs) >= 2:
            print(f"  ✗ 合并失败，各会话独立数据集仍可用")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="Pico EgoData → LeRobot v2.1 一键处理流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单个会话
  %(prog)s /data/session_001 /output/lerobot_dataset --camera-params /path/to/camera_params.json --skip-idle --mode hand

  # 批量处理父目录下的所有会话
  %(prog)s /data/parent_dir /output/lerobot_output --camera-params /path/to/camera_params.json --batch --skip-idle --mode hand

  # 批量处理 + 自动合并
  %(prog)s /data/parent_dir /output/lerobot_output --camera-params /path/to/camera_params.json --batch --auto-merge --skip-idle --mode hand
        """,
    )
    parser.add_argument("data_dir", type=str,
                        help="原始数据目录: 单个会话目录 或 --batch 时为包含多个会话的父目录")
    parser.add_argument("output_dir", type=str, help="LeRobot 数据集输出目录")
    parser.add_argument("--camera-params", type=str, required=True,
                        help="camera_params.json 文件路径，或包含该文件的目录路径")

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

    g_batch = parser.add_argument_group("批量处理")
    g_batch.add_argument("--batch", action="store_true",
                         help="批量模式: data_dir 为父目录，自动遍历其下所有采集会话子目录")
    g_batch.add_argument("--auto-merge", action="store_true",
                         help="批量处理完成后自动合并所有数据集 (需配合 --batch 使用)")

    g_ctrl = parser.add_argument_group("流程控制")
    g_ctrl.add_argument("--start-from", type=int, choices=[1, 2, 3, 4, 5], default=1,
                        help="从第 N 步开始执行 (跳过之前的步骤，用于断点续跑)")
    g_ctrl.add_argument("--stop-after", type=int, choices=[1, 2, 3, 4, 5], default=5,
                        help="执行到第 N 步后停止")
    g_ctrl.add_argument("--debug", action="store_true",
                        help="保留 _middle 和 _segments 中间产物目录 (默认流水线结束后删除)")
    g_ctrl.add_argument("--python", default=sys.executable,
                        help=f"Python 解释器路径 (默认: {sys.executable})")

    args = parser.parse_args()

    # --camera-params 支持传入目录，自动查找 camera_params*.json
    cp = Path(args.camera_params).resolve()
    if cp.is_dir():
        matches = sorted(cp.glob("camera_params*.json"), key=lambda p: len(p.name))
        if not matches:
            print(f"错误: 在 {cp} 下未找到 camera_params*.json", file=sys.stderr)
            sys.exit(1)
        args.camera_params = str(matches[0])
        print(f"自动匹配相机参数: {args.camera_params}")
    else:
        args.camera_params = str(cp)

    if args.auto_merge and not args.batch:
        print("错误: --auto-merge 需要配合 --batch 使用", file=sys.stderr)
        sys.exit(1)

    if args.auto_merge and args.stop_after < 5:
        print("错误: --auto-merge 需要流水线执行到第 5 步 (生成 meta/)，"
              f"但 --stop-after 设为 {args.stop_after}", file=sys.stderr)
        sys.exit(1)

    if args.batch:
        run_batch(args)
    else:
        data_dir = Path(args.data_dir).resolve()
        output_dir = Path(args.output_dir).resolve()
        run_single(args, data_dir, output_dir)


if __name__ == "__main__":
    main()
