#!/usr/bin/env python3
"""
Pico EgoData → LeRobot v2.1 一键处理流水线

用法:
  # 递归处理顶层目录下所有采集会话，输出保留原始目录结构
  python run_pipeline.py /mnt/data/220 /output/220 --skip-idle

  # 处理 + 自动合并为一个数据集
  python run_pipeline.py /mnt/data/220 /output/220 --auto-merge --skip-idle

流水线步骤:
  Q. 硬过滤 (始终运行): 读取 quality_inspection.json, 未通过硬指标则跳过 (保留所有 A/B/C 等级)
  0. 修正 tracking 时间戳偏移  (补偿管线延迟)
  1. tracking TXT → HDF5  &  视频去畸变  (可并行)
  2. 按标注切分 → episode 视频 + 动作 H5
  3. H5 → Parquet + tasks.jsonl
  4. 整理为 LeRobot data/ & videos/  (可并行)
  5. 生成 LeRobot meta/
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
_SCRIPTS_DIR_STR = str(SCRIPTS_DIR)
if _SCRIPTS_DIR_STR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR_STR)

from quality_filter import hard_filter, compute_quality_score, score_to_quality


class _QualitySkipped(Exception):
    """硬过滤未通过时抛出，用于在 pipeline 内部中断当前会话。"""
    pass


def inspect_quality(data_dir: Path) -> tuple[int | None, bool, str]:
    """
    读取 quality_inspection.json，返回 (quality, hard_passed, message)。

    - quality: 0~5 数值化质量等级 (由总分映射, 见 quality_filter.score_to_quality)；
               若无质检文件则为 None
    - hard_passed: 仅表示是否通过硬过滤
    - message: 诊断说明
    """
    qi_path = data_dir / "quality_inspection.json"
    if not qi_path.exists():
        return None, True, "quality_inspection.json 不存在, 跳过质量检查"

    try:
        with open(qi_path, "r", encoding="utf-8") as f:
            qi = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        return None, False, f"quality_inspection.json 读取失败: {e}"

    hf = hard_filter(qi)
    if not hf.passed:
        return None, False, f"硬过滤淘汰: {', '.join(hf.reasons)}"

    qs = compute_quality_score(qi)
    quality = score_to_quality(qs.overall)
    return quality, True, (
        f"质量等级 {qs.grade}/quality={quality} (总分={qs.overall:.1f} 视觉={qs.visual:.0f} "
        f"动作={qs.action:.0f} 时序={qs.temporal:.0f} 内容={qs.content:.0f})"
    )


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


def _find_camera_params(data_dir: Path) -> str:
    """从采集会话目录中自动查找 camera_params*.json 文件。"""
    matches = sorted(data_dir.glob("camera_params*.json"), key=lambda p: len(p.name))
    if not matches:
        print(f"错误: 在 {data_dir} 下未找到 camera_params*.json", file=sys.stderr)
        sys.exit(1)
    return str(matches[0])


def _find_tracking_txt(data_dir: Path) -> Path:
    """在采集会话目录下查找 trackingData_*.txt 文件。"""
    files = sorted(data_dir.glob("trackingData_*.txt"))
    if not files:
        print(f"错误: 在 {data_dir} 下未找到 trackingData_*.txt", file=sys.stderr)
        sys.exit(1)
    return files[0]


def step0(data_dir: Path, middle_dir: Path, py: str, *, time_offset: float) -> Path:
    """0: 修正 tracking 时间戳偏移，输出到 _middle/ 目录，不修改源文件。

    Returns: 修正后的 tracking 文件路径。
    """
    middle_dir.mkdir(parents=True, exist_ok=True)
    src_tracking = _find_tracking_txt(data_dir)
    corrected_tracking = middle_dir / src_tracking.name
    _run(
        [py, str(SCRIPTS_DIR / "00_correct_tracking_time.py"), str(data_dir),
         "-o", str(corrected_tracking),
         "--time-offset", str(time_offset)],
        "Step 0: 修正 tracking 时间戳偏移",
    )
    return corrected_tracking


def step1(data_dir: Path, middle_dir: Path, py: str, *,
          corrected_tracking: Path | None = None,
          camera_params: str | None = None) -> None:
    """1a: trackingData → HDF5  |  1b: 视频去畸变  (并行)"""
    camera_params = camera_params or _find_camera_params(data_dir)
    middle_dir.mkdir(parents=True, exist_ok=True)
    hdf5_cmd = [py, str(SCRIPTS_DIR / "01_trackingdata_to_hdf5.py"), str(data_dir),
                "-o", str(middle_dir)]
    if corrected_tracking:
        hdf5_cmd += ["--tracking-file", str(corrected_tracking)]
    _run_parallel([
        (
            hdf5_cmd,
            "Step 1a: TrackingData → HDF5",
        ),
        (
            [py, str(SCRIPTS_DIR / "01_video_undistort.py"), str(data_dir),
             "--camera-params", camera_params,
             "-o", str(middle_dir / "Undistorted_CameraRecord.mp4")],
            "Step 1b: 视频去畸变",
        ),
    ])


def step2(data_dir: Path, segments_dir: Path, middle_dir: Path, py: str, *, skip_idle: bool, skip_inspect: bool, target_fps: float | None = None, quality: int | None = None) -> None:
    """2: 按标注切分 episodes"""
    cmd = [py, str(SCRIPTS_DIR / "02_video_hdf5_segment.py"), str(data_dir), str(segments_dir),
           "--middle-dir", str(middle_dir)]
    if skip_idle:
        cmd.append("--skip-idle")
    if skip_inspect:
        cmd.append("--skip-inspect")
    if target_fps is not None:
        cmd += ["--target-fps", str(target_fps)]
    if quality is not None:
        cmd += ["--quality", str(quality)]
    _run(cmd, "Step 2: 按标注切分 episodes")


def step3(data_dir: Path, segments_dir: Path, py: str, *, force_fps: float | None = None) -> None:
    """3: H5 → Parquet (输出 xyz+6D rotation+gripper, 双手 20D)"""
    cmd = [py, str(SCRIPTS_DIR / "03_hdf5_to_parquet.py"), str(data_dir), str(segments_dir)]
    if force_fps is not None:
        cmd += ["--force-fps", str(force_fps)]
    _run(cmd, "Step 3: H5 → Parquet")


def step4(segments_dir: Path, output_dir: Path, py: str, *, video_key: str) -> None:
    """4a: data generate  |  4b: video generate  (并行)"""
    parquets_dir = segments_dir / "action_parquets"
    video_dir = segments_dir / "video"
    video_cmd = [
        py, str(SCRIPTS_DIR / "04_lerobot_video_generate.py"),
        str(video_dir), str(output_dir), "--video-key", video_key,
    ]
    _run_parallel([
        (
            [py, str(SCRIPTS_DIR / "04_lerobot_data_generate.py"),
             str(parquets_dir), str(output_dir)],
            "Step 4a: 整理 LeRobot data/",
        ),
        (
            video_cmd,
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
    """递归搜索父目录下所有原始采集会话目录，按路径排序。"""
    sessions: list[Path] = []
    for root, dirs, _files in os.walk(parent):
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
        root_path = Path(root)
        if _is_raw_data_dir(root_path):
            sessions.append(root_path)
            dirs.clear()
    return sessions


def run_single(args, data_dir: Path, output_dir: Path) -> None:
    """对单个采集会话目录执行流水线。"""
    segments_dir = output_dir / "_segments"
    middle_dir = output_dir / "_middle"
    py = args.python

    if not data_dir.is_dir():
        print(f"错误: 输入目录不存在: {data_dir}", file=sys.stderr)
        sys.exit(1)

    quality, hard_passed, quality_msg = inspect_quality(data_dir)
    if not hard_passed:
        print(f"\n  ⊘ 硬过滤未通过, 跳过: {quality_msg}")
        raise _QualitySkipped(quality_msg)

    if quality is not None:
        print(f"\n  ✓ 质量检查通过: {quality_msg}")
    else:
        print(f"\n  ✓ 质量检查: {quality_msg}")

    output_dir.mkdir(parents=True, exist_ok=True)

    camera_params_file = args.camera_params or _find_camera_params(data_dir)

    print("=" * 60)
    print("  Pico EgoData → LeRobot v2.1 Pipeline")
    print("=" * 60)
    print(f"  输入目录:  {data_dir}")
    print(f"  输出目录:  {output_dir}")
    print(f"  中间产物:  {middle_dir} / {segments_dir}")
    print(f"  帧率:      {args.fps}")
    print(f"  相机参数:  {camera_params_file}")
    print(f"  时间偏移:  {args.time_offset}s")
    print(f"  Python:    {py}")
    print("=" * 60)

    total_t0 = time.time()

    corrected_tracking = step0(data_dir, middle_dir, py,
                                time_offset=args.time_offset)

    step1(data_dir, middle_dir, py, corrected_tracking=corrected_tracking,
          camera_params=camera_params_file)

    step2(data_dir, segments_dir, middle_dir, py,
          skip_idle=args.skip_idle, skip_inspect=args.skip_inspect,
          target_fps=args.fps, quality=quality)

    step3(data_dir, segments_dir, py, force_fps=args.fps)

    step4(segments_dir, output_dir, py, video_key=args.video_key)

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


def run_all(args) -> None:
    """递归遍历顶层目录下所有采集会话，逐个处理，输出保留原始目录结构。"""
    parent_dir = Path(args.data_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    py = args.python

    if not parent_dir.is_dir():
        print(f"错误: 输入目录不存在: {parent_dir}", file=sys.stderr)
        sys.exit(1)

    sessions = _discover_session_dirs(parent_dir)
    if not sessions:
        print(f"错误: 在 {parent_dir} 下未递归找到任何有效的采集会话目录", file=sys.stderr)
        print("  (有效目录应包含 CameraRecord*.mp4 / trackingData_*.txt)",
              file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("  Pico EgoData → LeRobot v2.1 Pipeline")
    print("=" * 60)
    print(f"  顶层目录:   {parent_dir}")
    print(f"  输出根目录: {output_root}")
    print(f"  发现会话:   {len(sessions)} 个")
    for i, s in enumerate(sessions, 1):
        rel = s.relative_to(parent_dir)
        print(f"    {i}. {rel}")
    print(f"  并行:       {args.workers} workers")
    print(f"  Python:     {py}")
    print("=" * 60)

    batch_t0 = time.time()
    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    session_output_dirs: list[Path] = []
    results_lock = threading.Lock()

    def _process_session(idx: int, session_dir: Path):
        rel_path = session_dir.relative_to(parent_dir)
        session_output = output_root / rel_path
        print(f"\n{'#'*60}")
        print(f"  [{idx}/{len(sessions)}] 处理: {rel_path}")
        print(f"{'#'*60}")
        try:
            run_single(args, session_dir, session_output)
            with results_lock:
                succeeded.append(str(rel_path))
                session_output_dirs.append(session_output)
        except _QualitySkipped as e:
            with results_lock:
                skipped.append((str(rel_path), str(e)))
        except SystemExit as e:
            with results_lock:
                if e.code != 0:
                    failed.append((str(rel_path), f"exit code {e.code}"))
                    print(f"\n⚠ 会话 {rel_path} 处理失败，继续...")
                else:
                    succeeded.append(str(rel_path))
                    session_output_dirs.append(session_output)
        except Exception as e:
            with results_lock:
                failed.append((str(rel_path), str(e)))
                print(f"\n⚠ 会话 {rel_path} 处理异常: {e}，继续...")

    workers = getattr(args, 'workers', 1)
    if workers > 1:
        print(f"\n  并行处理: {workers} workers")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_process_session, idx, sd): sd
                for idx, sd in enumerate(sessions, 1)
            }
            for future in as_completed(futures):
                future.result()
    else:
        for idx, session_dir in enumerate(sessions, 1):
            _process_session(idx, session_dir)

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
    print(f"  处理完成!  总耗时: {batch_elapsed:.1f}s")
    print(f"  成功: {len(succeeded)}/{len(sessions)}")
    if succeeded:
        for name in succeeded:
            print(f"    ✓ {name}")
    if skipped:
        print(f"  硬过滤跳过: {len(skipped)}/{len(sessions)}")
        for name, reason in skipped:
            print(f"    ⊘ {name}: {reason}")
    if failed:
        print(f"  失败: {len(failed)}/{len(sessions)}")
        for name, reason in failed:
            print(f"    ✗ {name}: {reason}")
    if args.auto_merge:
        if merge_ok:
            print(f"  合并数据集: {merged_dir}")
        elif len(session_output_dirs) >= 2:
            print(f"  ✗ 合并失败，各会话独立数据集仍可用")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="Pico EgoData → LeRobot v2.1 一键处理流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 递归处理顶层目录下所有采集会话
  %(prog)s /mnt/data/220 /output/220 --skip-idle

  # 处理 + 自动合并为一个数据集
  %(prog)s /mnt/data/220 /output/220 --auto-merge --skip-idle
        """,
    )
    parser.add_argument("data_dir", type=str,
                        help="顶层数据目录，脚本会递归搜索其下所有采集会话目录")
    parser.add_argument("output_dir", type=str,
                        help="输出根目录，保留原始目录层级结构")

    g_seg = parser.add_argument_group("切分选项")
    g_seg.add_argument("--skip-idle", action="store_true", help="跳过 Idle 类型片段")
    g_seg.add_argument("--skip-inspect", action="store_true", help="跳过 Inspect 类型片段")

    g_time = parser.add_argument_group("时间修正")
    g_time.add_argument("--time-offset", type=float, default=0.14,
                        help="tracking 时间戳偏移补偿（秒），默认 0.14 (140ms)")

    g_data = parser.add_argument_group("数据选项")
    g_data.add_argument("--camera-params", default=None,
                        help="相机参数文件路径（默认自动查找 data_dir 下的 camera_params*.json）")
    g_data.add_argument("--fps", type=int, default=30,
                        help="数据集帧率 (默认: 30): 统一 parquet 时间戳间隔、视频帧率、meta 声明")
    g_data.add_argument("--video-key", default="observation.images.cam_high",
                        help="LeRobot 视频特征名 (默认: observation.images.cam_high)")
    g_data.add_argument("--robot-type", default="pico_ego", help="机器人类型 (默认: pico_ego)")
    g_data.add_argument("--video-codec", default="av1", help="视频编码 (默认: av1)")
    g_data.add_argument("--video-pix-fmt", default="yuv420p", help="视频像素格式 (默认: yuv420p)")

    g_merge = parser.add_argument_group("合并选项")
    g_merge.add_argument("--auto-merge", action="store_true",
                         help="处理完成后自动合并所有数据集到 <output_dir>/_merged/")

    g_ctrl = parser.add_argument_group("流程控制")
    g_ctrl.add_argument("--workers", type=int, default=1,
                        help="并行处理的会话数 (默认: 1 顺序处理)")
    g_ctrl.add_argument("--debug", action="store_true",
                        help="保留 _middle 和 _segments 中间产物目录 (默认流水线结束后删除)")
    g_ctrl.add_argument("--python", default=sys.executable,
                        help=f"Python 解释器路径 (默认: {sys.executable})")

    args = parser.parse_args()
    run_all(args)


if __name__ == "__main__":
    main()
