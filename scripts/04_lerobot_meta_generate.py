#!/usr/bin/env python3
"""
从 LeRobot v2.1 数据集的 parquet / videos 文件生成全部 meta 信息。

支持生成:
  - meta/episodes_stats.jsonl   每个 episode 的特征统计量
  - meta/tasks.jsonl            任务定义
  - meta/episodes.jsonl         每个 episode 的元数据
  - meta/stats.json             全局特征统计量
  - meta/info.json              数据集描述

运行方式:
    python generate_meta.py <dataset_dir> [选项]

示例:
    # 生成全部 meta，从转换步骤保存的 tasks.jsonl 读取任务映射
    python generate_meta.py my_dataset \\
        --tasks-file /path/to/action_parquets/tasks.jsonl \\
        --robot-type pico_ego --fps 25

    # 也可以通过 CLI 直接指定任务描述
    python generate_meta.py my_dataset \\
        --tasks "Pick up the cup" "Fold the box" \\
        --robot-type pico_ego --fps 25

    # 只生成统计类文件 (无需 tasks)
    python generate_meta.py my_dataset --meta episodes_stats stats

    # 用 JSON 配置文件提供复杂设置
    python generate_meta.py my_dataset --config dataset_config.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════════════

_INDEX_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}

_CODEBASE_VERSION = "v2.1"
_DEFAULT_CHUNKS_SIZE = 1000
_DEFAULT_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
_DEFAULT_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


# ═══════════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════════


def discover_episode_parquets(dataset_dir: Path) -> list[Path]:
    """扫描 data/ 下所有 chunk 目录，按 episode 编号排序返回 parquet 路径。"""
    data_dir = dataset_dir / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    pattern = re.compile(r"episode_(\d+)\.parquet$")
    parquets: list[tuple[int, Path]] = []

    for chunk_dir in sorted(data_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue
        for f in chunk_dir.iterdir():
            m = pattern.match(f.name)
            if m:
                parquets.append((int(m.group(1)), f))

    parquets.sort(key=lambda x: x[0])
    return [p for _, p in parquets]


def detect_feature_columns(df: pd.DataFrame) -> list[str]:
    """从 DataFrame 中检测特征列（排除索引/时间戳列）。"""
    return [c for c in df.columns if c not in _INDEX_COLUMNS]


def compute_episode_stats(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """对单个 episode 的 DataFrame 计算每个特征的 mean/std/min/max/count。"""
    stats = {}
    for col in feature_cols:
        series = df[col]
        first_val = series.iloc[0]

        if isinstance(first_val, (list, np.ndarray)):
            arr = np.array(series.tolist(), dtype=np.float64)
        else:
            arr = series.to_numpy(dtype=np.float64).reshape(-1, 1)

        n = arr.shape[0]
        stats[col] = {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0, ddof=0).tolist(),
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "count": [n],
        }
    return stats


def _read_tasks_jsonl(path: Path) -> dict[int, str]:
    """从 tasks.jsonl 文件读取 task_index → task_description 映射。"""
    mapping = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            mapping[obj["task_index"]] = obj["task"]
    return mapping


def _load_tasks_map(
    dataset_dir: Path,
    cli_tasks: list[str] | None,
    tasks_file: str | None = None,
) -> dict[int, str]:
    """
    获取 task_index → task_description 映射。

    优先级:
      1. --tasks-file  (hdf5_to_parquet_V3.py 转换时保存的 tasks.jsonl)
      2. --tasks       (CLI 直接指定)
      3. meta/tasks.jsonl (数据集目录下已有的)
      4. 从 parquet task_index 列自动生成占位符
    """
    if tasks_file:
        p = Path(tasks_file)
        if p.is_file():
            mapping = _read_tasks_jsonl(p)
            if mapping:
                print(f"  从 {tasks_file} 加载了 {len(mapping)} 个任务")
                return mapping
        print(f"  警告: --tasks-file {tasks_file} 不存在或为空，尝试其他来源")

    if cli_tasks:
        return {i: t for i, t in enumerate(cli_tasks)}

    tasks_path = dataset_dir / "meta" / "tasks.jsonl"
    if tasks_path.is_file():
        mapping = _read_tasks_jsonl(tasks_path)
        if mapping:
            print(f"  从已有 meta/tasks.jsonl 加载了 {len(mapping)} 个任务")
            return mapping

    parquets = discover_episode_parquets(dataset_dir)
    unique_indices = set()
    for pq in parquets[:20]:
        df = pd.read_parquet(pq, columns=["task_index"])
        unique_indices.update(df["task_index"].unique().tolist())
    print(f"  警告: 未找到任务描述来源，使用占位符 (task_0, task_1, ...)")
    return {int(i): f"task_{i}" for i in sorted(unique_indices)}


def _count_video_files(dataset_dir: Path) -> int:
    """统计 videos/ 目录下所有 .mp4 文件数量。"""
    videos_dir = dataset_dir / "videos"
    if not videos_dir.is_dir():
        return 0
    count = 0
    for root, _, files in os.walk(videos_dir):
        count += sum(1 for f in files if f.endswith(".mp4"))
    return count


def _discover_video_keys(dataset_dir: Path) -> list[str]:
    """从 videos/ 目录结构检测视频特征名 (如 observation.images.cam_high)。"""
    videos_dir = dataset_dir / "videos"
    if not videos_dir.is_dir():
        return []

    video_keys = set()
    for chunk_dir in videos_dir.iterdir():
        if not chunk_dir.is_dir() or not chunk_dir.name.startswith("chunk-"):
            continue
        for sub in chunk_dir.iterdir():
            if sub.is_dir() and sub.name.startswith("observation."):
                video_keys.add(sub.name)
    return sorted(video_keys)


def _probe_video_cv2(video_path: str) -> dict | None:
    """用 OpenCV 探测视频基本属性。"""
    try:
        import cv2
    except ImportError:
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
    }
    cap.release()
    return info


def _find_sample_video(dataset_dir: Path, video_key: str) -> Path | None:
    """找到指定 video_key 下的第一个 mp4 文件用于探测。"""
    videos_dir = dataset_dir / "videos"
    for chunk_dir in sorted(videos_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue
        key_dir = chunk_dir / video_key
        if key_dir.is_dir():
            for f in sorted(key_dir.iterdir()):
                if f.suffix == ".mp4":
                    return f
    return None


def _count_chunks(dataset_dir: Path) -> int:
    """统计 data/ 下 chunk 目录数量。"""
    data_dir = dataset_dir / "data"
    if not data_dir.is_dir():
        return 0
    return sum(1 for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("chunk-"))


# ═══════════════════════════════════════════════════════════════════════════
# 1. episodes_stats.jsonl
# ═══════════════════════════════════════════════════════════════════════════


def generate_episodes_stats(dataset_dir: Path, **_kwargs) -> Path:
    """遍历所有 episode parquet，计算逐 episode 统计量，写入 episodes_stats.jsonl。"""
    parquets = discover_episode_parquets(dataset_dir)
    if not parquets:
        raise FileNotFoundError(f"在 {dataset_dir / 'data'} 下未找到 episode parquet 文件")

    meta_dir = dataset_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = meta_dir / "episodes_stats.jsonl"

    feature_cols = None

    with open(out_path, "w", encoding="utf-8") as fout:
        for pq_path in parquets:
            ep_idx = int(re.search(r"episode_(\d+)", pq_path.stem).group(1))
            df = pd.read_parquet(pq_path)

            if feature_cols is None:
                feature_cols = detect_feature_columns(df)
                print(f"  检测到特征列: {feature_cols}")

            ep_stats = compute_episode_stats(df, feature_cols)
            line = json.dumps({"episode_index": ep_idx, "stats": ep_stats}, ensure_ascii=False)
            fout.write(line + "\n")

            if (ep_idx + 1) % 50 == 0 or ep_idx == 0:
                print(f"  已处理 episode {ep_idx} ({pq_path.name})")

    print(f"  -> {out_path}  ({len(parquets)} episodes)")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════
# 2. tasks.jsonl
# ═══════════════════════════════════════════════════════════════════════════


def generate_tasks(
    dataset_dir: Path,
    *,
    tasks: list[str] | None = None,
    tasks_file: str | None = None,
    **_kwargs,
) -> Path:
    """
    生成 tasks.jsonl。
    tasks_file: hdf5_to_parquet_V3.py 转换时保存的 tasks.jsonl 路径（优先使用）。
    tasks: CLI 直接指定的任务描述列表。
    """
    tasks_map = _load_tasks_map(dataset_dir, tasks, tasks_file)

    meta_dir = dataset_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = meta_dir / "tasks.jsonl"

    with open(out_path, "w", encoding="utf-8") as fout:
        for idx in sorted(tasks_map.keys()):
            line = json.dumps(
                {"task_index": idx, "task": tasks_map[idx]},
                ensure_ascii=False,
            )
            fout.write(line + "\n")

    print(f"  -> {out_path}  ({len(tasks_map)} tasks)")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════
# 3. episodes.jsonl
# ═══════════════════════════════════════════════════════════════════════════


def generate_episodes(
    dataset_dir: Path,
    *,
    tasks: list[str] | None = None,
    tasks_file: str | None = None,
    **_kwargs,
) -> Path:
    """
    从 parquet 文件生成 episodes.jsonl。
    每行: {"episode_index": N, "tasks": ["task description"], "length": L}
    """
    parquets = discover_episode_parquets(dataset_dir)
    if not parquets:
        raise FileNotFoundError(f"在 {dataset_dir / 'data'} 下未找到 episode parquet 文件")

    tasks_map = _load_tasks_map(dataset_dir, tasks, tasks_file)

    meta_dir = dataset_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = meta_dir / "episodes.jsonl"

    with open(out_path, "w", encoding="utf-8") as fout:
        for pq_path in parquets:
            ep_idx = int(re.search(r"episode_(\d+)", pq_path.stem).group(1))
            df = pd.read_parquet(pq_path, columns=["task_index"])
            length = len(df)
            task_idx = int(df["task_index"].iloc[0])
            task_desc = tasks_map.get(task_idx, f"task_{task_idx}")

            line = json.dumps(
                {"episode_index": ep_idx, "tasks": [task_desc], "length": length},
                ensure_ascii=False,
            )
            fout.write(line + "\n")

    print(f"  -> {out_path}  ({len(parquets)} episodes)")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════
# 4. stats.json
# ═══════════════════════════════════════════════════════════════════════════


def _aggregate_stats_from_episodes_stats(episodes_stats_path: Path) -> dict:
    """
    从 episodes_stats.jsonl 聚合全局统计量。

    使用全方差公式 (Law of Total Variance):
        Var(X) = E[Var(X|ep)] + Var(E[X|ep])
    """
    per_ep: list[dict] = []
    with open(episodes_stats_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                per_ep.append(json.loads(line))

    if not per_ep:
        raise ValueError(f"episodes_stats.jsonl 为空: {episodes_stats_path}")

    feature_keys = list(per_ep[0]["stats"].keys())
    global_stats = {}

    for feat in feature_keys:
        means = np.array([ep["stats"][feat]["mean"] for ep in per_ep])
        stds = np.array([ep["stats"][feat]["std"] for ep in per_ep])
        mins = np.array([ep["stats"][feat]["min"] for ep in per_ep])
        maxs = np.array([ep["stats"][feat]["max"] for ep in per_ep])
        counts = np.array([ep["stats"][feat]["count"][0] for ep in per_ep], dtype=np.float64)

        total_n = counts.sum()
        weights = counts / total_n

        global_mean = (weights[:, None] * means).sum(axis=0)
        within_var = (weights[:, None] * stds**2).sum(axis=0)
        between_var = (weights[:, None] * (means - global_mean) ** 2).sum(axis=0)
        global_std = np.sqrt(within_var + between_var)

        global_min = mins.min(axis=0)
        global_max = maxs.max(axis=0)

        global_stats[feat] = {
            "mean": global_mean.tolist(),
            "std": global_std.tolist(),
            "min": global_min.tolist(),
            "max": global_max.tolist(),
        }

    return global_stats


def generate_stats(dataset_dir: Path, **_kwargs) -> Path:
    """
    生成全局 stats.json。
    优先从已有的 episodes_stats.jsonl 聚合，否则从 parquet 直接计算。
    """
    meta_dir = dataset_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = meta_dir / "stats.json"

    ep_stats_path = meta_dir / "episodes_stats.jsonl"
    if ep_stats_path.is_file():
        print("  从 episodes_stats.jsonl 聚合全局统计...")
        global_stats = _aggregate_stats_from_episodes_stats(ep_stats_path)
    else:
        print("  episodes_stats.jsonl 不存在，从 parquet 直接计算...")
        global_stats = _compute_stats_from_parquets(dataset_dir)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(global_stats, f, indent=2, ensure_ascii=False)

    print(f"  -> {out_path}  ({len(global_stats)} features)")
    return out_path


def _compute_stats_from_parquets(dataset_dir: Path) -> dict:
    """无 episodes_stats.jsonl 时，直接遍历所有 parquet 计算全局统计。"""
    parquets = discover_episode_parquets(dataset_dir)
    feature_cols = None
    all_arrays: dict[str, list[np.ndarray]] = {}

    for pq_path in parquets:
        df = pd.read_parquet(pq_path)
        if feature_cols is None:
            feature_cols = detect_feature_columns(df)
            all_arrays = {col: [] for col in feature_cols}

        for col in feature_cols:
            series = df[col]
            first_val = series.iloc[0]
            if isinstance(first_val, (list, np.ndarray)):
                arr = np.array(series.tolist(), dtype=np.float64)
            else:
                arr = series.to_numpy(dtype=np.float64).reshape(-1, 1)
            all_arrays[col].append(arr)

    global_stats = {}
    for col in feature_cols:
        combined = np.concatenate(all_arrays[col], axis=0)
        global_stats[col] = {
            "mean": combined.mean(axis=0).tolist(),
            "std": combined.std(axis=0, ddof=0).tolist(),
            "min": combined.min(axis=0).tolist(),
            "max": combined.max(axis=0).tolist(),
        }

    return global_stats


# ═══════════════════════════════════════════════════════════════════════════
# 5. info.json
# ═══════════════════════════════════════════════════════════════════════════


def generate_info(
    dataset_dir: Path,
    *,
    robot_type: str = "unknown",
    fps: int = 30,
    tasks: list[str] | None = None,
    tasks_file: str | None = None,
    video_codec: str = "av1",
    video_pix_fmt: str = "yuv420p",
    **_kwargs,
) -> Path:
    """
    生成 info.json。尽可能从已有文件和数据自动推断，不足部分使用参数。

    自动检测项: total_episodes, total_frames, total_chunks, total_videos,
               total_tasks, 特征 dtype/shape, 视频分辨率/fps
    需要参数: robot_type, fps, video_codec, video_pix_fmt
    """
    meta_dir = dataset_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = meta_dir / "info.json"

    # --- 基础统计 ---
    parquets = discover_episode_parquets(dataset_dir)
    total_episodes = len(parquets)
    total_chunks = _count_chunks(dataset_dir)
    total_videos = _count_video_files(dataset_dir)

    # --- 从 episodes.jsonl 获取 total_frames & total_tasks ---
    episodes_path = meta_dir / "episodes.jsonl"
    total_frames = 0
    task_set: set[str] = set()

    if episodes_path.is_file():
        with open(episodes_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                total_frames += obj["length"]
                task_set.update(obj["tasks"])
    else:
        for pq_path in parquets:
            df = pd.read_parquet(pq_path, columns=["task_index"])
            total_frames += len(df)
        tasks_map = _load_tasks_map(dataset_dir, tasks, tasks_file)
        task_set = set(tasks_map.values())

    total_tasks = len(task_set)

    # --- 特征定义 ---
    features = {}

    if parquets:
        sample_df = pd.read_parquet(parquets[0])
        feat_cols = detect_feature_columns(sample_df)

        for col in feat_cols:
            first_val = sample_df[col].iloc[0]
            if isinstance(first_val, (list, np.ndarray)):
                arr = np.asarray(first_val)
                shape = list(arr.shape)
                dtype = "float32"
            else:
                shape = [1]
                dtype = str(sample_df[col].dtype)
                if "float" in dtype:
                    dtype = "float32"
                elif "int" in dtype:
                    dtype = "int64"

            dim = shape[0] if shape else 1
            names = [f"joint_{i}" for i in range(dim)]
            features[col] = {"dtype": dtype, "shape": shape, "names": names}

    # --- 视频特征 ---
    detected_fps: float | None = None
    video_keys = _discover_video_keys(dataset_dir)
    for vk in video_keys:
        sample_video = _find_sample_video(dataset_dir, vk)
        if sample_video is None:
            continue

        probe = _probe_video_cv2(str(sample_video))
        if probe:
            height, width = probe["height"], probe["width"]
            video_fps = probe["fps"]
            if detected_fps is None:
                detected_fps = video_fps
        else:
            height, width, video_fps = 480, 640, float(fps)

        features[vk] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "video_info": {
                "video.fps": video_fps,
                "video.codec": video_codec,
                "video.pix_fmt": video_pix_fmt,
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    # 数据集帧率：优先从视频自动探测，CLI --fps 仅作为 fallback
    actual_fps = round(detected_fps) if detected_fps is not None else fps
    if detected_fps is not None and round(detected_fps) != fps:
        print(f"  注意: 从视频探测到帧率 {detected_fps}，覆盖 CLI 指定的 --fps {fps}")

    # --- 组装 ---
    info = {
        "codebase_version": _CODEBASE_VERSION,
        "robot_type": robot_type,
        "fps": actual_fps,
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "total_videos": total_videos,
        "total_chunks": total_chunks,
        "chunks_size": _DEFAULT_CHUNKS_SIZE,
        "data_path": _DEFAULT_DATA_PATH,
        "video_path": _DEFAULT_VIDEO_PATH,
        "features": features,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4, ensure_ascii=False)

    print(f"  -> {out_path}")
    print(f"     episodes={total_episodes}  frames={total_frames}  "
          f"tasks={total_tasks}  videos={total_videos}  chunks={total_chunks}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════════════════════════════════════════


_ALL_META_TYPES = ["episodes_stats", "tasks", "episodes", "stats", "info"]

_GENERATION_ORDER = ["episodes_stats", "tasks", "episodes", "stats", "info"]


def _run_generator(name: str, dataset_dir: Path, cli_args: argparse.Namespace):
    """按名称调用对应生成器。"""
    common = {
        "tasks": cli_args.tasks,
        "tasks_file": cli_args.tasks_file,
        "robot_type": cli_args.robot_type,
        "fps": cli_args.fps,
        "video_codec": cli_args.video_codec,
        "video_pix_fmt": cli_args.video_pix_fmt,
    }

    dispatch = {
        "episodes_stats": generate_episodes_stats,
        "tasks": generate_tasks,
        "episodes": generate_episodes,
        "stats": generate_stats,
        "info": generate_info,
    }
    dispatch[name](dataset_dir, **common)


def main():
    parser = argparse.ArgumentParser(
        description="从 LeRobot v2.1 数据集生成 meta 信息",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 从转换步骤的 tasks.jsonl 自动获取任务映射
  python generate_meta.py my_dataset --tasks-file /path/to/parquets/tasks.jsonl --robot-type pico_ego --fps 25

  # 只生成统计类文件
  python generate_meta.py my_dataset --meta episodes_stats stats

  # 使用 JSON 配置文件
  python generate_meta.py my_dataset --config config.json
        """,
    )
    parser.add_argument("dataset_dir", type=str, nargs="?", default="fold_box_teleop_sampled_100", help="数据集根目录 (默认: fold_box_teleop_sampled_100)")
    parser.add_argument(
        "--meta",
        nargs="+",
        choices=_ALL_META_TYPES + ["all"],
        default=["all"],
        help="要生成的 meta 类型 (默认: all)",
    )
    parser.add_argument(
        "--tasks-file",
        type=str,
        default=None,
        help="hdf5_to_parquet_V3.py 转换时保存的 tasks.jsonl 文件路径 (优先级最高)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="任务描述列表，按 task_index 顺序排列",
    )
    parser.add_argument("--robot-type", default="unknown", help="机器人类型 (默认: unknown)")
    parser.add_argument("--fps", type=int, default=30, help="数据集帧率 (默认: 30)")
    parser.add_argument("--video-codec", default="av1", help="视频编码 (默认: av1)")
    parser.add_argument("--video-pix-fmt", default="yuv420p", help="视频像素格式 (默认: yuv420p)")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON 配置文件路径 (覆盖 CLI 参数中的同名字段)",
    )

    args = parser.parse_args()

    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if "tasks_file" in cfg and args.tasks_file is None:
            args.tasks_file = cfg["tasks_file"]
        if "tasks" in cfg and args.tasks is None:
            args.tasks = cfg["tasks"]
        if "robot_type" in cfg:
            args.robot_type = cfg["robot_type"]
        if "fps" in cfg:
            args.fps = cfg["fps"]
        if "video_codec" in cfg:
            args.video_codec = cfg["video_codec"]
        if "video_pix_fmt" in cfg:
            args.video_pix_fmt = cfg["video_pix_fmt"]

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_dir():
        print(f"错误: 目录不存在: {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    targets = _GENERATION_ORDER if "all" in args.meta else [t for t in _GENERATION_ORDER if t in args.meta]

    for target in targets:
        print(f"\n{'='*60}")
        print(f"  生成 {target}")
        print(f"{'='*60}")
        _run_generator(target, dataset_dir, args)

    print(f"\n完成! 共生成 {len(targets)} 个 meta 文件。")


if __name__ == "__main__":
    main()
