#!/usr/bin/env python3
"""
从多个 LeRobot v2.1 小数据集中均匀随机采样指定数量的 episode，合并为一个新数据集。

功能：
1. 递归搜索 --input-dir 下所有包含 meta/episodes.jsonl 的子目录，视为独立 LeRobot 数据集。
2. 将所有 episode 汇集到统一池中，按均匀分布随机抽取 --count 条。
3. 输出新数据集：
   - parquet 文件重写（更新 episode_index 列）
   - 视频文件软链接（如源文件本身是软链接则保留原始目标）
   - 重算全局 stats.json
   - 保留 _sampling_map.json 记录来源溯源

用法：
    python 06_merge_lerobot_sampled.py \
        --input-dir /cpfs_infra/shared/liyiduo/data_openpi/output_pico_data_pipeline_0326 \
        --output-dir /cpfs_infra/shared/liyiduo/data_openpi/sampled_10000 \
        --count 10000 \
        --seed 42 \
        --force
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def save_json(path: Path, obj: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Dataset discovery & locators
# ---------------------------------------------------------------------------

def discover_datasets(root: Path) -> list[Path]:
    """Recursively find all LeRobot dataset directories under *root*."""
    datasets: list[Path] = []
    for episodes_file in sorted(root.rglob("meta/episodes.jsonl")):
        dataset_dir = episodes_file.parent.parent
        datasets.append(dataset_dir)
    return datasets


def discover_video_keys(info: dict[str, Any], dataset_dir: Path) -> list[str]:
    keys: list[str] = []
    features = info.get("features", {})
    for feature_key, feature_desc in features.items():
        if isinstance(feature_desc, dict) and feature_desc.get("dtype") == "video":
            if feature_key.startswith("observation.images."):
                keys.append(feature_key)
    if keys:
        return keys

    keys_set: set[str] = set()
    videos_root = dataset_dir / "videos"
    if videos_root.exists():
        for chunk_dir in videos_root.glob("chunk-*"):
            if chunk_dir.is_dir():
                for cam_dir in chunk_dir.iterdir():
                    if cam_dir.is_dir():
                        keys_set.add(cam_dir.name)
    return [f"observation.images.{k}" for k in sorted(keys_set)]


def locate_parquet(dataset_dir: Path, episode_index: int, chunk_size: int) -> Path | None:
    guessed_chunk = episode_index // chunk_size
    guessed = dataset_dir / "data" / f"chunk-{guessed_chunk:03d}" / f"episode_{episode_index:06d}.parquet"
    if guessed.exists():
        return guessed

    matches = list((dataset_dir / "data").glob(f"chunk-*/episode_{episode_index:06d}.parquet"))
    if matches:
        return matches[0]
    return None


def _path_exists_or_is_symlink(p: Path) -> bool:
    return p.exists() or p.is_symlink()


def locate_video(dataset_dir: Path, video_key: str, episode_index: int, chunk_size: int) -> Path | None:
    candidates = [video_key]
    short_name = video_key.removeprefix("observation.images.")
    if short_name != video_key:
        candidates.append(short_name)

    guessed_chunk = episode_index // chunk_size
    for cam_dir_name in candidates:
        guessed = dataset_dir / "videos" / f"chunk-{guessed_chunk:03d}" / cam_dir_name / f"episode_{episode_index:06d}.mp4"
        if _path_exists_or_is_symlink(guessed):
            return guessed

    videos_root = dataset_dir / "videos"
    for cam_dir_name in candidates:
        matches = list(videos_root.glob(f"chunk-*/{cam_dir_name}/episode_{episode_index:06d}.mp4"))
        if matches:
            return matches[0]
    return None


# ---------------------------------------------------------------------------
# Stats aggregation
# ---------------------------------------------------------------------------

def aggregate_stats(episodes_stats: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes_stats:
        return {}

    keys = list(episodes_stats[0].get("stats", {}).keys())
    if not keys:
        return {}

    acc: dict[str, dict[str, Any]] = {}
    for key in keys:
        acc[key] = {"sum": None, "sq_sum": None, "min": None, "max": None, "count": 0}

    for ep_stat in episodes_stats:
        ep_stats = ep_stat.get("stats", {})
        for key in keys:
            if key not in ep_stats:
                continue
            s = ep_stats[key]
            mean_arr = np.array(s["mean"], dtype=np.float64)
            std_arr = np.array(s["std"], dtype=np.float64)
            min_arr = np.array(s["min"], dtype=np.float32)
            max_arr = np.array(s["max"], dtype=np.float32)
            c_val = s.get("count", 0)
            count = int(c_val[0] if isinstance(c_val, list) else c_val)
            if count <= 0:
                continue

            var_arr = std_arr ** 2
            sum_arr = mean_arr * count
            sq_sum_arr = (var_arr + mean_arr ** 2) * count

            slot = acc[key]
            if slot["count"] == 0:
                slot["sum"] = sum_arr
                slot["sq_sum"] = sq_sum_arr
                slot["min"] = min_arr
                slot["max"] = max_arr
            else:
                slot["sum"] += sum_arr
                slot["sq_sum"] += sq_sum_arr
                slot["min"] = np.minimum(slot["min"], min_arr)
                slot["max"] = np.maximum(slot["max"], max_arr)
            slot["count"] += count

    result: dict[str, Any] = {}
    for key, slot in acc.items():
        if slot["count"] <= 0:
            continue
        mean = slot["sum"] / slot["count"]
        var = (slot["sq_sum"] / slot["count"]) - mean ** 2
        var = np.maximum(var, 0.0)
        std = np.sqrt(var)
        result[key] = {
            "mean": mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
            "min": slot["min"].tolist(),
            "max": slot["max"].tolist(),
        }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample & merge episodes from many small LeRobot v2.1 datasets into one."
    )
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Root directory containing many small LeRobot datasets (searched recursively).",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Output merged & sampled dataset root.",
    )
    parser.add_argument(
        "--count", type=int, required=True,
        help="Total number of episodes to sample.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1000,
        help="Chunk size for output dataset pathing (default: 1000).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite output directory if it exists.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    chunk_size = args.chunk_size
    sample_count = args.count

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if output_dir.exists():
        if args.force:
            print(f"[sample-merge] Removing existing output dir: {output_dir}")
            shutil.rmtree(output_dir)
        else:
            raise FileExistsError(
                f"Output already exists: {output_dir}. Use --force to overwrite."
            )

    # ---- Step 1: discover all datasets ----
    print(f"[sample-merge] Discovering datasets under {input_dir} ...")
    dataset_dirs = discover_datasets(input_dir)
    print(f"[sample-merge] Found {len(dataset_dirs)} datasets.")
    if not dataset_dirs:
        raise RuntimeError("No LeRobot datasets found (no meta/episodes.jsonl).")

    # ---- Step 2: build global episode pool ----
    print("[sample-merge] Building global episode pool ...")

    # Each pool entry: (dataset_dir, episode_dict, episode_index, ep_stats_or_None, info, video_keys)
    EpisodeEntry = tuple[Path, dict, int, dict | None, dict, list[str]]
    pool: list[EpisodeEntry] = []

    dataset_infos: dict[str, dict[str, Any]] = {}
    dataset_video_keys: dict[str, list[str]] = {}

    for ds_dir in tqdm(dataset_dirs, desc="loading metadata"):
        meta_dir = ds_dir / "meta"
        info = load_json(meta_dir / "info.json")
        ds_key = str(ds_dir)
        dataset_infos[ds_key] = info
        video_keys = discover_video_keys(info, ds_dir)
        dataset_video_keys[ds_key] = video_keys

        episodes = load_jsonl(meta_dir / "episodes.jsonl")

        ep_stats_map: dict[int, dict[str, Any]] = {}
        ep_stats_path = meta_dir / "episodes_stats.jsonl"
        if ep_stats_path.exists():
            for item in load_jsonl(ep_stats_path):
                ep_stats_map[int(item["episode_index"])] = item

        for ep in episodes:
            old_idx = int(ep.get("episode_index", 0))
            ep_stat = ep_stats_map.get(old_idx)
            pool.append((ds_dir, ep, old_idx, ep_stat, info, video_keys))

    total_available = len(pool)
    print(f"[sample-merge] Total episodes available: {total_available}")

    if sample_count > total_available:
        raise ValueError(
            f"Requested {sample_count} episodes but only {total_available} available."
        )

    # ---- Step 3: uniform random sample ----
    print(f"[sample-merge] Sampling {sample_count} episodes (seed={args.seed}) ...")
    random.seed(args.seed)
    sampled = random.sample(pool, sample_count)

    # ---- Step 4: create output dataset ----
    print("[sample-merge] Preparing output directories ...")
    (output_dir / "meta").mkdir(parents=True, exist_ok=False)

    all_episodes: list[dict[str, Any]] = []
    all_episode_stats: list[dict[str, Any]] = []
    all_tasks: list[str] = []
    task_seen: set[str] = set()
    sampling_map: list[dict[str, Any]] = []

    global_video_keys: list[str] = []
    global_video_keys_seen: set[str] = set()
    total_videos_written = 0

    ref_info: dict[str, Any] | None = None

    print("[sample-merge] Processing sampled episodes ...")
    for new_idx, (ds_dir, old_ep, old_idx, ep_stat, info, video_keys) in tqdm(
        enumerate(sampled), total=sample_count, desc="writing"
    ):
        if ref_info is None:
            ref_info = info

        for vk in video_keys:
            if vk not in global_video_keys_seen:
                global_video_keys_seen.add(vk)
                global_video_keys.append(vk)

        # -- Parquet --
        src_parquet = locate_parquet(ds_dir, old_idx, chunk_size)
        if src_parquet is None:
            print(f"[WARN] Parquet not found: dataset={ds_dir}, episode={old_idx}, skipping.")
            continue

        dst_chunk = new_idx // chunk_size
        dst_parquet_dir = output_dir / "data" / f"chunk-{dst_chunk:03d}"
        dst_parquet_dir.mkdir(parents=True, exist_ok=True)
        dst_parquet = dst_parquet_dir / f"episode_{new_idx:06d}.parquet"

        df = pd.read_parquet(src_parquet)
        if "episode_index" in df.columns:
            df["episode_index"] = new_idx
        else:
            df.insert(0, "episode_index", new_idx)
        df.to_parquet(dst_parquet, index=False)

        # -- Videos --
        for video_key in video_keys:
            src_video = locate_video(ds_dir, video_key, old_idx, chunk_size)
            if src_video is None:
                continue

            dst_video_dir = output_dir / "videos" / f"chunk-{dst_chunk:03d}" / video_key
            dst_video_dir.mkdir(parents=True, exist_ok=True)
            dst_video = dst_video_dir / f"episode_{new_idx:06d}.mp4"

            if src_video.is_symlink():
                link_target = os.readlink(src_video)
                os.symlink(link_target, dst_video)
            else:
                os.symlink(src_video, dst_video)
            total_videos_written += 1

        # -- Episode metadata --
        new_ep = copy.deepcopy(old_ep)
        new_ep["episode_index"] = new_idx
        all_episodes.append(new_ep)

        for task in new_ep.get("tasks", []):
            if isinstance(task, str) and task not in task_seen:
                task_seen.add(task)
                all_tasks.append(task)

        # -- Episode stats --
        if ep_stat is not None:
            st = copy.deepcopy(ep_stat)
            st["episode_index"] = new_idx
            all_episode_stats.append(st)

        # -- Sampling map --
        sampling_map.append({
            "new_index": new_idx,
            "source_dataset": str(ds_dir),
            "source_episode_index": old_idx,
            "source_parquet_path": str(src_parquet),
        })

    # ---- Step 5: write metadata ----
    total_episodes = len(all_episodes)
    total_frames = int(sum(int(ep.get("length", 0)) for ep in all_episodes))

    print("[sample-merge] Writing metadata files ...")
    meta_out = output_dir / "meta"

    # tasks.jsonl
    tasks_jsonl = [{"task_index": i, "task": task} for i, task in enumerate(all_tasks)]
    save_jsonl(meta_out / "tasks.jsonl", tasks_jsonl)

    # episodes.jsonl
    all_episodes.sort(key=lambda x: int(x["episode_index"]))
    save_jsonl(meta_out / "episodes.jsonl", all_episodes)

    # episodes_stats.jsonl
    if all_episode_stats:
        all_episode_stats.sort(key=lambda x: int(x["episode_index"]))
        save_jsonl(meta_out / "episodes_stats.jsonl", all_episode_stats)

    # stats.json
    merged_stats = aggregate_stats(all_episode_stats) if all_episode_stats else {}
    save_json(meta_out / "stats.json", merged_stats)

    # info.json
    if ref_info is None:
        ref_info = {}
    base_info = copy.deepcopy(ref_info)
    base_info["total_episodes"] = total_episodes
    base_info["total_frames"] = total_frames
    base_info["total_tasks"] = len(tasks_jsonl)
    base_info["total_videos"] = total_videos_written
    base_info["chunks_size"] = chunk_size
    base_info["total_chunks"] = math.ceil(total_episodes / chunk_size) if total_episodes > 0 else 0
    base_info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    base_info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    save_json(meta_out / "info.json", base_info)

    # _sampling_map.json
    sampling_meta = {
        "source_root": str(input_dir),
        "total_source_datasets": len(dataset_dirs),
        "total_source_episodes": total_available,
        "sample_count": sample_count,
        "seed": args.seed,
        "output_dataset": str(output_dir),
        "last_updated": time.ctime(),
        "mapping": sampling_map,
    }
    save_json(meta_out / "_sampling_map.json", sampling_meta)

    print("=" * 72)
    print("[sample-merge] Done.")
    print(f"[sample-merge] Output     : {output_dir}")
    print(f"[sample-merge] Datasets   : {len(dataset_dirs)} discovered, episodes pooled: {total_available}")
    print(f"[sample-merge] Sampled    : {total_episodes} episodes")
    print(f"[sample-merge] Frames     : {total_frames}")
    print(f"[sample-merge] Videos     : {total_videos_written}")
    print(f"[sample-merge] Tasks      : {len(tasks_jsonl)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
