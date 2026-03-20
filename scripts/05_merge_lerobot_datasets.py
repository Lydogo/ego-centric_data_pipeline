#!/usr/bin/env python3
"""
Merge multiple LeRobot v2.1 datasets into one dataset without touching source datasets.

Key behavior:
1. Keep source datasets unchanged.
2. Reindex episodes continuously from 0..N-1 in output.
3. Rewrite parquet files so internal `episode_index` column matches new index.
4. Symlink (or copy) video files to save storage.
5. Regenerate metadata under `meta/`:
   - info.json
   - tasks.jsonl
   - episodes.jsonl
   - episodes_stats.jsonl (if available)
   - stats.json (aggregated from episodes_stats when available)
   - _internal_script_state.json (merge provenance)
   - _merge_map.json (detailed episode-level mapping)

Example:
python /cpfs_infra/shared/linjingxi/ljx_ws/openpi/scripts/merge_lerobot_datasets.py \
  --input-dirs \
    /cpfs_infra/shared/linjingxi/data/lerobot_datasets/fold_box_teleop_sampled_400_v3 \
    /cpfs_infra/shared/linjingxi/data/lerobot_datasets/fold_box_umi_sampled_600 \
  --output-dir /cpfs_infra/shared/linjingxi/data/lerobot_datasets/fold_box_teleop400_v3_umi600_merged \
  --force
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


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


def discover_video_keys(info: dict[str, Any], dataset_dir: Path) -> list[str]:
    keys: list[str] = []
    features = info.get("features", {})
    for feature_key, feature_desc in features.items():
        if isinstance(feature_desc, dict) and feature_desc.get("dtype") == "video":
            if feature_key.startswith("observation.images."):
                keys.append(feature_key)
    if keys:
        return keys

    # Fallback from filesystem when features are incomplete.
    keys_set: set[str] = set()
    videos_root = dataset_dir / "videos"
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

    # Fallback: scan all chunks.
    matches = list((dataset_dir / "data").glob(f"chunk-*/episode_{episode_index:06d}.parquet"))
    if matches:
        return matches[0]
    return None


def _path_exists_or_is_symlink(p: Path) -> bool:
    return p.exists() or p.is_symlink()


def locate_video(dataset_dir: Path, video_key: str, episode_index: int, chunk_size: int) -> Path | None:
    # Some datasets store dir name as "observation.images.cam_high",
    # others as "cam_high". Support both.
    candidates = [video_key]
    short_name = video_key.removeprefix("observation.images.")
    if short_name != video_key:
        candidates.append(short_name)

    guessed_chunk = episode_index // chunk_size
    for cam_dir_name in candidates:
        guessed = dataset_dir / "videos" / f"chunk-{guessed_chunk:03d}" / cam_dir_name / f"episode_{episode_index:06d}.mp4"
        if _path_exists_or_is_symlink(guessed):
            return guessed

    # Fallback: scan all chunks for either naming style.
    videos_root = dataset_dir / "videos"
    for cam_dir_name in candidates:
        matches = list(videos_root.glob(f"chunk-*/{cam_dir_name}/episode_{episode_index:06d}.mp4"))
        if matches:
            return matches[0]
    return None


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
            sq_sum_arr = (var_arr + mean_arr**2) * count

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
        var = (slot["sq_sum"] / slot["count"]) - mean**2
        var = np.maximum(var, 0.0)
        std = np.sqrt(var)
        result[key] = {
            "mean": mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
            "min": slot["min"].tolist(),
            "max": slot["max"].tolist(),
        }
    return result


def load_sampling_origin(meta_dir: Path) -> dict[int, dict[str, Any]]:
    """Load mapping old_idx -> origin info from _sampling_map.json when present."""
    sampling_map_path = meta_dir / "_sampling_map.json"
    if not sampling_map_path.exists():
        return {}

    data = load_json(sampling_map_path)
    mapping = data.get("mapping", [])
    origin: dict[int, dict[str, Any]] = {}
    for item in mapping:
        try:
            new_index = int(item["new_index"])
            origin[new_index] = item
        except Exception:
            continue
    return origin


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge multiple LeRobot v2.1 datasets.")
    parser.add_argument(
        "--input-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="Input LeRobot dataset roots to merge in order.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output merged dataset root.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Chunk size used for output dataset pathing (default: 1000).",
    )
    parser.add_argument(
        "--copy-videos",
        action="store_true",
        help="Copy videos instead of creating symlinks.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output directory if it exists.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_dirs = [d.resolve() for d in args.input_dirs]
    output_dir = args.output_dir.resolve()
    chunk_size = args.chunk_size
    copy_videos = args.copy_videos

    if len(input_dirs) < 2:
        raise ValueError("Please provide at least 2 input datasets via --input-dirs.")

    for d in input_dirs:
        if not d.exists():
            raise FileNotFoundError(f"Input dataset not found: {d}")
        if not (d / "meta" / "episodes.jsonl").exists():
            raise FileNotFoundError(f"Missing meta/episodes.jsonl in: {d}")
        if not (d / "meta" / "info.json").exists():
            raise FileNotFoundError(f"Missing meta/info.json in: {d}")

    if output_dir.exists():
        if args.force:
            print(f"[merge] Removing existing output dir: {output_dir}")
            shutil.rmtree(output_dir)
        else:
            raise FileExistsError(f"Output already exists: {output_dir}. Use --force to overwrite.")

    # Avoid writing inside input directory by mistake.
    for src in input_dirs:
        if output_dir == src or src in output_dir.parents:
            raise ValueError(f"Output dir must not be inside input dataset: {src}")

    print("[merge] Preparing output directories...")
    (output_dir / "meta").mkdir(parents=True, exist_ok=False)

    all_episodes: list[dict[str, Any]] = []
    all_episode_stats: list[dict[str, Any]] = []
    all_tasks: list[str] = []
    task_seen: set[str] = set()
    merge_map: list[dict[str, Any]] = []
    dataset_ranges: list[dict[str, Any]] = []
    source_dirs: list[str] = []

    info_refs: list[dict[str, Any]] = []
    global_video_keys: list[str] = []
    global_video_keys_seen: set[str] = set()
    total_videos_written = 0
    next_index = 0

    for src_dir in input_dirs:
        print(f"[merge] Loading metadata: {src_dir}")
        source_dirs.append(str(src_dir))
        meta_dir = src_dir / "meta"
        info = load_json(meta_dir / "info.json")
        info_refs.append(info)

        source_video_keys = discover_video_keys(info, src_dir)
        for key in source_video_keys:
            if key not in global_video_keys_seen:
                global_video_keys_seen.add(key)
                global_video_keys.append(key)

        tasks_path = meta_dir / "tasks.jsonl"
        if tasks_path.exists():
            for item in load_jsonl(tasks_path):
                task = item.get("task")
                if isinstance(task, str) and task not in task_seen:
                    task_seen.add(task)
                    all_tasks.append(task)

        episodes = load_jsonl(meta_dir / "episodes.jsonl")
        episodes.sort(key=lambda x: int(x.get("episode_index", 0)))

        ep_stats_map: dict[int, dict[str, Any]] = {}
        ep_stats_path = meta_dir / "episodes_stats.jsonl"
        if ep_stats_path.exists():
            for item in load_jsonl(ep_stats_path):
                ep_stats_map[int(item["episode_index"])] = item

        origin_map = load_sampling_origin(meta_dir)

        start_idx = next_index
        print(f"[merge] Merging {len(episodes)} episodes from {src_dir.name} ...")
        for ep in tqdm(episodes, desc=f"merge {src_dir.name}", leave=False):
            old_idx = int(ep["episode_index"])
            new_idx = next_index

            src_parquet = locate_parquet(src_dir, old_idx, chunk_size)
            if src_parquet is None:
                raise FileNotFoundError(
                    f"Cannot locate parquet for episode {old_idx} in {src_dir}."
                )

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

            # Video files.
            for video_key in source_video_keys:
                src_video = locate_video(src_dir, video_key, old_idx, chunk_size)
                if src_video is None:
                    continue
                # Use the canonical v2.1 video key directory naming.
                dst_video_dir = output_dir / "videos" / f"chunk-{dst_chunk:03d}" / video_key
                dst_video_dir.mkdir(parents=True, exist_ok=True)
                dst_video = dst_video_dir / f"episode_{new_idx:06d}.mp4"
                if copy_videos:
                    if src_video.is_symlink():
                        real = src_video.resolve()
                        if real.exists():
                            shutil.copy2(real, dst_video)
                        else:
                            link_target = os.readlink(src_video)
                            os.symlink(link_target, dst_video)
                    else:
                        shutil.copy2(src_video, dst_video)
                else:
                    if src_video.is_symlink():
                        link_target = os.readlink(src_video)
                        os.symlink(link_target, dst_video)
                    else:
                        os.symlink(src_video, dst_video)
                total_videos_written += 1

            new_ep = copy.deepcopy(ep)
            new_ep["episode_index"] = new_idx
            all_episodes.append(new_ep)
            for task in new_ep.get("tasks", []):
                if isinstance(task, str) and task not in task_seen:
                    task_seen.add(task)
                    all_tasks.append(task)

            if old_idx in ep_stats_map:
                st = copy.deepcopy(ep_stats_map[old_idx])
                st["episode_index"] = new_idx
                all_episode_stats.append(st)

            mapping_entry: dict[str, Any] = {
                "new_index": new_idx,
                "source_dataset": str(src_dir),
                "source_episode_index": old_idx,
                "source_parquet_path": str(src_parquet),
            }
            origin = origin_map.get(old_idx)
            if origin is not None:
                mapping_entry["original_index"] = origin.get("original_index", old_idx)
                mapping_entry["original_dataset"] = origin.get("original_dataset", str(src_dir))
                mapping_entry["original_parquet_path"] = origin.get(
                    "original_parquet_path", str(src_parquet)
                )
            merge_map.append(mapping_entry)

            next_index += 1

        count = next_index - start_idx
        dataset_ranges.append(
            {
                "dir": str(src_dir),
                "start_episode": start_idx,
                "end_episode": (next_index - 1) if count > 0 else (start_idx - 1),
                "count": count,
            }
        )

    total_episodes = len(all_episodes)
    total_frames = int(sum(int(ep.get("length", 0)) for ep in all_episodes))

    print("[merge] Writing metadata files...")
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
    base_info = copy.deepcopy(info_refs[0])
    base_info["total_episodes"] = total_episodes
    base_info["total_frames"] = total_frames
    base_info["total_tasks"] = len(tasks_jsonl)
    base_info["total_videos"] = total_videos_written
    base_info["chunks_size"] = chunk_size
    base_info["total_chunks"] = math.ceil(total_episodes / chunk_size) if total_episodes > 0 else 0
    base_info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    base_info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    save_json(meta_out / "info.json", base_info)

    # internal script state (provenance, compatible style).
    internal_state = {
        "source_raw_dirs": source_dirs,
        "dataset_ranges": dataset_ranges,
        "last_updated": time.ctime(),
        "total_episodes": total_episodes,
    }
    save_json(meta_out / "_internal_script_state.json", internal_state)

    # detailed merge mapping.
    merge_meta = {
        "source_datasets": source_dirs,
        "output_dataset": str(output_dir),
        "total_episodes": total_episodes,
        "chunk_size": chunk_size,
        "video_mode": "copy" if copy_videos else "symlink",
        "mapping": merge_map,
    }
    save_json(meta_out / "_merge_map.json", merge_meta)

    print("=" * 72)
    print("[merge] Done.")
    print(f"[merge] Output: {output_dir}")
    print(f"[merge] Episodes: {total_episodes}")
    print(f"[merge] Frames: {total_frames}")
    print(f"[merge] Videos linked/copied: {total_videos_written}")
    print(f"[merge] Tasks: {len(tasks_jsonl)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
