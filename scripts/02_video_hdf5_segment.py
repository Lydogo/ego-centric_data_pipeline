"""
按 `segments_description.json` 将整段视频与 `tracking_pose.h5` 同步切分为多个 episode。

脚本流程：
1. 读取片段标注，并将 `HH:MM:SS` 时间转为秒。
2. 读取完整视频元信息，按视频帧范围切出每个 episode 的视频片段。
3. 为每个视频帧在动作时间轴中做最近邻匹配，生成动作采样索引。
4. 按索引从完整 `tracking_pose.h5` 中采样 body / hand / head 数据。
5. 写出新的 episode H5，并在文件属性中写入任务提示词。
"""

import json
import os
import re
import subprocess
from dataclasses import dataclass

import h5py
import numpy as np

@dataclass(frozen=True)
class Segment:
    """
        片段描述数据类
    """
    id: int
    start_s: float
    end_s: float
    atomic_action: str
    action_description: str
    action_description_en: str
    interacting_hand: str
    target_object_class: str | None

    @property
    def is_idle(self) -> bool:
        return self.atomic_action == "Idle"

    @property
    def is_inspect(self) -> bool:
        return self.atomic_action == "Inspect"

def parse_hhmmss_to_seconds(text: str) -> float:
    """
        Args:
            text: 时间字符串，格式为 "HH:MM:SS"
        Returns:
            float: 时间戳，单位为秒
    """
    hours, minutes, seconds = map(int, text.split(":"))
    return hours * 3600 + minutes * 60 + seconds

def load_segments_from_json(seg_json_path: str) -> list[Segment]:
    """
        Args:
            seg_json_path: 片段描述 JSON 文件路径
        Returns:
            list[Segment]: 片段列表
    """
    with open(seg_json_path, "r", encoding="utf-8") as f:
        raw_segments = json.load(f)

    return [
        Segment(
            id=seg["id"],
            # 转为秒
            start_s=parse_hhmmss_to_seconds(seg["start_timestamp"]),
            end_s=parse_hhmmss_to_seconds(seg["end_timestamp"]),
            atomic_action=seg["atomic_action"],
            action_description=seg["action_description"],
            action_description_en=seg["action_description_en"],
            interacting_hand=seg["interacting_hand"],
            target_object_class=seg["target_object_class"],
        )
        for seg in raw_segments
    ]

@dataclass(frozen=True)
class FullVideoMeta:
    """
        完整视频元信息
    """
    fps: float
    num_frames: int

    @property
    def timestamps(self) -> np.ndarray:
        """
            Returns:
                np.ndarray: 时间戳序列
        """
        return np.arange(self.num_frames, dtype=np.float64) / self.fps

@dataclass
class FullActionH5Buffer:
    """
        完整动作 H5 缓冲区（仅含左右手）
    """
    left_positions: np.ndarray
    left_orientations: np.ndarray
    right_positions: np.ndarray
    right_orientations: np.ndarray
    hand_timestamps: np.ndarray

    @property
    def timestamps(self) -> np.ndarray:
        """
            Returns:
                np.ndarray: 时间戳序列（与 hand_timestamps 等价）
        """
        return self.hand_timestamps

def load_full_action_h5(h5_path: str) -> FullActionH5Buffer:
    with h5py.File(h5_path, "r") as f:
        left_positions = f["hand"]["left_positions"][:]
        left_orientations = f["hand"]["left_orientations"][:]
        right_positions = f["hand"]["right_positions"][:]
        right_orientations = f["hand"]["right_orientations"][:]
        hand_timestamps = f["hand"]["timestamps"][:]

    return FullActionH5Buffer(
        left_positions=left_positions,
        left_orientations=left_orientations,
        right_positions=right_positions,
        right_orientations=right_orientations,
        hand_timestamps=hand_timestamps,
    )

def load_full_video_meta(full_video_path: str) -> FullVideoMeta:
    """
        Args:
            full_video_path: 视频路径
        Returns:
            FullVideoMeta: 视频元信息
    """
    # 使用 ffprobe 获取视频元信息
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=avg_frame_rate,nb_read_frames",
        "-of", "json",
        full_video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)["streams"][0]

    num, den = map(int, info["avg_frame_rate"].split("/"))
    fps = num / den
    num_frames = int(info["nb_read_frames"])
    return FullVideoMeta(fps=fps, num_frames=num_frames)

def locate_clip_video_frame_range(seg: Segment, full_video_meta: FullVideoMeta) -> tuple[int, int]:
    """
        Args:
            seg: 片段
            full_video_meta: 完整视频元信息
        Returns:
            tuple[int, int]: 片段开始和结束的视频帧索引（已经过左开右闭处理）
    """
    video_timestamps = full_video_meta.timestamps
    start_index = int(np.searchsorted(video_timestamps, seg.start_s, side="left"))
    end_index = int(np.searchsorted(video_timestamps, seg.end_s, side="left"))
    return start_index, end_index

def _find_nearest_action_timestamp_index(action_timestamps:np.ndarray, video_timestamp:float) -> int:
    """
        Args:
            action_timestamps: 动作时间戳序列（arr）
            video_timestamp: 视频时间戳（单个时刻）
        Returns:
            int: 最近的动作时间戳索引（单个时刻）
    """
    # 把 video_timestamp 插入到有序列表中的位置（最后返回的不是这个位置）
    idx = int(np.searchsorted(action_timestamps, video_timestamp, side="left"))

    # 边界处理
    if idx <= 0:
        return 0
    if idx >= len(action_timestamps):
        return len(action_timestamps) - 1

    # 左右邻居索引
    left_idx = idx - 1
    right_idx = idx

    # 左右邻居距离
    left_dist = abs(video_timestamp - action_timestamps[left_idx])
    right_dist = abs(video_timestamp - action_timestamps[right_idx])

    # 对比
    if left_dist >= right_dist:
        return right_idx
    return left_idx

def build_action_indices(clip_video_timestamps:np.ndarray, full_action_timestamps:np.ndarray) -> np.ndarray:
    """
    Args:
        clip_video_timestamps: 剪辑视频时间戳序列（list）
        full_action_timestamps: 完整动作时间戳序列（list）
    Returns:
        np.ndarray: 剪辑视频时间戳序列对应的完整动作时间戳序列索引（list）
    """
    return np.array(
        [_find_nearest_action_timestamp_index(action_timestamps=full_action_timestamps, video_timestamp=t) for t in clip_video_timestamps],
        dtype=np.int64
    )


def clip_video_by_indices(
        input_file: str,
        output_file: str,
        start_index: int,
        end_index: int,
        *,
        target_fps: float | None = None,
    ) -> None:
    """
        Args:
            input_file: 输入视频文件路径
            output_file: 输出视频文件路径
            start_index: 剪辑视频开始帧索引
            end_index: 剪辑视频结束帧索引
            target_fps: 目标帧率。指定时将 PTS 按目标帧率重置并消除 B 帧，
                         实现帧率变速（总帧数不变，时长按比例缩短）。
        Returns:
            None
        使用 ffmpeg ，根据片段定位精确时间戳剪辑视频
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    if end_index <= start_index:
        raise ValueError(f"empty clip for start_index {start_index} and end_index {end_index}")

    select_expr = f"select='between(n\\,{start_index}\\,{end_index - 1})'"
    if target_fps is not None:
        vf = f"{select_expr},setpts=N/{target_fps}/TB"
        codec_args = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-bf", "0"]
        rate_args = ["-r", str(target_fps)]
    else:
        vf = f"{select_expr},setpts=N/FRAME_RATE/TB"
        codec_args = ["-c:v", "libx264"]
        rate_args = []

    cmd = ["ffmpeg", "-y", "-i", input_file, "-vf", vf, "-an", *codec_args, *rate_args, output_file]
    subprocess.run(cmd, check=True)

def clip_action_by_indices(
    input_full_action_h5_buffer:FullActionH5Buffer,
    output_file: str,
    clip_action_indices:np.ndarray,
    ) -> None:
    """
        Args:
            input_full_action_h5_buffer: 完整动作 H5 缓冲区
            output_file: 输出文件路径
            clip_action_indices: 剪辑动作索引
        Returns:
            None
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    if clip_action_indices.size == 0:
        raise ValueError("clip_action_indices is empty")

    sampled_hand_timestamps = input_full_action_h5_buffer.hand_timestamps[clip_action_indices]

    # 每个片段单独成文件时，将时间戳平移到从 0 开始。
    sampled_hand_timestamps = sampled_hand_timestamps - sampled_hand_timestamps[0]

    groups = {
        "hand": {
            "left_positions": input_full_action_h5_buffer.left_positions[clip_action_indices],
            "left_orientations": input_full_action_h5_buffer.left_orientations[clip_action_indices],
            "right_positions": input_full_action_h5_buffer.right_positions[clip_action_indices],
            "right_orientations": input_full_action_h5_buffer.right_orientations[clip_action_indices],
            "timestamps": sampled_hand_timestamps,
        },
    }

    compress = dict[str, str | int](compression="gzip", compression_opts=4)
    with h5py.File(output_file, "w") as f:
        for group_name, datasets in groups.items():
            g = f.create_group(group_name)
            for key, arr in datasets.items():
                g.create_dataset(key, data=arr, **compress)

def insert_task_prompt_into_h5(
    task_prompt: str,
    h5_file: str,
    ) -> None:
    """
        Args:
            task_prompt: 任务提示词
            h5_file: 输入 H5 文件路径
        Returns:
            None
    """
    with h5py.File(h5_file, "a") as f:
        f.attrs["task_prompt"] = task_prompt


# 用于幂等去重的旧/新前缀正则:
#   旧格式: "quality_level: A; ..."
#   新格式: "quality: 5; skill: ...; hand: ...; target_object: ...; type: human; ..."
_OLD_QUALITY_LEVEL_RE = re.compile(
    r"^\s*quality_level\s*:\s*[ABC]\s*;\s*",
    flags=re.IGNORECASE,
)
_NEW_PROMPT_PREFIX_RE = re.compile(
    r"^\s*"
    r"(?:quality\s*:\s*\d\s*;\s*)?"
    r"(?:skill\s*:\s*[^;]+;\s*)?"
    r"(?:hand\s*:\s*[^;]+;\s*)?"
    r"(?:target_object\s*:\s*[^;]+;\s*)?"
    r"(?:type\s*:\s*[^;]+;\s*)?",
    flags=re.IGNORECASE,
)


def build_task_prompt(seg: "Segment", quality: int | None) -> str:
    """
    构建带结构化前缀的 task prompt，最终格式形如:
        quality: 0~5; skill: Hover; hand: both; target_object: shelf; type: human; <action_description_en>

    字段约定:
      - quality        : 0~5 数值, 由质检总分映射 (见 quality_filter.score_to_quality)
                         为 None 时省略该字段
      - skill          : 来自 atomic_action
      - hand           : 来自 interacting_hand (例如 left_hand / right_hand / both / none)
      - target_object  : 来自 target_object_class, 为 null 时写作 "none"
      - type           : 默认词条 "human"

    若原 prompt 已带前缀(重复跑管线), 会先去重后再写入, 保证幂等。
    """
    base = str(seg.action_description_en or "").strip()
    base = _OLD_QUALITY_LEVEL_RE.sub("", base)
    base = _NEW_PROMPT_PREFIX_RE.sub("", base).lstrip()

    target_object = seg.target_object_class if seg.target_object_class else "none"

    fields: list[str] = []
    if quality is not None:
        fields.append(f"quality: {int(quality)}")
    fields.append(f"skill: {seg.atomic_action}")
    fields.append(f"hand: {seg.interacting_hand}")
    fields.append(f"target_object: {target_object}")
    fields.append("type: human")

    return "; ".join(fields) + "; " + base

def run_segment_pipeline(
    json_path: str,
    full_video_path: str,
    full_action_h5_path: str,
    output_video_dir: str,
    output_action_dir: str,
    *,
    skip_idle: bool = False,
    skip_inspect: bool = False,
    target_fps: float | None = None,
    quality: int | None = None,
) -> None:
    """
        Args:
            json_path: 片段描述 JSON 文件路径
            full_video_path: 完整视频文件路径
            full_action_h5_path: 完整动作 H5 文件路径
            output_video_dir: 输出视频目录
            output_action_dir: 输出动作 H5 目录
            skip_idle: 是否跳过 Idle 片段
            skip_inspect: 是否跳过 Inspect 片段
            target_fps: 目标帧率。当源视频帧率低于此值时，在切分时一并完成帧率转换。
        Returns:
            None
    """
    segs = load_segments_from_json(json_path)
    if skip_idle:
        segs = [seg for seg in segs if not seg.is_idle]
    if skip_inspect:
        segs = [seg for seg in segs if not seg.is_inspect]

    import shutil
    action_parquets_dir = os.path.join(os.path.dirname(output_action_dir), "action_parquets")
    for d in (output_video_dir, output_action_dir, action_parquets_dir):
        if os.path.isdir(d):
            shutil.rmtree(d)

    print(f"过滤后剩余 {len(segs)} 个片段 (原始 {len(load_segments_from_json(json_path))} 个)")

    full_video_meta = load_full_video_meta(full_video_path) # 大约花费 3s
    full_action_h5_buffer = load_full_action_h5(full_action_h5_path)

    effective_target_fps: float | None = None
    if target_fps is not None and full_video_meta.fps < target_fps - 0.5:
        effective_target_fps = target_fps
        print(f"帧率转换: {full_video_meta.fps:.2f}fps → {target_fps:.0f}fps (切分时一并完成, ultrafast 重编码, 消除 B 帧)")
    elif target_fps is not None:
        print(f"无需帧率转换 (源帧率 {full_video_meta.fps:.2f}, 目标 {target_fps:.0f}fps)")

    for seg in segs:
        # 获取剪辑视频的开始和结束帧索引
        video_start_index, video_end_index = locate_clip_video_frame_range(seg, full_video_meta)

        # 剪辑视频
        clip_video_by_indices(
            input_file=full_video_path,
            output_file=os.path.join(output_video_dir, f"episode_{seg.id}.mp4"),
            start_index=video_start_index,
            end_index=video_end_index,
            target_fps=effective_target_fps,
        )
        print(f"clipped video {seg.id} from {video_start_index} to {video_end_index}")

        # 获取剪辑视频的时间戳序列，用于构建动作索引
        clip_video_timestamps: np.ndarray = full_video_meta.timestamps[video_start_index:video_end_index]
        if clip_video_timestamps.size == 0:
            raise ValueError(f"empty clip_video_timestamps for seg {seg.id}")
        print(clip_video_timestamps[0], clip_video_timestamps[-1])

        # 构建clip动作索引
        clip_action_indices = build_action_indices(
            clip_video_timestamps,
            full_action_timestamps=full_action_h5_buffer.timestamps,
        )
        if len(clip_action_indices) != video_end_index - video_start_index:
            raise ValueError(f"clip_action_indices length {len(clip_action_indices)} is not equal to video_frames_length {video_end_index - video_start_index} for seg {seg.id}")

        # 剪辑动作
        output_action_h5 = os.path.join(output_action_dir, f"episode_{seg.id}.h5")
        clip_action_by_indices(
            input_full_action_h5_buffer=full_action_h5_buffer,
            output_file=output_action_h5,
            clip_action_indices=clip_action_indices,
        )
        print(f"clipped action {seg.id} from {clip_action_indices[0]} to {clip_action_indices[-1]}")

        # 插入任务提示词
        task_prompt = build_task_prompt(seg=seg, quality=quality)
        insert_task_prompt_into_h5(
            task_prompt=task_prompt,
            h5_file=output_action_h5,
        )
        print(f"inserted task prompt into episode_{seg.id}.h5")

def _find_file(directory: str, prefix: str, suffix: str) -> str | None:
    """在目录下查找以 prefix 开头、suffix 结尾的文件。"""
    import glob as _glob
    matches = sorted(_glob.glob(os.path.join(directory, f"{prefix}*{suffix}")))
    return matches[0] if matches else None


def main():
    import argparse
    import time

    parser = argparse.ArgumentParser(
        description="按片段标注将视频与动作 H5 同步切分为多个 episode",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s example/
  %(prog)s example/ --skip-idle --skip-inspect
        """,
    )
    parser.add_argument("data_dir", help="数据采集文件夹 (如 example/)")
    parser.add_argument("segments_dir", help="中间产物输出目录 (如 output/_segments)")
    parser.add_argument("--middle-dir", required=True, help="Step 1 中间产物目录 (含 tracking_pose.h5 和 Undistorted*.mp4)")
    parser.add_argument("--skip-idle", action="store_true", help="跳过 Idle 片段")
    parser.add_argument("--skip-inspect", action="store_true", help="跳过 Inspect 片段")
    parser.add_argument("--target-fps", type=float, default=None,
                        help="目标帧率: 低于此帧率的视频将在切分时一并完成帧率转换 (总帧数不变, 时长按比例缩短)")
    parser.add_argument("--quality", type=int, choices=[0, 1, 2, 3, 4, 5], default=None,
                        help="质量等级 (0~5), 写入 task_prompt 头部 quality 字段; 不指定则省略 quality 字段")
    args = parser.parse_args()

    import sys
    data_dir = os.path.abspath(args.data_dir)
    middle_dir = os.path.abspath(args.middle_dir)

    json_path = _find_file(data_dir, "Right_CameraRecord", ".json")
    if json_path is None:
        print(f"错误: 在 {data_dir} 下未找到 Right_CameraRecord*.json", file=sys.stderr)
        sys.exit(1)

    full_video_path = _find_file(middle_dir, "Undistorted", ".mp4")
    if full_video_path is None:
        print(f"错误: 在 {middle_dir} 下未找到 Undistorted*.mp4", file=sys.stderr)
        sys.exit(1)

    full_action_h5_path = os.path.join(middle_dir, "tracking_pose.h5")
    if not os.path.isfile(full_action_h5_path):
        print(f"错误: 未找到 {full_action_h5_path}", file=sys.stderr)
        sys.exit(1)

    output_video_dir = os.path.join(args.segments_dir, "video")
    output_action_dir = os.path.join(args.segments_dir, "action")

    print(f"片段标注: {json_path}")
    print(f"输入视频: {full_video_path}")
    print(f"输入动作: {full_action_h5_path}")
    print(f"输出视频: {output_video_dir}")
    print(f"输出动作: {output_action_dir}")

    start_time = time.time()
    run_segment_pipeline(
        json_path=json_path,
        full_video_path=full_video_path,
        full_action_h5_path=full_action_h5_path,
        output_video_dir=output_video_dir,
        output_action_dir=output_action_dir,
        skip_idle=args.skip_idle,
        skip_inspect=args.skip_inspect,
        target_fps=args.target_fps,
        quality=args.quality,
    )
    print(f"总耗时: {time.time() - start_time:.2f} 秒")


if __name__ == "__main__":
    main()