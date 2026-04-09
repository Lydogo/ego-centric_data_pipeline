#!/usr/bin/env python3
"""
将 trackingData TXT 文件（JSON Lines 格式）解析为 HDF5：
  - body_pose.h5    (24 个身体关节)
  - hand_pose.h5    (左右手各 26 个关节)
  - head_pose.h5    (头部 pose)
  - tracking_pose.h5 (完整合并文件，含 head/body/hand 三个 group)

处理步骤:
  1. 逐行解析 JSON，跳过首行元数据（含 SN、相机参数等）
  2. 字符串 pose → float 数组 (x, y, z, qx, qy, qz, qw)
  3. 坐标归零：以第一帧为原点，对所有位置做平移
  4. 去除 SN / RGBcamera / TrackerState / appState / Controller / Input 等内部字段
  5. 时间戳：timeStampNs 转为相对秒（从第一个数据帧开始计时）
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


BODY_JOINT_COUNT = 24
HAND_JOINT_COUNT = 26

_ZERO_POSE_7 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _parse_pose_fast(pose_str: str) -> tuple:
    """将 'x,y,z,qx,qy,qz,qw' 解析为 7-float tuple，无 numpy 开销。"""
    vals = pose_str.split(",")
    return (
        float(vals[0]), float(vals[1]), float(vals[2]),
        float(vals[3]), float(vals[4]), float(vals[5]), float(vals[6]),
    )


def load_tracking_txt(filepath: str):
    """
    读取 trackingData TXT 文件，直接收集为 flat float 列表，
    最后一次性转为 numpy 数组，避免逐元素创建小数组。
    """
    timestamps_ns: list[int] = []

    # flat 列表：每帧追加 7 个 float (x,y,z,qx,qy,qz,qw)
    head_flat: list[float] = []

    # 每帧追加 24*7 个 float
    body_flat: list[float] = []

    # 每帧追加 26*7 个 float；None 帧记录索引后填充
    left_flat: list[float] = []
    right_flat: list[float] = []
    left_none_indices: list[int] = []
    right_none_indices: list[int] = []

    frame_idx = 0

    with open(filepath, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            data = json.loads(raw)

            if "SN" in data or "RGBcamera_Intrinsics" in data \
                    or "notice" in data or "cameraExtrinsics" in data:
                continue

            ts = data.get("timeStampNs")
            if ts is None:
                continue

            timestamps_ns.append(ts)

            # ---- Head ----
            head_info = data.get("Head")
            if head_info:
                pose_str = head_info.get("pose", "")
                if pose_str:
                    head_flat.extend(_parse_pose_fast(pose_str))
                else:
                    head_flat.extend(_ZERO_POSE_7)
            else:
                head_flat.extend(_ZERO_POSE_7)

            # ---- Body (24 joints × 7) ----
            body_info = data.get("Body")
            joints = body_info.get("joints", []) if body_info else []
            n_parsed = 0
            for j in joints:
                if n_parsed >= BODY_JOINT_COUNT:
                    break
                p_str = j.get("p", "")
                if p_str:
                    body_flat.extend(_parse_pose_fast(p_str))
                else:
                    body_flat.extend(_ZERO_POSE_7)
                n_parsed += 1
            for _ in range(BODY_JOINT_COUNT - n_parsed):
                body_flat.extend(_ZERO_POSE_7)

            # ---- Hands (26 joints × 7 each) ----
            hand_info = data.get("Hand", {})
            for side_key, flat, none_idx in (
                ("leftHand", left_flat, left_none_indices),
                ("rightHand", right_flat, right_none_indices),
            ):
                side = hand_info.get(side_key, {})
                locs = side.get("HandJointLocations", [])
                if locs:
                    hp = 0
                    for jt in locs:
                        if hp >= HAND_JOINT_COUNT:
                            break
                        p_str = jt.get("p", "")
                        if p_str:
                            flat.extend(_parse_pose_fast(p_str))
                        else:
                            flat.extend(_ZERO_POSE_7)
                        hp += 1
                    for _ in range(HAND_JOINT_COUNT - hp):
                        flat.extend(_ZERO_POSE_7)
                else:
                    none_idx.append(frame_idx)
                    flat.extend(_ZERO_POSE_7 * HAND_JOINT_COUNT)

            frame_idx += 1

    n = frame_idx
    if n == 0:
        return timestamps_ns, None, None, None, None, None, None

    # 一次性 reshape
    head = np.array(head_flat, dtype=np.float64).reshape(n, 7)
    head_pos = head[:, :3].copy()
    head_ori = head[:, 3:].copy()

    body = np.array(body_flat, dtype=np.float64).reshape(n, BODY_JOINT_COUNT, 7)
    body_pos = body[:, :, :3].copy()
    body_ori = body[:, :, 3:].copy()

    left = np.array(left_flat, dtype=np.float64).reshape(n, HAND_JOINT_COUNT, 7)
    right = np.array(right_flat, dtype=np.float64).reshape(n, HAND_JOINT_COUNT, 7)

    # None 帧前向填充
    for none_indices, arr in ((left_none_indices, left), (right_none_indices, right)):
        for idx in none_indices:
            if idx > 0:
                arr[idx] = arr[idx - 1]

    left_pos = left[:, :, :3].copy()
    left_ori = left[:, :, 3:].copy()
    right_pos = right[:, :, :3].copy()
    right_ori = right[:, :, 3:].copy()

    return timestamps_ns, head_pos, head_ori, body_pos, body_ori, \
        (left_pos, left_ori), (right_pos, right_ori)


def zero_origin(positions: np.ndarray) -> np.ndarray:
    """坐标归零：以第一帧位置为原点平移。"""
    return positions - positions[0]


def _find_tracking_txt(data_dir: Path) -> Path:
    """在数据目录下查找 trackingData_*.txt 文件。"""
    files = list(data_dir.glob("trackingData_*.txt"))
    if not files:
        print(f"错误: 在 {data_dir} 下未找到 trackingData_*.txt 文件", file=sys.stderr)
        sys.exit(1)
    return files[0]


def convert(data_dir: str, output_dir: str, tracking_file: Path = None):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = tracking_file or _find_tracking_txt(data_dir)
    print(f"正在解析: {input_path}")
    (timestamps_ns, head_pos, head_ori, body_pos, body_ori,
     left_hand, right_hand) = load_tracking_txt(str(input_path))

    if timestamps_ns is None or len(timestamps_ns) == 0:
        print("错误: 未找到有效数据帧", file=sys.stderr)
        sys.exit(1)

    n_frames = len(timestamps_ns)

    # 时间戳 → 相对秒
    ts_array = np.array(timestamps_ns, dtype=np.int64)
    timestamps_s = (ts_array - ts_array[0]).astype(np.float64) / 1e9

    # 坐标归零
    head_pos = zero_origin(head_pos)
    body_pos = zero_origin(body_pos)
    left_pos = zero_origin(left_hand[0])
    right_pos = zero_origin(right_hand[0])

    # 按 group 组织数据
    groups = {
        "head": {
            "timestamps": timestamps_s,
            "positions": head_pos,
            "orientations": head_ori,
        },
        "body": {
            "timestamps": timestamps_s,
            "positions": body_pos,
            "orientations": body_ori,
        },
        "hand": {
            "timestamps": timestamps_s,
            "left_positions": left_pos,
            "left_orientations": left_hand[1],
            "right_positions": right_pos,
            "right_orientations": right_hand[1],
        },
    }

    compress = dict(compression="gzip", compression_opts=4)

    with h5py.File(output_dir / "tracking_pose.h5", "w") as f:
        for group_name, datasets in groups.items():
            g = f.create_group(group_name)
            for key, arr in datasets.items():
                g.create_dataset(key, data=arr, **compress)

    print(f"完成! {n_frames} 帧 → tracking_pose.h5")


def run(data_dir: Path, output_dir: Path, context=None):
    """统一入口：从数据目录读取 trackingData，输出 HDF5 到 output_dir。"""
    tracking_file = getattr(context, "tracking_file", None) if context else None
    convert(str(data_dir), str(output_dir), tracking_file=tracking_file)


def main():
    parser = argparse.ArgumentParser(
        description="将 trackingData TXT 转换为 body_pose / hand_pose / head_pose HDF5 文件"
    )
    parser.add_argument("data_dir", help="采集数据根目录 (如 test_data)")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="输出路径: 可为目录 (默认: <data_dir>)",
    )
    parser.add_argument(
        "--tracking-file",
        default=None,
        help="指定 trackingData 文件路径（默认自动查找 data_dir 下的 trackingData_*.txt）",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"错误: 目录不存在: {data_dir}", file=sys.stderr)
        sys.exit(1)

    output = args.output or str(data_dir / "processed")
    tracking = Path(args.tracking_file) if args.tracking_file else None
    convert(str(data_dir), output, tracking_file=tracking)


if __name__ == "__main__":
    main()
