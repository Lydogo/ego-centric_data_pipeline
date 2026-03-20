import h5py
from dataclasses import dataclass, replace
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter
import os

"""
将 tracking_pose.h5 转换为 LeRobot 可用的 parquet 数据格式。

运行方式：
    conda run -n data_env python hdf5_to_parquet_V3.py
"""


# ═══════════════════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class TrackingPoseBuffer:
    """缓存并组织 body/hand/head 的 7D 位姿与时间戳。"""

    body_pose: np.ndarray
    body_timestamps: np.ndarray

    left_hand_pose: np.ndarray
    right_hand_pose: np.ndarray
    hand_timestamps: np.ndarray

    head_pose: np.ndarray
    head_timestamps: np.ndarray

    timestamps: np.ndarray

    @property
    def num_frames(self) -> int:
        """返回帧数（以统一时间戳长度为准）。"""
        return int(self.timestamps.shape[0])

    def select_hand_keypoints(self, joint_ids: Sequence[int]) -> "TrackingPoseBuffer":
        """按关节索引筛选左右手关键点，返回新的缓冲区副本。"""
        joint_ids = np.asarray(joint_ids, dtype=np.int64)
        return replace(
            self,
            left_hand_pose=self.left_hand_pose[:, joint_ids, :],
            right_hand_pose=self.right_hand_pose[:, joint_ids, :],
        )

    def select_body_keypoints(self, joint_ids: Sequence[int]) -> "TrackingPoseBuffer":
        """按关节索引筛选 body 关键点，返回新的缓冲区副本。"""
        joint_ids = np.asarray(joint_ids, dtype=np.int64)
        return replace(
            self,
            body_pose=self.body_pose[:, joint_ids, :],
        )


@dataclass
class ParquetData:
    """用于训练与导出 parquet 的统一数据结构。"""

    # shape=(time_steps,)  —— 保留供诊断
    left_gripper_openness: np.ndarray
    right_gripper_openness: np.ndarray

    timestamps: np.ndarray
    frame_indexes: np.ndarray
    episode_indexes: np.ndarray
    indexes: np.ndarray
    task_indexes: np.ndarray

    observation_states: np.ndarray  # (T, D)
    actions: np.ndarray             # (T, D)

    @property
    def num_frames(self) -> int:
        return int(self.timestamps.shape[0])

    def to_lerobot_dataframe(self) -> pd.DataFrame:
        """转换为 LeRobot v2.1 约定字段的 DataFrame。"""
        return pd.DataFrame(
            {
                "timestamp": self.timestamps.astype(np.float32),
                "frame_index": self.frame_indexes.astype(np.int64),
                "episode_index": self.episode_indexes.astype(np.int64),
                "index": self.indexes.astype(np.int64),
                "task_index": self.task_indexes.astype(np.int64),
                "observation.state": self.observation_states.astype(np.float32).tolist(),
                "action": self.actions.astype(np.float32).tolist(),
            }
        )


class TaskRegistry:
    """
    维护 task_prompt → task_index 的全局映射。

    遍历 H5 文件时，调用 get_or_create(prompt) 即可：
    - 已有 prompt → 返回已分配的 index
    - 新 prompt   → 自动分配下一个 index 并记录

    支持 save/load 持久化，文件格式与 LeRobot tasks.jsonl 一致，
    可直接作为 meta/tasks.jsonl 使用。
    """

    def __init__(self):
        self._prompt_to_index: dict[str, int] = {}

    def get_or_create(self, prompt: str) -> int:
        if prompt not in self._prompt_to_index:
            self._prompt_to_index[prompt] = len(self._prompt_to_index)
        return self._prompt_to_index[prompt]

    @property
    def tasks(self) -> list[tuple[int, str]]:
        """返回按 index 排序的 (task_index, prompt) 列表。"""
        return sorted(
            ((idx, p) for p, idx in self._prompt_to_index.items()),
            key=lambda x: x[0],
        )

    def save(self, path: str) -> None:
        """保存为 JSONL（与 LeRobot tasks.jsonl 格式一致）。"""
        import json
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for idx, prompt in self.tasks:
                f.write(json.dumps(
                    {"task_index": idx, "task": prompt}, ensure_ascii=False
                ) + "\n")

    @classmethod
    def load(cls, path: str) -> "TaskRegistry":
        """从 JSONL 文件加载已有映射（支持跨批次累积）。"""
        import json
        reg = cls()
        if not os.path.isfile(path):
            return reg
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                reg._prompt_to_index[obj["task"]] = obj["task_index"]
        return reg

    def __len__(self) -> int:
        return len(self._prompt_to_index)

    def __repr__(self) -> str:
        return f"TaskRegistry({len(self)} tasks)"


# ═══════════════════════════════════════════════════════════════════════════
# H5 加载
# ═══════════════════════════════════════════════════════════════════════════


def get_merged_pose(positions: np.ndarray, orientations: np.ndarray) -> np.ndarray:
    """拼接位置和四元数，生成 7D 位姿 [x, y, z, qx, qy, qz, qw]。"""
    positions = np.asarray(positions)
    orientations = np.asarray(orientations)

    if positions.shape[:-1] != orientations.shape[:-1]:
        raise ValueError(
            f"Shape mismatch before concat: {positions.shape} vs {orientations.shape}"
        )
    if positions.shape[-1] != 3 or orientations.shape[-1] != 4:
        raise ValueError(
            f"Incompatible last dims: positions {positions.shape[-1]}, "
            f"orientations {orientations.shape[-1]}"
        )
    return np.concatenate([positions, orientations], axis=-1)


def load_tracking_pose_h5_to_buffer(file_path: str) -> TrackingPoseBuffer:
    """从 tracking_pose.h5 读取数据并构建 `TrackingPoseBuffer`。"""
    with h5py.File(file_path, "r") as f:
        body_positions = f["body"]["positions"][:]
        body_orientations = f["body"]["orientations"][:]
        body_timestamps = f["body"]["timestamps"][:]

        left_hand_positions = f["hand"]["left_positions"][:]
        left_hand_orientations = f["hand"]["left_orientations"][:]
        right_hand_positions = f["hand"]["right_positions"][:]
        right_hand_orientations = f["hand"]["right_orientations"][:]
        hand_timestamps = f["hand"]["timestamps"][:]

        head_positions = f["head"]["positions"][:]
        head_orientations = f["head"]["orientations"][:]
        head_timestamps = f["head"]["timestamps"][:]

    return TrackingPoseBuffer(
        body_pose=get_merged_pose(body_positions, body_orientations),
        body_timestamps=body_timestamps,
        left_hand_pose=get_merged_pose(left_hand_positions, left_hand_orientations),
        right_hand_pose=get_merged_pose(right_hand_positions, right_hand_orientations),
        hand_timestamps=hand_timestamps,
        head_pose=get_merged_pose(head_positions, head_orientations),
        head_timestamps=head_timestamps,
        timestamps=head_timestamps,
    )


def read_task_prompt_from_h5(file_path: str, default: str = "") -> str:
    """从 H5 文件的 attrs 中读取 task_prompt（由 segment.py 写入）。"""
    with h5py.File(file_path, "r") as f:
        return str(f.attrs.get("task_prompt", default))


def _normalize_joint_ids(joint_ids: int | Sequence[int], *, name: str) -> np.ndarray:
    """将单个或多个关节索引归一化为一维 `int64` 数组，并做非空校验。"""
    ids = np.atleast_1d(np.asarray(joint_ids, dtype=np.int64)).reshape(-1)
    if ids.size == 0:
        raise ValueError(f"{name} 不能为空")
    return ids


# ═══════════════════════════════════════════════════════════════════════════
# PICO XR / OpenXR 手部关节布局 (26 joints, 0-indexed)
# 0: Palm, 1: Wrist
# 2-5: Thumb (metacarpal → tip)
# 6-10: Index, 11-15: Middle, 16-20: Ring, 21-25: Little
# ═══════════════════════════════════════════════════════════════════════════

PICO_XR_FINGER_CHAINS: dict[str, list[int]] = {
    "thumb":  [2, 3, 4, 5],
    "index":  [6, 7, 8, 9, 10],
    "middle": [11, 12, 13, 14, 15],
    "ring":   [16, 17, 18, 19, 20],
    "little": [21, 22, 23, 24, 25],
}


def _get_fingertip_joint_ids(
        finger_chains: dict[str, list[int]] | None = None,
    ) -> np.ndarray:
    """
    从手指链定义中提取每根手指末端 joint id。

    默认使用 `PICO_XR_FINGER_CHAINS`，即 `[5, 10, 15, 20, 25]`。
    这样 hand / gripper 两种模式共享同一套手部拓扑来源。
    """
    chains = finger_chains or PICO_XR_FINGER_CHAINS
    fingertip_joint_ids: list[int] = []
    for finger_name, joint_ids in chains.items():
        if len(joint_ids) == 0:
            raise ValueError(f"finger_chains['{finger_name}'] 不能为空")
        fingertip_joint_ids.append(int(joint_ids[-1]))
    return np.asarray(fingertip_joint_ids, dtype=np.int64)


def _estimate_sample_rate(timestamps: np.ndarray) -> float:
    """根据时间戳估计采样率。"""
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if timestamps.size < 2:
        raise ValueError("timestamps 长度至少需要 2 才能估计采样率")

    dt = np.diff(timestamps)
    valid_dt = dt[dt > 0]
    if valid_dt.size == 0:
        raise ValueError("timestamps 中不存在有效的递增时间间隔，无法估计采样率")

    return float(1.0 / np.mean(valid_dt))


# ═══════════════════════════════════════════════════════════════════════════
# 时域滤波
# ═══════════════════════════════════════════════════════════════════════════


def _butter_lowpass_filtfilt(
        data: np.ndarray,
        cutoff: float,
        fs: float,
        order: int = 4,
    ) -> np.ndarray:
    """
    Butterworth 低通滤波 (零相移, 沿 axis=0 即时间轴)。

    Parameters
    ----------
    data : (T, ...) 任意维度，第 0 轴为时间。
    cutoff : 截止频率 (Hz)。
    fs : 采样率 (Hz)。
    order : 滤波器阶数。
    """
    nyq = 0.5 * fs
    if cutoff >= nyq:
        return data.copy()
    b, a = butter(order, cutoff / nyq, btype="low")
    pad_len = 3 * max(len(a), len(b))
    if data.shape[0] <= pad_len:
        return data.copy()
    orig_shape = data.shape
    flat = data.reshape(data.shape[0], -1)
    filtered = filtfilt(b, a, flat, axis=0)
    return filtered.reshape(orig_shape)


def _temporal_smooth(
        positions: np.ndarray,
        *,
        fs: float = 30.0,
        lowpass_cutoff: float = 5.0,
        lowpass_order: int = 4,
        savgol_window: int = 5,
        savgol_order: int = 3,
    ) -> np.ndarray:
    """
    两步时域去噪：低通滤波 → Savitzky-Golay 平滑。

    Parameters
    ----------
    positions : (T, J, 3) 关节三维坐标序列。
    """
    T, J, D = positions.shape
    flat = positions.reshape(T, J * D)

    smoothed = _butter_lowpass_filtfilt(flat, lowpass_cutoff, fs, lowpass_order)

    win = savgol_window
    if win % 2 == 0:
        win += 1
    win = max(win, savgol_order + 2)
    if T > win:
        smoothed = savgol_filter(smoothed, win, savgol_order, axis=0)

    return smoothed.reshape(T, J, D)


# ═══════════════════════════════════════════════════════════════════════════
# 手指曲率计算
# ═══════════════════════════════════════════════════════════════════════════


def _compute_finger_curvature(joint_positions_3d: np.ndarray) -> np.ndarray:
    """
    对单根手指的关节链做二次多项式拟合，计算中点处 3D 曲率。

    Parameters
    ----------
    joint_positions_3d : (T, N_joints, 3)  一根手指 N_joints 个关节的 xyz。

    Returns
    -------
    kappa : (T,)  每帧的曲率标量。

    Notes
    -----
    参数化 t = 0, 1, …, N-1，拟合 p(t) = a·t² + b·t + c (每坐标独立)。
    3D 曲率  κ = |r' × r''| / |r'|³。
    """
    T, N, _ = joint_positions_3d.shape
    t = np.arange(N, dtype=np.float64)
    t_mid = (N - 1) / 2.0

    V = np.column_stack([t ** 2, t, np.ones(N)])  # (N, 3)

    P_flat = joint_positions_3d.transpose(1, 0, 2).reshape(N, T * 3)
    C_flat, *_ = np.linalg.lstsq(V, P_flat, rcond=None)  # (3, T*3)
    C = C_flat.reshape(3, T, 3)  # (poly_coeffs, T, xyz)

    a = C[0]  # (T, 3)
    b = C[1]  # (T, 3)

    r_prime = 2.0 * a * t_mid + b
    r_double_prime = 2.0 * a

    cross = np.cross(r_prime, r_double_prime)
    kappa = np.linalg.norm(cross, axis=-1) / (
        np.linalg.norm(r_prime, axis=-1) ** 3 + 1e-12
    )
    return kappa.astype(np.float64)


def _compute_hand_mean_curvature(
        hand_positions_3d: np.ndarray,
        finger_chains: dict[str, list[int]],
    ) -> np.ndarray:
    """对每根手指分别计算曲率，然后取均值。"""
    curvatures = []
    for _name, joint_ids in finger_chains.items():
        finger_pos = hand_positions_3d[:, joint_ids, :]
        curvatures.append(_compute_finger_curvature(finger_pos))
    return np.mean(curvatures, axis=0)


# ═══════════════════════════════════════════════════════════════════════════
# 自动阈值 (Otsu)
# ═══════════════════════════════════════════════════════════════════════════


def _otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    """基于直方图的 Otsu 二值化阈值，用于分离"张开"与"闭合"两个分布。"""
    val_range = float(np.ptp(values))
    if val_range < 1e-12 or values.size < 2:
        return float(np.median(values))
    n_bins = min(n_bins, max(int(values.size / 2), 2))
    hist, bin_edges = np.histogram(values, bins=n_bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    total = hist.sum()
    if total == 0:
        return float(np.median(values))

    sum_total = (hist * bin_centers).sum()
    sum_bg = 0.0
    w_bg = 0
    best_thr = float(bin_centers[0])
    best_between_var = -1.0

    for i in range(n_bins):
        w_bg += hist[i]
        w_fg = total - w_bg
        if w_bg == 0 or w_fg == 0:
            continue
        sum_bg += hist[i] * bin_centers[i]
        mean_bg = sum_bg / w_bg
        mean_fg = (sum_total - sum_bg) / w_fg
        between_var = w_bg * w_fg * (mean_bg - mean_fg) ** 2
        if between_var > best_between_var:
            best_between_var = between_var
            best_thr = float(bin_centers[i])

    return best_thr


# ═══════════════════════════════════════════════════════════════════════════
# 夹爪映射器
# ═══════════════════════════════════════════════════════════════════════════


def _default_gripper_mapper(hand_pose: np.ndarray) -> np.ndarray:
    """占位 mapper：全部返回张开 (1.0)。"""
    return np.ones(hand_pose.shape[0], dtype=np.float32)


def make_curvature_gripper_mapper(
        *,
        finger_chains: dict[str, list[int]] | None = None,
        fs: float = 30.0,
        lowpass_cutoff: float = 5.0,
        lowpass_order: int = 4,
        savgol_window: int = 5,
        savgol_order: int = 3,
        threshold: float | None = None,
        outlier_percentile: float = 99.0,
        debug: bool = False,
    ) -> Callable[[np.ndarray], np.ndarray]:
    """
    创建基于曲率的夹爪映射器。

    Parameters
    ----------
    finger_chains : 手指名 → 关节索引列表，默认使用 PICO_XR_FINGER_CHAINS。
    fs : 数据采样率 (Hz)。
    lowpass_cutoff : Butterworth 低通截止频率 (Hz)。
    savgol_window : Savitzky-Golay 窗口长度（样本数，会自动调整为奇数）。
    savgol_order : Savitzky-Golay 多项式阶数。
    threshold : 曲率阈值。为 None 时在 log1p(κ) 空间用 Otsu 自动确定。
    outlier_percentile : 异常值裁剪分位数，抑制追踪抖动尖峰。
    debug : 若为 True，打印曲率分布与阈值诊断信息。

    Returns
    -------
    mapper : Callable  接受 hand_pose_7d (T, 26, 7) → gripper_openness (T,)
             0.0 = 闭合 (高曲率/抓握), 1.0 = 张开 (低曲率)
    """
    chains = finger_chains or PICO_XR_FINGER_CHAINS

    def mapper(hand_pose_7d: np.ndarray) -> np.ndarray:
        positions = np.asarray(hand_pose_7d)[:, :, :3].copy()
        T = positions.shape[0]

        frame_norms = np.linalg.norm(positions.reshape(T, -1), axis=1)
        valid_mask = frame_norms > 1e-6

        if valid_mask.sum() < 10:
            return np.ones(T, dtype=np.float32)

        valid_idx = np.where(valid_mask)[0]
        valid_pos = positions[valid_idx]

        smoothed = _temporal_smooth(
            valid_pos,
            fs=fs,
            lowpass_cutoff=lowpass_cutoff,
            lowpass_order=lowpass_order,
            savgol_window=savgol_window,
            savgol_order=savgol_order,
        )

        mean_kappa = _compute_hand_mean_curvature(smoothed, chains)

        clip_val = float(np.percentile(mean_kappa, outlier_percentile))
        mean_kappa_clipped = np.clip(mean_kappa, 0, clip_val)

        if threshold is not None:
            thr = threshold
        else:
            log_kappa = np.log1p(mean_kappa_clipped)
            log_thr = _otsu_threshold(log_kappa)
            thr = float(np.expm1(log_thr))

        if debug:
            print(f"  [gripper debug] kappa: median={np.median(mean_kappa):.3f}, "
                  f"P95={np.percentile(mean_kappa, 95):.3f}, "
                  f"clip@P{outlier_percentile:.0f}={clip_val:.3f}")
            print(f"  [gripper debug] threshold={thr:.3f}")
            print(f"  [gripper debug] closed={int((mean_kappa_clipped > thr).sum())}, "
                  f"open={int((mean_kappa_clipped <= thr).sum())}")

        valid_openness = (mean_kappa_clipped <= thr).astype(np.float32)

        openness = np.ones(T, dtype=np.float32)
        openness[valid_idx] = valid_openness
        return openness

    return mapper


# ═══════════════════════════════════════════════════════════════════════════
# 训练数据组装
# ═══════════════════════════════════════════════════════════════════════════


def _assemble_training_data(
        *,
        buffer: TrackingPoseBuffer,
        left_gripper_openness: np.ndarray,
        right_gripper_openness: np.ndarray,
        observation_states: np.ndarray,
        episode_index: int,
        start_index: int,
        task_index: int,
    ) -> ParquetData:
    """组装 TrainingData，action 自动取 observation 的下一帧。"""
    num_frames = buffer.num_frames
    frame_indexes = np.arange(num_frames, dtype=np.int64)
    episode_indexes = np.full(num_frames, episode_index, dtype=np.int64)
    indexes = start_index + frame_indexes
    task_indexes = np.full(num_frames, task_index, dtype=np.int64)

    obs = observation_states.astype(np.float32)
    actions = obs.copy()

    return ParquetData(
        left_gripper_openness=left_gripper_openness.astype(np.float32),
        right_gripper_openness=right_gripper_openness.astype(np.float32),
        timestamps=buffer.timestamps.astype(np.float32),
        frame_indexes=frame_indexes,
        episode_indexes=episode_indexes,
        indexes=indexes,
        task_indexes=task_indexes,
        observation_states=obs,
        actions=actions,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 构建入口
# ═══════════════════════════════════════════════════════════════════════════


def build_eef_gripper_training_data(
        buffer: TrackingPoseBuffer,
        *,
        left_wrist_joint_id: int | Sequence[int],
        right_wrist_joint_id: int | Sequence[int],
        episode_index: int = 0,
        start_index: int = 0,
        task_index: int = 0,
        left_gripper_mapper: Callable[[np.ndarray], np.ndarray] | None = None,
        right_gripper_mapper: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> ParquetData:
    """
    构建带手爪映射的 EEF 训练数据。

    输出 observation.state 维度:
        [left_wrist_7D, left_grip_1D, right_wrist_7D, right_grip_1D] = 16D

    mapper 接收完整手部位姿 (T, 26, 7)，返回 (T,) gripper_openness。
    可用 ``make_curvature_gripper_mapper()`` 创建基于曲率的映射器。
    """
    N = buffer.num_frames
    left_wrist_ids = _normalize_joint_ids(left_wrist_joint_id, name="left_wrist_joint_id")
    right_wrist_ids = _normalize_joint_ids(right_wrist_joint_id, name="right_wrist_joint_id")

    left_wrist_flat = buffer.left_hand_pose[:, left_wrist_ids, :].reshape(N, -1)
    right_wrist_flat = buffer.right_hand_pose[:, right_wrist_ids, :].reshape(N, -1)

    left_mapper = left_gripper_mapper or _default_gripper_mapper
    right_mapper = right_gripper_mapper or _default_gripper_mapper
    left_grip = np.asarray(left_mapper(buffer.left_hand_pose), dtype=np.float32).reshape(-1)
    right_grip = np.asarray(right_mapper(buffer.right_hand_pose), dtype=np.float32).reshape(-1)

    if left_grip.shape[0] != N:
        raise ValueError(f"left gripper 长度 {left_grip.shape[0]} != num_frames {N}")
    if right_grip.shape[0] != N:
        raise ValueError(f"right gripper 长度 {right_grip.shape[0]} != num_frames {N}")

    observation_states = np.concatenate([
        left_wrist_flat, left_grip[:, None],
        right_wrist_flat, right_grip[:, None],
    ], axis=-1)

    return _assemble_training_data(
        buffer=buffer,
        left_gripper_openness=left_grip,
        right_gripper_openness=right_grip,
        observation_states=observation_states,
        episode_index=episode_index,
        start_index=start_index,
        task_index=task_index,
    )


def build_eef_hand_training_data(
        buffer: TrackingPoseBuffer,
        *,
        left_wrist_joint_id: int | Sequence[int],
        right_wrist_joint_id: int | Sequence[int],
        left_fingertips_joint_ids: Sequence[int] | None = None,
        right_fingertips_joint_ids: Sequence[int] | None = None,
        finger_chains: dict[str, list[int]] | None = None,
        episode_index: int = 0,
        start_index: int = 0,
        task_index: int = 0,
    ) -> ParquetData:
    """
    构建带原始指尖关键点的 EEF 训练数据（不做夹爪映射）。

    输出 observation.state 维度:
        [left_wrist_7D, left_fingertips_Nx7D, right_wrist_7D, right_fingertips_Nx7D]
        例如 5 个指尖时 = 7 + 35 + 7 + 35 = 84D

    gripper_openness 填 0，仅保持 TrainingData 字段完整。
    若未显式传入 fingertips joint ids，则默认从 `finger_chains` 中提取每根手指末端 joint。
    """
    N = buffer.num_frames
    left_wrist_ids = _normalize_joint_ids(left_wrist_joint_id, name="left_wrist_joint_id")
    right_wrist_ids = _normalize_joint_ids(right_wrist_joint_id, name="right_wrist_joint_id")
    default_ft_ids = _get_fingertip_joint_ids(finger_chains)
    left_ft_ids = _normalize_joint_ids(
        default_ft_ids if left_fingertips_joint_ids is None else left_fingertips_joint_ids,
        name="left_fingertips_joint_ids",
    )
    right_ft_ids = _normalize_joint_ids(
        default_ft_ids if right_fingertips_joint_ids is None else right_fingertips_joint_ids,
        name="right_fingertips_joint_ids",
    )

    left_wrist_flat = buffer.left_hand_pose[:, left_wrist_ids, :].reshape(N, -1)
    right_wrist_flat = buffer.right_hand_pose[:, right_wrist_ids, :].reshape(N, -1)
    left_ft_flat = buffer.left_hand_pose[:, left_ft_ids, :].reshape(N, -1)
    right_ft_flat = buffer.right_hand_pose[:, right_ft_ids, :].reshape(N, -1)

    observation_states = np.concatenate([
        left_wrist_flat, left_ft_flat,
        right_wrist_flat, right_ft_flat,
    ], axis=-1)

    return _assemble_training_data(
        buffer=buffer,
        left_gripper_openness=np.zeros(N, dtype=np.float32),
        right_gripper_openness=np.zeros(N, dtype=np.float32),
        observation_states=observation_states,
        episode_index=episode_index,
        start_index=start_index,
        task_index=task_index,
    )


def build_single_file_parquet_data(
        file_path: str,
        *,
        mode: Literal["hand", "gripper"],
        global_frame_start_index: int,
        task_index: int,
        episode_index: int,
        force_fps: float | None = None,
        left_wrist_joint_id: int | Sequence[int] = 1,
        right_wrist_joint_id: int | Sequence[int] = 1,
        left_fingertips_joint_ids: Sequence[int] | None = None,
        right_fingertips_joint_ids: Sequence[int] | None = None,
        finger_chains: dict[str, list[int]] | None = None,
        left_gripper_mapper: Callable[[np.ndarray], np.ndarray] | None = None,
        right_gripper_mapper: Callable[[np.ndarray], np.ndarray] | None = None,
        use_curvature_gripper_mapper: bool = True,
        gripper_mapper_debug: bool = False,
    ) -> ParquetData:
    """
    单个 tracking_pose.h5 的统一构建入口。

    用于后续全局 LeRobot dataset 组装时，被外层循环反复调用。
    `global_frame_start_index` 会作为当前 episode parquet 中 `index` 字段的起点，
    并在该文件内部按帧顺序连续递增。
    `episode_index` / `global_frame_start_index` / `task_index` 均要求由外层显式维护并传入。
    `force_fps` 不为 None 时，将时间戳替换为均匀的 1/fps 间隔序列。
    """
    if global_frame_start_index < 0:
        raise ValueError("global_frame_start_index 不能为负数")

    buffer = load_tracking_pose_h5_to_buffer(file_path=file_path)

    if force_fps is not None:
        buffer.timestamps = np.arange(buffer.num_frames, dtype=np.float64) / force_fps

    if mode == "hand":
        return build_eef_hand_training_data(
            buffer,
            left_wrist_joint_id=left_wrist_joint_id,
            right_wrist_joint_id=right_wrist_joint_id,
            left_fingertips_joint_ids=left_fingertips_joint_ids,
            right_fingertips_joint_ids=right_fingertips_joint_ids,
            finger_chains=finger_chains,
            episode_index=episode_index,
            start_index=global_frame_start_index,
            task_index=task_index,
        )

    if mode == "gripper":
        if left_gripper_mapper is None or right_gripper_mapper is None:
            if use_curvature_gripper_mapper:
                fs_est = _estimate_sample_rate(buffer.timestamps)
                auto_mapper = make_curvature_gripper_mapper(
                    finger_chains=finger_chains,
                    fs=fs_est,  # 不要使用默认值 30.0
                    lowpass_cutoff=5.0,
                    savgol_window=5,
                    savgol_order=3,
                    threshold=None,
                    debug=gripper_mapper_debug,
                )
            else:
                auto_mapper = _default_gripper_mapper

            if left_gripper_mapper is None:
                left_gripper_mapper = auto_mapper
            if right_gripper_mapper is None:
                right_gripper_mapper = auto_mapper

        return build_eef_gripper_training_data(
            buffer,
            left_wrist_joint_id=left_wrist_joint_id,
            right_wrist_joint_id=right_wrist_joint_id,
            episode_index=episode_index,
            start_index=global_frame_start_index,
            task_index=task_index,
            left_gripper_mapper=left_gripper_mapper,
            right_gripper_mapper=right_gripper_mapper,
        )

    raise ValueError(f"不支持的 mode: {mode}，仅支持 'hand' 或 'gripper'")


def convert_single_h5_to_parquet(
        file_path: str,
        out_path: str,
        *,
        mode: Literal["hand", "gripper"],
        global_frame_start_index: int,
        task_index: int,
        episode_index: int,
        force_fps: float | None = None,
        left_wrist_joint_id: int | Sequence[int] = 1,
        right_wrist_joint_id: int | Sequence[int] = 1,
        left_fingertips_joint_ids: Sequence[int] | None = None,
        right_fingertips_joint_ids: Sequence[int] | None = None,
        finger_chains: dict[str, list[int]] | None = None,
        left_gripper_mapper: Callable[[np.ndarray], np.ndarray] | None = None,
        right_gripper_mapper: Callable[[np.ndarray], np.ndarray] | None = None,
        use_curvature_gripper_mapper: bool = True,
        gripper_mapper_debug: bool = False,
    ) -> ParquetData:
    """
    单文件 h5 -> parquet 导出入口。

    返回 `ParquetData`，同时把对应的 LeRobot v2.1 DataFrame 写入 `out_path`。
    全局编排相关字段要求由调用方显式传入，避免跨包时自动推断导致重复或覆盖。
    """
    parquet_data = build_single_file_parquet_data(
        file_path=file_path,
        mode=mode,
        global_frame_start_index=global_frame_start_index,
        task_index=task_index,
        episode_index=episode_index,
        force_fps=force_fps,
        left_wrist_joint_id=left_wrist_joint_id,
        right_wrist_joint_id=right_wrist_joint_id,
        left_fingertips_joint_ids=left_fingertips_joint_ids,
        right_fingertips_joint_ids=right_fingertips_joint_ids,
        finger_chains=finger_chains,
        left_gripper_mapper=left_gripper_mapper,
        right_gripper_mapper=right_gripper_mapper,
        use_curvature_gripper_mapper=use_curvature_gripper_mapper,
        gripper_mapper_debug=gripper_mapper_debug,
    )
    output_parquet_path = os.path.join(out_path, f"episode_{episode_index}.parquet")
    os.makedirs(os.path.dirname(output_parquet_path), exist_ok=True)
    parquet_df = parquet_data.to_lerobot_dataframe()
    parquet_df.to_parquet(
        output_parquet_path,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )
    return parquet_data


# ═══════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════


def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="将 segment H5 动作文件批量转换为 LeRobot parquet 格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s example/
  %(prog)s example/ --mode hand
        """,
    )
    parser.add_argument("data_dir", help="数据采集文件夹 (如 example/)")
    parser.add_argument("segments_dir", help="中间产物目录 (如 output/_segments)")
    parser.add_argument("--mode", choices=["hand", "gripper"], default="gripper", help="训练数据模式 (默认: gripper)")
    parser.add_argument("--force-fps", type=float, default=None,
                        help="强制将时间戳替换为均匀 N fps 间隔 (如 30)")
    args = parser.parse_args()

    action_h5s_path = os.path.join(args.segments_dir, "action")
    output_path = os.path.join(args.segments_dir, "action_parquets")

    if not os.path.isdir(action_h5s_path):
        print(f"错误: 动作 H5 目录不存在: {action_h5s_path}", file=sys.stderr)
        sys.exit(1)

    import shutil
    if os.path.isdir(output_path):
        shutil.rmtree(output_path)
    os.makedirs(output_path, exist_ok=True)

    task_registry = TaskRegistry()
    tasks_file = os.path.join(output_path, "tasks.jsonl")

    print(f"输入目录: {action_h5s_path}")
    print(f"输出目录: {output_path}")

    global_frame_start_index = 0
    episode_index = 0
    mode: Literal["hand", "gripper"] = args.mode

    import re
    _ep_num = re.compile(r"episode_(\d+)\.h5$")
    h5_files = sorted(
        (f for f in os.listdir(action_h5s_path) if f.endswith(".h5")),
        key=lambda f: int(_ep_num.search(f).group(1)),
    )

    if not h5_files:
        print(f"错误: 在 {action_h5s_path} 下未找到 .h5 文件", file=sys.stderr)
        sys.exit(1)

    for h5_file in h5_files:
        input_h5_path = os.path.join(action_h5s_path, h5_file)

        task_prompt = read_task_prompt_from_h5(input_h5_path)
        if not task_prompt:
            print(f"警告: {h5_file} 缺少 task_prompt 属性，使用占位符")
            task_prompt = f"task_for_{h5_file}"
        task_index = task_registry.get_or_create(task_prompt)

        training_data = convert_single_h5_to_parquet(
            file_path=input_h5_path,
            out_path=output_path,
            mode=mode,
            global_frame_start_index=global_frame_start_index,
            task_index=task_index,
            episode_index=episode_index,
            force_fps=args.force_fps,
        )

        global_frame_start_index += training_data.num_frames
        episode_index += 1

        left_open = training_data.left_gripper_openness
        right_open = training_data.right_gripper_openness
        print(f"[ep {episode_index - 1}] {h5_file}  "
              f"frames={training_data.num_frames}  "
              f"task_index={task_index}  "
              f"prompt=\"{task_prompt}\"")
        print(f"  Gripper 左手: open={np.sum(left_open > 0.5)}, closed={np.sum(left_open <= 0.5)}")
        print(f"  Gripper 右手: open={np.sum(right_open > 0.5)}, closed={np.sum(right_open <= 0.5)}")

    task_registry.save(tasks_file)

    print(f"\n{'='*60}")
    print(f"转换完成: {episode_index} episodes, "
          f"{global_frame_start_index} total frames")
    print(f"任务注册表已保存到 {tasks_file} ({len(task_registry)} unique tasks):")
    for idx, prompt in task_registry.tasks:
        print(f"  [{idx}] {prompt}")


if __name__ == "__main__":
    main()