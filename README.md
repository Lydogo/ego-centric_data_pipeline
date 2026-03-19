# Pico EgoData → LeRobot v2.1 Pipeline

将 Pico 采集的 ego 数据（视频 + 追踪数据 + 片段标注）转换为 [LeRobot v2.1](https://github.com/huggingface/lerobot) 数据集格式。

## 环境配置

```bash
conda create -n pico_egodata_pipeline python=3.10 -y
conda activate pico_egodata_pipeline
pip install -r requirements.txt
sudo apt install ffmpeg    # 需要 ffmpeg / ffprobe
```

## 流水线步骤

| 步骤 | 说明 | 脚本 |
|:---:|------|------|
| 1 | TrackingData TXT → HDF5 & 视频去畸变（并行） | `01_trackingdata_to_hdf5.py` / `01_video_undistort.py` |
| 2 | 按标注切分 episodes（视频 + 动作 H5） | `02_video_hdf5_segment.py` |
| 3 | H5 → Parquet + tasks.jsonl | `03_hdf5_to_parquet.py` |
| 4 | 整理为 LeRobot `data/` & `videos/`（并行） | `04_lerobot_data_generate.py` / `04_lerobot_video_generate.py` |
| 5 | 生成 LeRobot `meta/` | `04_lerobot_meta_generate.py` |

## 用法

```bash
python run_pipeline.py <data_dir> <output_dir> [选项]
```

### 常用示例

```bash
# 基本运行
# 使用 hand 模式（保留指尖关键点，不做夹爪映射）
python run_pipeline.py ./raw_data ./output --skip-idle --mode hand
# 使用 gripper 模式
python run_pipeline.py ./raw_data ./output --skip-idle --mode gripper

# 跳过 Idle/Inspect 片段，强制 30fps 时间戳
python run_pipeline.py ./raw_data ./output --skip-idle --skip-inspect --force-fps 30

# 从第 3 步断点续跑
python run_pipeline.py ./raw_data ./output --start-from 3

# 保留中间产物用于调试
python run_pipeline.py ./raw_data ./output --debug
```

### 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--skip-idle` | off | 跳过 Idle 类型片段 |
| `--skip-inspect` | off | 跳过 Inspect 类型片段 |
| `--mode` | `gripper` | `gripper`（夹爪映射）/ `hand`（指尖关键点） |
| `--force-fps` | — | 强制将时间戳替换为均匀 N fps 间隔 |
| `--start-from` | 1 | 从第 N 步开始执行 |
| `--stop-after` | 5 | 执行到第 N 步后停止 |
| `--debug` | off | 保留 `_segments/` 中间产物目录 |
| `--fps` | 30 | 数据集帧率（写入 meta） |
| `--robot-type` | `pico_ego` | 机器人类型（写入 meta） |
| `--video-codec` | `av1` | 视频编码（写入 meta） |

## 输出结构

```
output_dir/
├── data/chunk-000/          # LeRobot parquet 数据
├── videos/chunk-000/        # LeRobot 视频
├── meta/                    # LeRobot 元数据
│   ├── info.json
│   ├── stats.json
│   ├── tasks.jsonl
│   ├── episodes.jsonl
│   └── episodes_stats.jsonl
└── _segments/               # 中间产物（仅 --debug 时保留）
    ├── action/              #   episode H5 文件
    ├── video/               #   episode 视频片段
    └── action_parquets/     #   episode parquet + tasks.jsonl
```

## 输入数据要求

```
data_dir/
├── CameraRecord_*.mp4           # 原始视频
├── trackingData_*.txt           # 追踪数据（JSON Lines）
├── camera_params.json           # 相机内参 + 畸变参数
└── *_segments_description.json  # 片段标注
```
