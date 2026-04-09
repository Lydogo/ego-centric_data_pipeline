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
| 0 | 修正 tracking 时间戳偏移（补偿管线延迟，默认 140ms） | `00_correct_tracking_time.py` |
| 1 | TrackingData TXT → HDF5 & 视频去畸变（并行） | `01_trackingdata_to_hdf5.py` / `01_video_undistort.py` |
| 2 | 按标注切分 episodes（视频 + 动作 H5，支持视频帧率转换） | `02_video_hdf5_segment.py` |
| 3 | H5 → Parquet + tasks.jsonl | `03_hdf5_to_parquet.py` |
| 4 | 整理为 LeRobot `data/` & `videos/`（并行） | `04_lerobot_data_generate.py` / `04_lerobot_video_generate.py` |
| 5 | 生成 LeRobot `meta/` | `04_lerobot_meta_generate.py` |

## 用法

```bash
python run_pipeline.py <data_dir> <output_dir> [选项]
```

脚本会递归搜索 `data_dir` 下所有采集会话目录（包含 `CameraRecord*.mp4` / `trackingData_*.txt` 的叶子目录），逐个处理并将结果输出到 `output_dir`，保留原始目录层级结构。相机参数从每个会话目录中自动查找 `camera_params*.json`，无需手动指定。

### 常用示例

```bash
python run_pipeline.py /cpfs_infra/shared/liyiduo/ws/pico_egodata_pipeline/222 /cpfs_infra/shared/liyiduo/ws/pico_egodata_pipeline/output --skip-idle --skip-inspect --mode gripper --fps 30
```

### 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--time-offset` | `0.14` | tracking 时间戳偏移补偿（秒），补偿管线延迟 |
| `--mode` | `gripper` | `gripper`（夹爪映射）/ `hand`（指尖关键点） |
| `--fps` | `30` | 数据集帧率: 统一 parquet 时间戳间隔、视频帧率、meta 声明 |
| `--skip-idle` | off | 跳过 Idle 类型片段 |
| `--skip-inspect` | off | 跳过 Inspect 类型片段 |
| `--auto-merge` | off | 处理完成后自动合并所有数据集到 `<output_dir>/_merged/` |
| `--debug` | off | 保留中间产物目录 |

## 输出结构

```
output_dir/                                              # 保留原始目录层级
├── 2026-03-09/23/2026-03-09-14-02-00-PA9410MGK8110129G/ # 每个会话一个独立的 LeRobot 数据集
│   ├── data/chunk-000/
│   ├── videos/chunk-000/
│   └── meta/
├── 2026-03-09/23/2026-03-09-14-03-01-PA9410MGK8110129G/
│   ├── data/chunk-000/
│   ├── videos/chunk-000/
│   └── meta/
├── 2026-03-10/...
└── _merged/                 # --auto-merge 时生成的合并数据集
    ├── data/chunk-000/
    ├── videos/chunk-000/
    └── meta/
```

## 注意事项

- **视频帧率自动对齐**：当 `--fps` 指定的数据集帧率高于源视频帧率时（如源视频 25fps、数据集目标 30fps），Step 2 在切分视频时会一并完成帧率转换（`setpts=N/{fps}/TB -bf 0`），确保每帧 PTS 精确为 `N/fps`、无 B 帧偏移。总帧数保持不变，视频时长按比例缩短。Step 4 仅做文件复制与目录重组，不再重复编码。
- **合并数据集使用软链接**：`05_merge_lerobot_datasets.py`（即 `--auto-merge` 调用的合并脚本）对视频文件使用**符号链接（symlink）**而非复制，以节省存储空间。因此**不要随意删除原始的单会话数据集**，否则合并后的数据集中视频链接会失效。

## 输入数据要求

每个采集会话目录应包含：

```
session_dir/
├── CameraRecord_*.mp4           # 原始视频
├── trackingData_*.txt           # 追踪数据（JSON Lines）
├── camera_params*.json          # 相机内参 + 畸变参数（自动查找）
└── *_segments_description.json  # 片段标注
```

脚本会从顶层目录递归搜索所有满足条件的会话目录。
