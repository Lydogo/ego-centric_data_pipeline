# Pico EgoData → LeRobot v2.1 Pipeline

将 Pico 采集的 ego 数据（视频 + 追踪数据 + 片段标注）转换为 [LeRobot v2.1](https://github.com/huggingface/lerobot) 数据集格式。

> 本管线仅保留**左右手位姿**（不解析 / 不存储 head 与 body）。最终 `observation.state` / `action` 维度为 **20D**：每只手 `xyz(3) + 6D rotation(6) + gripper(1) = 10D`，双手共 20D。6D 旋转表示沿用 Zhou et al. 2019 (CVPR)，即旋转矩阵前两列按列优先展平 `[R00, R10, R20, R01, R11, R21]`。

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
| 1 | TrackingData TXT → HDF5 (仅左右手) & 视频去畸变（并行） | `01_trackingdata_to_hdf5.py` / `01_video_undistort.py` |
| 2 | 按标注切分 episodes（视频 + 动作 H5，支持视频帧率转换） | `02_video_hdf5_segment.py` |
| 3 | H5 → Parquet (xyz+6D rotation+gripper, 20D) + tasks.jsonl | `03_hdf5_to_parquet.py` |
| 4 | 整理为 LeRobot `data/` & `videos/`（并行） | `04_lerobot_data_generate.py` / `04_lerobot_video_generate.py` |
| 5 | 生成 LeRobot `meta/` | `04_lerobot_meta_generate.py` |

## 用法

```bash
python run_pipeline.py <data_dir> <output_dir> [选项]
```

脚本会递归搜索 `data_dir` 下所有采集会话目录（包含 `CameraRecord*.mp4` / `trackingData_*.txt` 的叶子目录），逐个处理并将结果输出到 `output_dir`，保留原始目录层级结构。相机参数从每个会话目录中自动查找 `camera_params*.json`，无需手动指定。

当会话目录中存在 `quality_inspection.json` 时，管线会自动执行质量检查：

- **硬过滤未通过**：该会话会被直接跳过，不进入后续 step0~step5。
- **硬过滤通过**：会计算质量等级（数值 0~5），并在每个 episode 的 `task_prompt` 前增加结构化前缀，例如：

  `quality: 5; skill: Hover; hand: both; target_object: shelf; type: human; Hands hovering in front of the shelf, palms facing the shelf`

  字段含义：

  - `quality`        — 0~5 数值，由质检总分映射（见下方分级规则）
  - `skill`          — 来自 `segments_description.json` 的 `atomic_action`
  - `hand`           — 来自 `interacting_hand`（`left_hand` / `right_hand` / `both` / `none`）
  - `target_object`  — 来自 `target_object_class`，为 `null` 时写作 `none`
  - `type`           — 默认词条 `human`

  所有未被硬过滤淘汰的会话都会被处理，下游可按 `task_prompt` 前缀按需筛选/加权。

### 常用示例

```bash
python run_pipeline.py /cpfs_infra/shared/liyiduo/ws/pico_egodata_pipeline/222 /cpfs_infra/shared/liyiduo/ws/pico_egodata_pipeline/output --skip-idle --skip-inspect --fps 30
```

### 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--time-offset` | `0.14` | tracking 时间戳偏移补偿（秒），补偿管线延迟 |
| `--camera-params` | auto | 相机参数文件路径；不指定时自动查找会话目录下 `camera_params*.json` |
| `--fps` | `30` | 数据集帧率: 统一 parquet 时间戳间隔、视频帧率、meta 声明 |
| `--skip-idle` | off | 跳过 Idle 类型片段 |
| `--skip-inspect` | off | 跳过 Inspect 类型片段 |
| `--auto-merge` | off | 处理完成后自动合并所有数据集到 `<output_dir>/_merged/` |
| `--debug` | off | 保留中间产物目录 |

### 质量分级规则

当前 `quality_filter.py` 同时给出字母等级 (`A`/`B`/`C`) 与写入 `task_prompt` 用的 0~5 数值（左闭右开）：

| `overall` 总分     | 字母等级 | `quality` 数值 |
|--------------------|---------|----------------|
| `>= 95`            | A       | 5              |
| `[90, 95)`         | B       | 4              |
| `[85, 90)`         | -       | 3              |
| `[80, 85)`         | -       | 2              |
| `[70, 80)`         | C       | 1              |
| `< 70`             | C       | 0              |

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
- **质量前缀写入位置**：`quality: X; skill: ...; hand: ...; target_object: ...; type: human; ...` 前缀会写入 action H5 的 `task_prompt` 属性，并最终体现在 `action_parquets/tasks.jsonl` 与 `meta/tasks.jsonl` 中。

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
