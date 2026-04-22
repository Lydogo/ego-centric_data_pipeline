#!/usr/bin/env python3
"""
Pico EgoData 质量筛选工具 —— 面向 VLA (pi0.5) 预训练场景

设计思路:
  1) 硬过滤 (Hard Filter): 淘汰掉根本不可用的数据
  2) 软评分 (Quality Score): 对剩余数据 0~100 打分, 越高越好
  3) 分级输出: A/B/C 三档, 用户按需选用

用法:
  # 扫描目录, 输出筛选报告
  python quality_filter.py /mnt/pico_data/231 --report report_231.json

  # 扫描 + 生成可直接喂给 pipeline 的会话路径列表
  python quality_filter.py /mnt/pico_data/231 --output-list filtered_sessions.txt --min-grade B

  # 自定义阈值
  python quality_filter.py /mnt/pico_data/231 --min-score 60 --output-list good_sessions.txt
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path


# ============================================================
# 硬过滤条件 — 任一命中则直接淘汰
# ============================================================

@dataclass
class HardFilterResult:
    passed: bool = True
    reasons: list[str] = field(default_factory=list)


def hard_filter(qi: dict) -> HardFilterResult:
    """硬过滤: 筛掉根本不可用的数据"""
    result = HardFilterResult()
    detectors = qi.get("detectors", {})
    summary = qi.get("summary", {})
    stream = qi.get("stream_info", {})

    # 1. 相机标定无效 → 去畸变会失败
    cam_valid = summary.get("camera_params_validation", {}).get("valid", False)
    if not cam_valid:
        result.passed = False
        result.reasons.append("camera_params_invalid")

    # 2. 视频时长过短 (< 5s), 切分后很难产生有意义的 episode
    video_dur = stream.get("video_duration_sec", 0)
    if video_dur < 5:
        result.passed = False
        result.reasons.append(f"video_too_short ({video_dur:.1f}s)")

    # 3. 视频-追踪同步偏差过大
    sync_ratio = detectors.get("data_sync", {}).get("duration_ratio", 1.0)
    if sync_ratio < 0.90 or sync_ratio > 1.10:
        result.passed = False
        result.reasons.append(f"data_sync_severe ({sync_ratio:.3f})")

    # 4. 双手数据几乎完全缺失 (双手都 > 90%)
    hm = detectors.get("hand_missing", {})
    l_ratio = hm.get("left_hand_missing_ratio", 0)
    r_ratio = hm.get("right_hand_missing_ratio", 0)
    if l_ratio > 0.90 and r_ratio > 0.90:
        result.passed = False
        result.reasons.append(f"both_hands_missing (L={l_ratio:.2f}, R={r_ratio:.2f})")

    # 5. 语义噪声中有 invalid 段 (标注质量有问题)
    sn = detectors.get("semantic_noise", {})
    if sn.get("invalid_segment_count", 0) > 0:
        result.passed = False
        result.reasons.append(f"has_invalid_segments ({sn['invalid_segment_count']})")

    # 6. 关节 ROM 大面积违规 (> 100 帧)
    rom = detectors.get("joint_rom", {})
    if rom.get("total_violation_frames", 0) > 100:
        result.passed = False
        result.reasons.append(f"joint_rom_severe ({rom['total_violation_frames']} frames)")

    return result


# ============================================================
# 软评分 — 四个维度加权, 每个维度 0~100
# ============================================================

def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _affected_ratio(issues: list[dict]) -> float:
    """计算 issues 覆盖的时间占比 (基于 time_ratio)"""
    if not issues:
        return 0.0
    intervals = []
    for iss in issues:
        s = iss.get("time_ratio_start", 0)
        e = iss.get("time_ratio_end", 0)
        if e > s:
            intervals.append((s, e))
    if not intervals:
        return 0.0
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return sum(e - s for s, e in merged)


def _piecewise_penalty(value: float, breakpoints: list[tuple[float, float]]) -> float:
    """
    分段线性扣分: breakpoints = [(x0, p0), (x1, p1), ...] 必须按 x 升序。
    含义: x <= x0 时扣 p0 分; x >= x_last 时扣 p_last 分; 中间区间线性插值。
    用于"轻微问题就开始扣分, 严重问题陡峭增长"的统一扣分曲线。
    """
    if not breakpoints:
        return 0.0
    if value <= breakpoints[0][0]:
        return breakpoints[0][1]
    if value >= breakpoints[-1][0]:
        return breakpoints[-1][1]
    for (x0, p0), (x1, p1) in zip(breakpoints, breakpoints[1:]):
        if x0 <= value <= x1:
            if x1 == x0:
                return p1
            t = (value - x0) / (x1 - x0)
            return p0 + t * (p1 - p0)
    return breakpoints[-1][1]


# ─── 各指标的"严重度→扣分"曲线 ─────────────────────────────────────
# 每条曲线设计原则:
#   - 完美区 (左端) 扣 0 分
#   - 轻微问题就开始扣 (3~5 分), 让普通好数据也只能拿 90 多
#   - 一般问题扣到两位数, 严重问题陡峭增长到 30~50 分
#   - 各曲线右端最大扣分 ≥ 30, 单一指标即可把单维度从 100 拉到 60 以下

# 曝光异常时长占比 (under + over) / video_duration
_EXPOSURE_CURVE = [(0.00, 0), (0.02, 5), (0.05, 12), (0.10, 25), (0.20, 40), (0.40, 60)]
# 模糊帧时间占比
_BLUR_CURVE     = [(0.00, 0), (0.02, 5), (0.05, 12), (0.10, 25), (0.20, 40), (0.40, 60)]
# Laplacian 方差越低越模糊 (取负后用统一曲线 → 这里直接分段)
_MEAN_LAP_CURVE = [(50, 30), (100, 18), (150, 8), (200, 3), (300, 0)]
# 运动异常时间占比
_MOTION_CURVE   = [(0.00, 0), (0.02, 6), (0.05, 15), (0.10, 28), (0.20, 45), (0.40, 60)]
# 关节缺失帧占比 (除首帧)
_JOINT_MISS_CURVE = [(0.000, 0), (0.005, 5), (0.02, 15), (0.05, 30), (0.10, 45), (0.20, 60)]
# 双手平均缺失比例 (手部数据对 VLA 动作学习关键, 扣分最狠)
_HAND_MISS_CURVE  = [(0.00, 0), (0.005, 4), (0.02, 12), (0.05, 25), (0.10, 40), (0.20, 55), (0.50, 70)]
# 帧间隔变异系数 (interval_cv)
_FRAMERATE_CV_CURVE = [(0.00, 0), (0.03, 3), (0.05, 8), (0.08, 15), (0.12, 25), (0.20, 40)]
# 视频-追踪同步偏差 |1 - duration_ratio|
_SYNC_DEV_CURVE = [(0.000, 0), (0.005, 4), (0.01, 8), (0.02, 15), (0.05, 30), (0.10, 50)]
# 语义噪声段时间占比
_SEMANTIC_NOISE_CURVE = [(0.00, 0), (0.02, 6), (0.05, 15), (0.10, 25), (0.20, 40), (0.40, 60)]
# 姿态冻结时长占比
_POSE_FREEZE_CURVE = [(0.00, 0), (0.02, 5), (0.05, 12), (0.10, 22), (0.20, 35), (0.40, 55)]
# 视频静止时长占比
_VIDEO_STATIC_CURVE = [(0.00, 0), (0.02, 5), (0.05, 12), (0.10, 22), (0.20, 35), (0.40, 55)]


def score_visual(detectors: dict, stream: dict) -> float:
    """视觉质量: 曝光 + 清晰度. 多个问题协同扣分(平方和开方比简单求和更陡)"""
    video_dur = stream.get("video_duration_sec", 60)

    exp = detectors.get("exposure", {})
    under = exp.get("underexposure_total_seconds", 0)
    over = exp.get("overexposure_total_seconds", 0)
    exposure_bad_ratio = (under + over) / max(video_dur, 1)
    p_exp = _piecewise_penalty(exposure_bad_ratio, _EXPOSURE_CURVE)

    cla = detectors.get("clarity", {})
    blur_affected = _affected_ratio(cla.get("issues", []))
    p_blur = _piecewise_penalty(blur_affected, _BLUR_CURVE)
    mean_lap = cla.get("mean_laplacian_variance", 200)
    p_lap = _piecewise_penalty(mean_lap, _MEAN_LAP_CURVE)

    return _clamp(100.0 - _combine_penalties([p_exp, p_blur, p_lap]))


def score_action(detectors: dict, stream: dict) -> float:
    """动作质量: 运动异常 + 关节缺失 + 手部缺失"""
    total_joint_frames = detectors.get("motion_anomaly", {}).get("total_frames",
                         stream.get("joint_total_frames", 5400))

    ma = detectors.get("motion_anomaly", {})
    ma_affected = _affected_ratio(ma.get("issues", []))
    p_ma = _piecewise_penalty(ma_affected, _MOTION_CURVE)

    jm = detectors.get("joint_missing", {})
    missing_frames = jm.get("total_missing_frames", 0)
    extra_missing = max(0, missing_frames - 2)
    missing_ratio = extra_missing / max(total_joint_frames, 1)
    p_jm = _piecewise_penalty(missing_ratio, _JOINT_MISS_CURVE)

    hm = detectors.get("hand_missing", {})
    l_ratio = hm.get("left_hand_missing_ratio", 0)
    r_ratio = hm.get("right_hand_missing_ratio", 0)
    avg_hand_missing = (l_ratio + r_ratio) / 2
    p_hm = _piecewise_penalty(avg_hand_missing, _HAND_MISS_CURVE)

    return _clamp(100.0 - _combine_penalties([p_ma, p_jm, p_hm]))


def score_temporal(detectors: dict, stream: dict) -> float:
    """时序质量: 帧率稳定性 + 数据同步"""
    fr = detectors.get("framerate", {})
    interval_cv = fr.get("interval_cv", 0)
    p_fr = _piecewise_penalty(interval_cv, _FRAMERATE_CV_CURVE)

    sync = detectors.get("data_sync", {})
    sync_ratio = sync.get("duration_ratio", 1.0)
    sync_dev = abs(1.0 - sync_ratio)
    p_sync = _piecewise_penalty(sync_dev, _SYNC_DEV_CURVE)

    return _clamp(100.0 - _combine_penalties([p_fr, p_sync]))


def score_content(detectors: dict, stream: dict) -> float:
    """内容质量: 语义噪声 + 姿态冻结 + 视频静止"""
    video_dur = stream.get("video_duration_sec", 60)

    sn = detectors.get("semantic_noise", {})
    noise_affected = _affected_ratio(sn.get("issues", []))
    p_sn = _piecewise_penalty(noise_affected, _SEMANTIC_NOISE_CURVE)

    pf = detectors.get("pose_freeze", {})
    freeze_sec = pf.get("total_freeze_seconds", 0)
    freeze_ratio = freeze_sec / max(video_dur, 1)
    p_pf = _piecewise_penalty(freeze_ratio, _POSE_FREEZE_CURVE)

    vs = detectors.get("video_static", {})
    static_sec = vs.get("total_static_seconds", 0)
    static_ratio = static_sec / max(video_dur, 1)
    p_vs = _piecewise_penalty(static_ratio, _VIDEO_STATIC_CURVE)

    return _clamp(100.0 - _combine_penalties([p_sn, p_pf, p_vs]))


def _combine_penalties(penalties: list[float]) -> float:
    """
    合并同一维度内多个指标的扣分:
      total = max(p) + 0.6 * sum(其余 p)
    解释:
      - 若仅一个指标有问题: 扣分 = 该指标的扣分 (最大保留)
      - 多指标同时有问题: 主导项全扣 + 次要项 60% 加成
      - 比单纯求和温和、比 max 严厉, 兼顾"主因突出"和"协同恶化"
    """
    penalties = [p for p in penalties if p > 0]
    if not penalties:
        return 0.0
    penalties.sort(reverse=True)
    return penalties[0] + 0.6 * sum(penalties[1:])


# 各维度权重 — 针对 VLA (VLM pretrain) 场景调优
WEIGHTS = {
    "visual":   0.30,   # 视觉是 VLM 的核心输入
    "action":   0.30,   # 动作监督信号质量
    "temporal": 0.15,   # 时序一致性
    "content":  0.25,   # 有效内容占比
}


@dataclass
class QualityScore:
    visual: float = 0.0
    action: float = 0.0
    temporal: float = 0.0
    content: float = 0.0
    overall: float = 0.0
    grade: str = "C"


def compute_quality_score(qi: dict) -> QualityScore:
    detectors = qi.get("detectors", {})
    stream = qi.get("stream_info", {})

    qs = QualityScore()
    qs.visual = score_visual(detectors, stream)
    qs.action = score_action(detectors, stream)
    qs.temporal = score_temporal(detectors, stream)
    qs.content = score_content(detectors, stream)

    weighted = (
        WEIGHTS["visual"]   * qs.visual   +
        WEIGHTS["action"]   * qs.action   +
        WEIGHTS["temporal"] * qs.temporal +
        WEIGHTS["content"]  * qs.content
    )

    # ─── 跨维度协同惩罚 ───
    # "短板效应": 取最低维度分作为天花板的拉低因子
    # min_dim 低于 80 时, 整体被显著拉低; 这样可以避免"四个维度都中等差但加权后还能 90+"
    min_dim = min(qs.visual, qs.action, qs.temporal, qs.content)
    if min_dim < 80:
        # min_dim=80 → 不扣; min_dim=50 → 扣 (80-50)*0.4 = 12 分
        weighted -= (80 - min_dim) * 0.4

    # "多维度同时有问题"惩罚: 计算"低于 90 分的维度数"
    weak_dims = sum(1 for s in (qs.visual, qs.action, qs.temporal, qs.content) if s < 90)
    if weak_dims >= 2:
        weighted -= 3 * (weak_dims - 1)   # 2 个弱项 -3, 3 个 -6, 4 个 -9

    qs.overall = _clamp(weighted)

    # 分级阈值:
    # A: >= 95
    # B: [90, 95)
    # C: < 90
    if qs.overall >= 95:
        qs.grade = "A"
    elif qs.overall >= 90:
        qs.grade = "B"
    else:
        qs.grade = "C"

    return qs


# ============================================================
# 总分 → 0~5 数值化质量等级 (写入 task_prompt 的 quality 字段)
# 区间约定: 左闭右开
#   [95, +inf) -> 5
#   [90, 95)   -> 4
#   [85, 90)   -> 3
#   [80, 85)   -> 2
#   [70, 80)   -> 1
#   ( -inf, 70) -> 0
# ============================================================

def score_to_quality(score: float) -> int:
    if score >= 95:
        return 5
    if score >= 90:
        return 4
    if score >= 85:
        return 3
    if score >= 80:
        return 2
    if score >= 70:
        return 1
    return 0


# ============================================================
# 扫描与报告
# ============================================================

@dataclass
class SessionResult:
    path: str
    hard_filter: HardFilterResult
    quality_score: QualityScore | None = None


def scan_directory(root: Path) -> list[SessionResult]:
    """递归扫描目录下所有 quality_inspection.json"""
    results: list[SessionResult] = []

    for dirpath, _dirs, files in os.walk(root):
        if "quality_inspection.json" not in files:
            continue
        qi_path = Path(dirpath) / "quality_inspection.json"
        session_path = str(Path(dirpath))

        try:
            with open(qi_path, "r", encoding="utf-8") as f:
                qi = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            results.append(SessionResult(
                path=session_path,
                hard_filter=HardFilterResult(passed=False, reasons=[f"json_read_error: {e}"]),
            ))
            continue

        hf = hard_filter(qi)
        qs = compute_quality_score(qi) if hf.passed else None
        results.append(SessionResult(path=session_path, hard_filter=hf, quality_score=qs))

    results.sort(key=lambda r: (
        not r.hard_filter.passed,
        -(r.quality_score.overall if r.quality_score else -1),
    ))
    return results


def print_summary(results: list[SessionResult]) -> None:
    total = len(results)
    rejected = sum(1 for r in results if not r.hard_filter.passed)
    passed = total - rejected

    grade_counts = {"A": 0, "B": 0, "C": 0}
    scores = []
    for r in results:
        if r.quality_score:
            grade_counts[r.quality_score.grade] += 1
            scores.append(r.quality_score.overall)

    print(f"\n{'='*70}")
    print(f"  质量筛选报告")
    print(f"{'='*70}")
    print(f"  扫描总数:     {total}")
    print(f"  硬过滤淘汰:   {rejected}  ({rejected/max(total,1)*100:.1f}%)")
    print(f"  通过硬过滤:   {passed}  ({passed/max(total,1)*100:.1f}%)")
    if scores:
        print(f"  平均质量分:   {sum(scores)/len(scores):.1f}")
        print(f"  分数范围:     {min(scores):.1f} ~ {max(scores):.1f}")
        print(f"  等级分布:     A={grade_counts['A']}  B={grade_counts['B']}  C={grade_counts['C']}")
    print(f"{'='*70}")

    if rejected > 0:
        print(f"\n  --- 被硬过滤淘汰的会话 ---")
        for r in results:
            if not r.hard_filter.passed:
                print(f"    ✗ {r.path}")
                print(f"      原因: {', '.join(r.hard_filter.reasons)}")

    for grade in ("A", "B", "C"):
        grade_sessions = [r for r in results if r.quality_score and r.quality_score.grade == grade]
        if grade_sessions:
            print(f"\n  --- 等级 {grade} ({len(grade_sessions)} 个) ---")
            for r in grade_sessions:
                qs = r.quality_score
                print(f"    {r.path}")
                print(f"      总分={qs.overall:.1f}  视觉={qs.visual:.0f}  "
                      f"动作={qs.action:.0f}  时序={qs.temporal:.0f}  内容={qs.content:.0f}")


def save_report(results: list[SessionResult], output_path: str) -> None:
    report = {
        "total": len(results),
        "rejected": sum(1 for r in results if not r.hard_filter.passed),
        "sessions": [],
    }
    for r in results:
        entry = {
            "path": r.path,
            "hard_filter_passed": r.hard_filter.passed,
            "hard_filter_reasons": r.hard_filter.reasons,
        }
        if r.quality_score:
            entry["quality_score"] = asdict(r.quality_score)
        report["sessions"].append(entry)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  报告已保存: {output_path}")


def save_session_list(results: list[SessionResult], output_path: str,
                      min_grade: str = "C", min_score: float = 0) -> int:
    grade_order = {"A": 3, "B": 2, "C": 1}
    min_grade_val = grade_order.get(min_grade, 1)

    selected = []
    for r in results:
        if not r.hard_filter.passed or not r.quality_score:
            continue
        qs = r.quality_score
        if grade_order.get(qs.grade, 0) >= min_grade_val and qs.overall >= min_score:
            selected.append(r.path)

    with open(output_path, "w", encoding="utf-8") as f:
        for p in selected:
            f.write(p + "\n")
    print(f"\n  会话列表已保存: {output_path}  ({len(selected)} 个会话)")
    return len(selected)


def main():
    parser = argparse.ArgumentParser(
        description="Pico EgoData 质量筛选 (面向 VLA 预训练)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("data_dir", type=str,
                        help="数据根目录 (递归搜索 quality_inspection.json)")
    parser.add_argument("--report", type=str, default=None,
                        help="输出 JSON 报告路径")
    parser.add_argument("--output-list", type=str, default=None,
                        help="输出筛选后的会话路径列表 (每行一个路径)")
    parser.add_argument("--min-grade", choices=["A", "B", "C"], default="B",
                        help="最低等级 (默认 B, 即保留 A+B)")
    parser.add_argument("--min-score", type=float, default=0,
                        help="最低质量分 (默认 0, 与 --min-grade 取交集)")
    parser.add_argument("--verbose", action="store_true",
                        help="显示详细信息")

    args = parser.parse_args()
    root = Path(args.data_dir)
    if not root.is_dir():
        print(f"错误: 目录不存在: {root}", file=sys.stderr)
        sys.exit(1)

    print(f"  扫描目录: {root} ...")
    results = scan_directory(root)
    if not results:
        print("  未找到任何 quality_inspection.json")
        sys.exit(0)

    print_summary(results)

    if args.report:
        save_report(results, args.report)

    if args.output_list:
        save_session_list(results, args.output_list,
                          min_grade=args.min_grade, min_score=args.min_score)


if __name__ == "__main__":
    main()
