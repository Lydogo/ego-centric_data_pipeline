#!/usr/bin/env python3
"""
Pico 鱼眼视频去畸变 - 独立脚本
畸变模型: equiDis62 (等距鱼眼 + 6径向 + 2切向)

依赖: pip install opencv-python numpy

用法:
  python 01_video_undistort.py <data_dir> --camera-params /path/to/camera_params.json
  python 01_video_undistort.py <data_dir> --camera-params /path/to/camera_params.json --eye right --scale 0.8
  python 01_video_undistort.py <data_dir> --camera-params /path/to/camera_params.json -o custom_output.mp4

脚本会自动在 <data_dir> 下查找 CameraRecord*.mp4 视频（取文件名最短的匹配），
相机内参通过 --camera-params 指定路径，输出默认放到 <data_dir>/processed/ 下。
"""

import cv2
import numpy as np
import argparse
import glob
import json
import os
import sys
import time

CAMERA_PARAMS_FILENAME = "camera_params.json"


def find_camera_video(data_dir: str) -> str | None:
    """在数据目录下查找 CameraRecord*.mp4 文件，取文件名最短的那个（排除 _undistorted 等后缀变体）。"""
    matches = glob.glob(os.path.join(data_dir, "CameraRecord*.mp4"))
    if not matches:
        return None
    return min(matches, key=len)


def load_camera_params(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_equiDis62_maps(w, h, K, D, scale=1.0):
    """
    生成 cv2.remap 所需的映射表 (equiDis62 模型)。
    反向映射：对每个输出像素，计算其在畸变源图像中的对应坐标。

    Radial:     theta_d = theta * (1 + k1*θ² + k2*θ⁴ + k3*θ⁶ + k4*θ⁸ + k5*θ¹⁰ + k6*θ¹²)
    Tangential: Brown-Conrady (p1, p2)
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    fx_new = fx * scale
    fy_new = fy * scale
    cx_new = w / 2.0
    cy_new = h / 2.0

    u_dst, v_dst = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    x = (u_dst - cx_new) / fx_new
    y = (v_dst - cy_new) / fy_new

    r2 = x * x + y * y
    r = np.sqrt(r2)
    theta = np.arctan(r)

    theta2 = theta * theta
    theta4 = theta2 * theta2
    theta6 = theta4 * theta2
    theta8 = theta4 * theta4
    theta10 = theta8 * theta2
    theta12 = theta6 * theta6

    k = D
    dist_poly = np.ones_like(theta)
    if len(k) >= 1: dist_poly += k[0] * theta2
    if len(k) >= 2: dist_poly += k[1] * theta4
    if len(k) >= 3: dist_poly += k[2] * theta6
    if len(k) >= 4: dist_poly += k[3] * theta8
    if len(k) >= 5: dist_poly += k[4] * theta10
    if len(k) >= 6: dist_poly += k[5] * theta12

    theta_d = theta * dist_poly

    with np.errstate(divide="ignore", invalid="ignore"):
        scale_src = theta_d / r
    scale_src[r < 1e-9] = 1.0

    x_src = x * scale_src
    y_src = y * scale_src

    if len(k) >= 8:
        p1, p2 = k[6], k[7]
        r2_src = x_src ** 2 + y_src ** 2
        xy = x_src * y_src
        x_src += 2 * p1 * xy + p2 * (r2_src + 2 * x_src ** 2)
        y_src += p1 * (r2_src + 2 * y_src ** 2) + 2 * p2 * xy

    map_x = (K[0, 0] * x_src + K[0, 2]).astype(np.float32)
    map_y = (K[1, 1] * y_src + K[1, 2]).astype(np.float32)
    return map_x, map_y


def undistort_video(input_path, output_path, params=None, eye="left", scale=1.0):
    """
    对鱼眼视频进行去畸变并保存。

    :param input_path:  输入视频路径
    :param output_path: 输出视频路径
    :param params:      相机参数 dict (None 则使用内置默认参数)
    :param eye:         'left' 或 'right'
    :param scale:       输出焦距缩放 (< 1.0 视野更广, > 1.0 裁切更多)
    """
    if params is None:
        raise ValueError("必须提供 params 参数")

    if eye in params:
        eye_data = params[eye]
        ref_res = params.get("reference_resolution")
    elif "intrinsics" in params:
        eye_data = params
        ref_res = params.get("reference_resolution")
    else:
        raise ValueError(f"参数中找不到 '{eye}' 或 'intrinsics' 键")

    ref_K = eye_data["intrinsics"]
    ref_D = eye_data["distortion"]["coeffs"]

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"错误: 无法打开视频 {input_path}", file=sys.stderr)
        sys.exit(1)

    w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    is_stereo = w_in > h_in
    w_crop = w_in // 2 if is_stereo else w_in
    h_crop = h_in

    ref_h = ref_res["h"] if ref_res else h_crop
    ref_w = ref_res["w"] if ref_res else w_crop * 2
    scale_y = h_crop / float(ref_h)

    fx = ref_K["fx"] * scale_y
    fy = ref_K["fy"] * scale_y
    off_x = ref_K["cx"] - ref_w / 2.0
    off_y = ref_K["cy"] - ref_h / 2.0
    cx = w_crop / 2.0 + off_x * scale_y
    cy = h_crop / 2.0 + off_y * scale_y

    K_scaled = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    print(f"输入视频: {input_path}")
    print(f"  分辨率: {w_in}x{h_in}, FPS: {fps:.2f}, 总帧数: {total_frames}")
    print(f"  模式: {'双目(左右拼接)' if is_stereo else '单目'}, 选择: {eye}")
    print(f"  裁切/处理尺寸: {w_crop}x{h_crop}")
    print("正在计算映射表...")

    map1, map2 = compute_equiDis62_maps(w_crop, h_crop, K_scaled, ref_D, scale=scale)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    for codec in ("mp4v", "XVID", "avc1"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w_crop, h_crop))
        if writer.isOpened():
            break
    if not writer.isOpened():
        print("错误: 无法初始化视频编码器", file=sys.stderr)
        sys.exit(1)

    print(f"输出视频: {output_path}")
    print("开始处理...")

    count = 0
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if is_stereo:
            if eye == "left":
                img_in = frame[0:h_crop, 0:w_crop]
            else:
                img_in = frame[0:h_crop, w_crop:w_in]
        else:
            img_in = frame

        img_out = cv2.remap(img_in, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        writer.write(img_out)
        count += 1

        if count % 30 == 0 or count == total_frames:
            elapsed = time.time() - t_start
            speed = count / elapsed if elapsed > 0 else 0
            eta = (total_frames - count) / speed if speed > 0 else 0
            print(f"\r  进度: {count}/{total_frames} ({100*count/total_frames:.1f}%)  "
                  f"速度: {speed:.1f} fps  预计剩余: {eta:.0f}s", end="", flush=True)

    writer.release()
    cap.release()

    elapsed = time.time() - t_start
    print(f"\n完成! 共处理 {count} 帧, 耗时 {elapsed:.1f}s ({count/elapsed:.1f} fps)")
    print(f"输出文件: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Pico 鱼眼视频去畸变工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s example/ --camera-params params.json          # 自动查找视频，输出到 example/processed/
  %(prog)s example/ --camera-params params.json --eye right  # 处理右眼
  %(prog)s example/ --camera-params params.json --scale 0.7  # 缩小焦距(更广视野)
  %(prog)s example/ --camera-params params.json -o out.mp4   # 指定输出路径
        """,
    )
    parser.add_argument("data_dir", help="数据采集文件夹 (含 CameraRecord*.mp4)")
    parser.add_argument("-o", "--output", help="输出视频路径 (默认: <data_dir>/processed/Undistorted_CameraRecord.mp4)")
    parser.add_argument("--camera-params", required=True, help="camera_params.json 文件路径，或包含该文件的目录路径")
    parser.add_argument("--eye", choices=["left", "right"], default="right", help="选择左/右眼 (默认: right)")
    parser.add_argument("--scale", type=float, default=1.0, help="焦距缩放比例 (默认: 1.0)")
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(data_dir):
        print(f"错误: 目录不存在: {data_dir}", file=sys.stderr)
        sys.exit(1)

    input_video = find_camera_video(data_dir)
    if input_video is None:
        print(f"错误: 在 {data_dir} 下未找到 CameraRecord*.mp4 文件", file=sys.stderr)
        sys.exit(1)

    params_path = os.path.abspath(args.camera_params)
    if os.path.isdir(params_path):
        matches = glob.glob(os.path.join(params_path, "camera_params*.json"))
        if not matches:
            print(f"错误: 在 {params_path} 下未找到 camera_params*.json", file=sys.stderr)
            sys.exit(1)
        params_path = min(matches, key=len)
    if not os.path.isfile(params_path):
        print(f"错误: 未找到内参文件: {params_path}", file=sys.stderr)
        sys.exit(1)
    params = load_camera_params(params_path)
    print(f"加载相机参数: {params_path}")

    if args.output:
        output_path = args.output
    else:
        processed_dir = os.path.join(data_dir, "processed")
        os.makedirs(processed_dir, exist_ok=True)
        output_path = os.path.join(processed_dir, "Undistorted_CameraRecord.mp4")

    undistort_video(input_video, output_path, params=params, eye=args.eye, scale=args.scale)


if __name__ == "__main__":
    main()
