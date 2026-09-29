"""Interactive capture utility for a Mech-Eye PRO M (Mech-Eye SDK 2.5 API)."""

from __future__ import annotations

import argparse
import ctypes
import tempfile
from pathlib import Path

import cv2
import numpy as np

from camera.capture import capture, save_capture
from project_paths import CAPTURES


WINDOW_NAME = "Mech-Eye PRO M"


def check(status, action: str) -> None:
    if not status.is_ok():
        raise RuntimeError(f"{action} (SDK {status.error_code}): {status.error_description}")


def connect(camera, index: int):
    from mecheye.area_scan_3d_camera import Camera

    infos = Camera.discover_cameras()
    if not infos:
        raise RuntimeError("未发现相机。请检查供电、网线、IP 网段和 Mech-Eye Viewer。")
    for i, info in enumerate(infos):
        print(f"[{i}] {info}")
    if not 0 <= index < len(infos):
        raise ValueError(f"相机编号 {index} 无效，共发现 {len(infos)} 台")
    check(camera.connect(infos[index]), "连接相机失败")
    print(f"已连接相机 [{index}]")


def manage_parameters(camera, args) -> None:
    manager = camera.user_set_manager()
    if args.list_groups:
        status, names = manager.get_all_user_set_names()
        check(status, "读取参数组失败")
        print("参数组:", ", ".join(names))
    if args.group:
        check(manager.select_user_set(args.group), "装载参数组失败")
        print("已装载参数组:", args.group)
    user_set = manager.current_user_set()
    status, name = user_set.get_name()
    check(status, "读取当前参数组失败")
    print("当前参数组:", name)
    methods = {
        "float": ("get_float_value", "set_float_value"),
        "int": ("get_int_value", "set_int_value"),
        "float-array": ("get_float_array_value", "set_float_array_value"),
        "enum": ("get_enum_value", "set_enum_value"),
        "bool": ("get_bool_value", "set_bool_value"),
    }
    getter, setter = methods[args.param_type]
    if args.get_param:
        status, value = getattr(user_set, getter)(args.get_param)
        check(status, f"读取参数 {args.get_param} 失败")
        print(f"{args.get_param} = {value}")
    if args.set_param:
        param_name, raw = args.set_param
        if args.param_type == "float":
            value = float(raw)
        elif args.param_type == "int":
            value = int(raw)
        elif args.param_type == "float-array":
            value = [float(item) for item in raw.split(",")]
        elif args.param_type == "bool":
            if raw.lower() not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                raise ValueError("布尔参数请使用 true/false")
            value = raw.lower() in ("1", "true", "yes", "on")
        else:
            # SDK enum setters expect the Value_* constant of the parameter class.
            import mecheye.area_scan_3d_camera as api

            parameter_class = getattr(api, param_name, None)
            value = getattr(parameter_class, f"Value_{raw}", None)
            if value is None:
                raise ValueError(f"未知枚举值: {param_name}.Value_{raw}")
        check(getattr(user_set, setter)(param_name, value), f"写入参数 {param_name} 失败")
        status, confirmed = getattr(user_set, getter)(param_name)
        check(status, f"回读参数 {param_name} 失败")
        print(f"{param_name} = {confirmed} (已回读)")
        if args.save_group:
            check(user_set.save_all_parameters_to_device(), "保存参数组失败")
            print("参数已保存到相机当前参数组")


def render_jet(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    gray = np.zeros(depth.shape, np.uint8)
    if np.any(valid):
        low, high = np.percentile(depth[valid], (2, 98))
        if high <= low:
            high = low + 1
        gray[valid] = np.clip((depth[valid] - low) * 255 / (high - low), 0, 255).astype(np.uint8)
    jet = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    jet[~valid] = 0
    return jet


def show_point_cloud(frame) -> None:
    from mecheye.shared import FileFormat_PLY
    import open3d as o3d

    with tempfile.TemporaryDirectory() as temp:
        path = str(Path(temp) / "cloud_textured.ply")
        check(frame.save_textured_point_cloud(FileFormat_PLY, path), "生成点云预览失败")
        cloud = o3d.io.read_point_cloud(path)
        if cloud.is_empty():
            raise RuntimeError("点云为空")
        o3d.visualization.draw_geometries([cloud], window_name="Mech-Eye textured point cloud")


def initial_window_size(image_width: int, image_height: int) -> tuple[int, int]:
    """Fit the entire side-by-side image on the primary display."""
    try:
        screen_width = ctypes.windll.user32.GetSystemMetrics(0)
        screen_height = ctypes.windll.user32.GetSystemMetrics(1)
    except AttributeError:
        screen_width, screen_height = 1600, 900
    scale = min(0.9 * screen_width / image_width,
                0.8 * screen_height / image_height, 1.0)
    return max(1, int(image_width * scale)), max(1, int(image_height * scale))


def preview(camera, output: Path) -> None:
    shot = capture(camera)
    mode = "jet"
    print("按键: C/空格重新拍照，J 深度 Jet，T SDK对齐纹理，P 查看点云，Enter 保存，Q/Esc 退出")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    window_sized = False
    try:
        while True:
            image2d, depth = shot.image2d, shot.depth
            color = cv2.cvtColor(image2d, cv2.COLOR_GRAY2BGR) if image2d.ndim == 2 else image2d
            shown = render_jet(depth) if mode == "jet" else shot.aligned_bgr
            height = min(color.shape[0], shown.shape[0], 720)
            left = cv2.resize(color, (int(color.shape[1] * height / color.shape[0]), height))
            right = cv2.resize(shown, (int(shown.shape[1] * height / shown.shape[0]), height))
            canvas = np.hstack((left, right))
            cv2.putText(canvas, f"2D | {mode.upper()}  C capture  J/T mode  P cloud  Enter save  Q quit",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if not window_sized:
                width, fitted_height = initial_window_size(canvas.shape[1], canvas.shape[0])
                cv2.resizeWindow(WINDOW_NAME, width, fitted_height)
                window_sized = True
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKeyEx(30)
            if key in (ord("q"), ord("Q"), 27):
                break
            try:
                if key in (ord("c"), ord("C"), 32):
                    shot = capture(camera)
                    print("拍照完成")
                elif key in (ord("j"), ord("J")):
                    mode = "jet"
                elif key in (ord("t"), ord("T")):
                    mode = "texture"
                elif key in (ord("p"), ord("P")):
                    show_point_cloud(shot.frame)
                elif key in (10, 13):
                    folder = save_capture(shot, output, {"depth_jet.png": render_jet(shot.depth)})
                    print("已保存:", folder)
            except (RuntimeError, ImportError, OSError, ValueError) as exc:
                print(f"操作失败: {exc}")
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mech-Eye PRO M 拍照与参数控制")
    parser.add_argument("--camera", type=int, default=0, help="发现列表中的相机编号")
    parser.add_argument("--group", help="装载相机中的参数组")
    parser.add_argument("--list-groups", action="store_true")
    parser.add_argument("--get-param", metavar="NAME")
    parser.add_argument("--set-param", nargs=2, metavar=("NAME", "VALUE"))
    parser.add_argument("--param-type", choices=("float", "int", "float-array", "enum", "bool"), default="float")
    parser.add_argument("--save-group", action="store_true", help="写参数后保存到当前参数组")
    parser.add_argument("--no-preview", action="store_true", help="只执行参数操作")
    parser.add_argument("--output", type=Path, default=CAPTURES)
    args = parser.parse_args()
    try:
        from mecheye.area_scan_3d_camera import Camera
    except ImportError as exc:
        parser.exit(1, f"缺少 MechEyeAPI；请先安装 Mech-Eye SDK 并运行 pip install -r requirements.txt\n{exc}\n")
    camera = Camera()
    connected = False
    try:
        connect(camera, args.camera)
        connected = True
        manage_parameters(camera, args)
        if not args.no_preview:
            preview(camera, args.output)
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"错误: {exc}\n")
    finally:
        if connected:
            camera.disconnect()


if __name__ == "__main__":
    main()
