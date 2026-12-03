"""Small standalone SDK recognition probe; never connects to a robot.

XYZ is the SDK's first detected feature, not the board center or board pose.
No camera user sets are saved or edited by this script.
"""
import argparse
import math

from camera.capture import check

BOARDS = ("BDB-5", "BDB-6", "BDB-7", "OCB-5", "OCB-10", "OCB-15",
          "OCB-20", "CGB-20", "CGB-35", "CGB-50")


def recognize(camera, calibration, image_factory, point_factory, timeout_ms=20000):
    """Two sequential SDK calls: keep the board and camera still throughout.

    Return an owned annotated image and raw SDK XYZ. Failure never returns a
    previous detection. Factories allow offline tests without importing the SDK.
    """
    image = image_factory()
    check(calibration.test_recognition(camera, image, timeout_ms), "标定板识别测试失败")
    if image.is_empty():
        raise RuntimeError("SDK 返回了空识别图像")
    point = point_factory()
    check(calibration.extract_current_image_first_corner(camera, point, timeout_ms),
          "提取标定板首个特征点失败")
    xyz = tuple(float(getattr(point, axis)) for axis in ("x", "y", "z"))
    if not all(math.isfinite(v) for v in xyz) or xyz == (0.0, 0.0, 0.0):
        raise RuntimeError(f"SDK 返回无效特征点：{xyz}")
    return image.data().copy(), xyz


def main(argv=None):
    parser = argparse.ArgumentParser(description="仅测试标定板识别与首个特征点，不连接机械臂")
    parser.add_argument("--board", required=True, choices=BOARDS,
                        help="按标定板实际型号填写，不要根据圆点外观猜测")
    parser.add_argument("--ip", help="相机 IP；省略时仅在发现唯一相机时连接")
    parser.add_argument("--no-window", action="store_true", help="只输出坐标，不打开识别窗口")
    args = parser.parse_args(argv)

    from mecheye.area_scan_3d_camera import Camera, HandEyeCalibration, Color2DImage
    from mecheye.shared import PointXYZ

    camera = Camera()
    try:
        target = args.ip
        if not target:
            cameras = Camera.discover_cameras()
            if len(cameras) != 1:
                raise RuntimeError(f"发现 {len(cameras)} 台相机，请用 --ip 明确指定目标相机")
            target = cameras[0]
        check(camera.connect(target), "连接相机失败")
        calibration = HandEyeCalibration()
        model = getattr(HandEyeCalibration, "CalibrationBoardModel_" + args.board.replace("-", "_"))
        check(calibration.initialize_calibration(
            camera, HandEyeCalibration.CameraMountingMode_EyeInHand, model), "初始化识别失败")
        print("请保持相机和标定板静止；正在进行两次顺序 SDK 调用……", flush=True)
        image, xyz = recognize(camera, calibration, Color2DImage, PointXYZ)
        print(f"识别成功。首个特征点 SDK 原始 XYZ：X={xyz[0]:.6f}, Y={xyz[1]:.6f}, Z={xyz[2]:.6f}")
        print("这是单个特征点，不是板中心、完整位姿或机器人基坐标。")
        print("当前 API 注释未明确此接口单位/坐标系，使用前需实机核对；程序不做单位换算。")
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        camera.disconnect()

    if not args.no_window:
        import cv2
        title = "Calibration board - SDK recognition (press any key to close)"
        # SDK Color2DImage uses BGR, consistent with the capture preview.
        height, width = image.shape[:2]
        scale = min(1100 / width, 700 / height, 1.0)
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, max(1, round(width * scale)), max(1, round(height * scale)))
        try:
            cv2.imshow(title, image)
            while cv2.waitKey(50) < 0:
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cv2.destroyAllWindows()
