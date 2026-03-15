#!/usr/bin/env python3
import os
import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

# --- ADDED: for v4l2-ctl settings (only parameter setting) ---
import subprocess
import time


class StereoCamPub(Node):
    def __init__(self):
        super().__init__('stereo_cam_pub')

        # -------- Parameters --------
        self.declare_parameter('left_index', 0)
        self.declare_parameter('right_index', 1)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30)
        self.declare_parameter('calib_npz', '')  # path to your stereo_calibration.npz

        self.left_index = int(self.get_parameter('left_index').value)
        self.right_index = int(self.get_parameter('right_index').value)
        self.width = int(self.get_parameter('width').value)
        self.height = int(self.get_parameter('height').value)
        self.fps = int(self.get_parameter('fps').value)
        calib_path = str(self.get_parameter('calib_npz').value)

        self.bridge = CvBridge()

        # -------- Publishers --------
        # Keep raw topics if you still want them for debugging
        #self.pub_left_raw = self.create_publisher(Image, '/left/image_raw', 10)
        #self.pub_right_raw = self.create_publisher(Image, '/right/image_raw', 10)

        # Rectified outputs (use these for disparity)
        self.pub_left_rect = self.create_publisher(Image, '/left/image_rect', 10)
        self.pub_right_rect = self.create_publisher(Image, '/right/image_rect', 10)

        # CameraInfo (we’ll publish same topic names you already use)
        self.pub_left_info = self.create_publisher(CameraInfo, '/left/camera_info', 10)
        self.pub_right_info = self.create_publisher(CameraInfo, '/right/camera_info', 10)

        # -------- Load calibration (.npz) --------
        self.cal = None
        self.have_calib = False

        self.KL = self.DL = self.KR = self.DR = None
        self.RL = self.RR = None
        self.PL = self.PR = None

        if calib_path:
            calib_path = os.path.expanduser(calib_path)
            if not os.path.exists(calib_path):
                self.get_logger().error(f"Calibration file not found: {calib_path}")
                raise RuntimeError("calib_npz path invalid")

            self.cal = np.load(calib_path)
            keys = self.cal.files
            self.get_logger().info(f"Loaded npz: {calib_path}")
            self.get_logger().info(f"NPZ keys: {keys}")

            required = ["mtxL", "distL", "mtxR", "distR", "RL", "RR", "PL", "PR"]
            missing = [k for k in required if k not in keys]
            if missing:
                self.get_logger().error(f"Missing keys in npz: {missing}")
                raise RuntimeError("npz missing required calibration arrays")

            self.KL = self.cal["mtxL"]
            self.DL = self.cal["distL"].reshape(-1)
            self.KR = self.cal["mtxR"]
            self.DR = self.cal["distR"].reshape(-1)
            self.RL = self.cal["RL"]
            self.RR = self.cal["RR"]
            self.PL = self.cal["PL"]
            self.PR = self.cal["PR"]

            self.have_calib = True
        else:
            self.get_logger().warn("No calib_npz provided. Will publish raw only (rectify disabled).")

        # -------- Precompute rectification maps --------
        self.mapL1 = self.mapL2 = None
        self.mapR1 = self.mapR2 = None

        if self.have_calib:
            size = (self.width, self.height)

            # Use rectification matrices directly from npz (RL/RR) and projection (PL/PR)
            # Note: For initUndistortRectifyMap: newCameraMatrix should be 3x3, so we pass PL[:3,:3]
            newKL = self.PL[:3, :3]
            newKR = self.PR[:3, :3]

            self.mapL1, self.mapL2 = cv2.initUndistortRectifyMap(
                self.KL, self.DL, self.RL, newKL, size, cv2.CV_16SC2
            )
            self.mapR1, self.mapR2 = cv2.initUndistortRectifyMap(
                self.KR, self.DR, self.RR, newKR, size, cv2.CV_16SC2
            )

            self.get_logger().info("Rectification maps created. Publishing /left/right image_rect.")

        # -------- V4L2 settings (ADDED: only parameter setting) --------
        def _run(cmd: str):
            subprocess.run(cmd, shell=True, check=False)

        def _config_cam(dev: str):
            # Force MJPG 640x480
            _run(f"v4l2-ctl -d {dev} --set-fmt-video=width={self.width},height={self.height},pixelformat=YUYV")

            # Manual exposure, fixed fps behavior
            _run(f"v4l2-ctl -d {dev} -c auto_exposure=1")
            _run(f"v4l2-ctl -d {dev} -c exposure_dynamic_framerate=0")
            _run(f"v4l2-ctl -d {dev} -c exposure_time_absolute=70")
            _run(f"v4l2-ctl -d {dev} -c gain=0")

            # LOCK WB
            _run(f"v4l2-ctl -d {dev} -c white_balance_automatic=0")
            _run(f"v4l2-ctl -d {dev} -c white_balance_temperature=4000")

            # Power line frequency = 50 Hz (mode 1)
            _run(f"v4l2-ctl -d {dev} -c power_line_frequency=1")

            # PRINT CURRENT VALUES
            self.get_logger().info(f"[{dev}] CURRENT CAMERA SETTINGS")
            _run(f"v4l2-ctl -d {dev} --get-fmt-video")
            _run(
                f"v4l2-ctl -d {dev} --get-ctrl="
                f"auto_exposure,"
                f"exposure_dynamic_framerate,"
                f"exposure_time_absolute,"
                f"gain,"
                f"white_balance_automatic,"
                f"white_balance_temperature,"
                f"power_line_frequency"
            )

        _config_cam(f"/dev/video{self.left_index}")
        _config_cam(f"/dev/video{self.right_index}")
        time.sleep(0.2)
        # -------- End V4L2 settings --------

        # -------- Open cameras --------
        self.capL = cv2.VideoCapture(self.left_index, cv2.CAP_V4L2)
        self.capR = cv2.VideoCapture(self.right_index, cv2.CAP_V4L2)
        self.capL.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.capR.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.capL.isOpened() or not self.capR.isOpened():
            self.get_logger().error("Could not open one or both cameras.")
            raise RuntimeError("Camera open failed")

        #self.capL.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        #self.capR.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

        self.capL.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capL.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capL.set(cv2.CAP_PROP_FPS, self.fps)

        self.capR.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capR.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capR.set(cv2.CAP_PROP_FPS, self.fps)

        # -------- Timer loop --------
        self.timer = self.create_timer(1.0 / float(self.fps), self.loop)

        self.get_logger().info(
            f"Stereo publisher running: L={self.left_index}, R={self.right_index}, "
            f"{self.width}x{self.height}@{self.fps}"
        )

    def make_cam_info(self, stamp, frame_id, side: str) -> CameraInfo:
        msg = CameraInfo()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.width = self.width
        msg.height = self.height
        msg.distortion_model = "plumb_bob"

        if not self.have_calib:
            msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
            msg.k = [0.0] * 9
            msg.r = [0.0] * 9
            msg.p = [0.0] * 12
            return msg

        if side == "left":
            K, D, R, P = self.KL, self.DL, self.RL, self.PL
        else:
            K, D, R, P = self.KR, self.DR, self.RR, self.PR

        msg.k = np.array(K).reshape(-1).tolist()[:9]
        msg.d = np.array(D).reshape(-1).tolist()
        msg.r = np.array(R).reshape(-1).tolist()[:9]
        msg.p = np.array(P).reshape(-1).tolist()[:12]
        return msg

    def loop(self):
        # Grab first (sync capture)
        self.capL.grab()
        self.capR.grab()

        # Then retrieve
        retL, frameL = self.capL.retrieve()
        retR, frameR = self.capR.retrieve()

        if not retL or not retR:
            self.get_logger().warn("Failed to read one or both frames.")
            return

        # Ensure expected size (some cams don’t obey settings perfectly)
        if frameL.shape[1] != self.width or frameL.shape[0] != self.height:
            frameL = cv2.resize(frameL, (self.width, self.height))
        if frameR.shape[1] != self.width or frameR.shape[0] != self.height:
            frameR = cv2.resize(frameR, (self.width, self.height))

        stamp = self.get_clock().now().to_msg()

        # Publish raw (optional, for debugging)
        #rawL_msg = self.bridge.cv2_to_imgmsg(frameL, encoding='bgr8')
        #rawR_msg = self.bridge.cv2_to_imgmsg(frameR, encoding='bgr8')
        #rawL_msg.header.stamp = stamp
        #rawR_msg.header.stamp = stamp
        #rawL_msg.header.frame_id = "left_camera"
        #rawR_msg.header.frame_id = "right_camera"
        #self.pub_left_raw.publish(rawL_msg)
        #self.pub_right_raw.publish(rawR_msg)

        # Rectify if calibration is available
        if self.have_calib and self.mapL1 is not None:
            rectL = cv2.remap(frameL, self.mapL1, self.mapL2, interpolation=cv2.INTER_LINEAR)
            rectR = cv2.remap(frameR, self.mapR1, self.mapR2, interpolation=cv2.INTER_LINEAR)
        else:
            rectL, rectR = frameL, frameR

        rectL_msg = self.bridge.cv2_to_imgmsg(rectL, encoding='bgr8')
        rectR_msg = self.bridge.cv2_to_imgmsg(rectR, encoding='bgr8')
        rectL_msg.header.stamp = stamp
        rectR_msg.header.stamp = stamp
        rectL_msg.header.frame_id = "left_camera"
        rectR_msg.header.frame_id = "right_camera"

        left_info = self.make_cam_info(stamp, "left_camera", "left")
        right_info = self.make_cam_info(stamp, "right_camera", "right")

        self.pub_left_rect.publish(rectL_msg)
        self.pub_right_rect.publish(rectR_msg)
        self.pub_left_info.publish(left_info)
        self.pub_right_info.publish(right_info)

    def destroy_node(self):
        try:
            self.capL.release()
            self.capR.release()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = StereoCamPub()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
