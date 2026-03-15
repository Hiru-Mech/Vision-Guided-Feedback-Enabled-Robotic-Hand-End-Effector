#!/usr/bin/env python3
"""
Stereo Disparity Node (ROS2) - Robust to missing cv2 SGBM mode constants.

Fixes:
- Does NOT require cv2.STEREO_SGBM_MODE_* names (uses safe integer fallback).
- Keeps WLS filtering if cv2.ximgproc exists; otherwise gracefully falls back to
  publishing only left disparity (still 32FC1 + color).

Topics:
Sub:
  /left/image_rect   (sensor_msgs/Image, bgr8)
  /right/image_rect  (sensor_msgs/Image, bgr8)

Pub:
  /disparity/image_raw    (sensor_msgs/Image, 32FC1 disparity in pixels)
  /disparity/image_color  (sensor_msgs/Image, bgr8 colorized disparity)

Notes:
- OpenCV StereoSGBM mode values are:
    0=SGBM, 1=HH, 2=3WAY, 3=HH4
- Some OpenCV builds (like yours) may not expose enum names (HH/HH4/etc.) in Python.
"""

import rclpy
from rclpy.node import Node

import cv2
import numpy as np

from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class StereoDisparityNode(Node):
    def __init__(self):
        super().__init__('stereo_disparity_node')

        self.bridge = CvBridge()

        # ---------- Subscribers ----------
        self.sub_left = self.create_subscription(
            Image, '/left/image_rect', self.left_cb, 10)
        self.sub_right = self.create_subscription(
            Image, '/right/image_rect', self.right_cb, 10)

        # ---------- Publishers ----------
        self.pub_disp_raw = self.create_publisher(
            Image, '/disparity/image_raw', 10)
        self.pub_disp_color = self.create_publisher(
            Image, '/disparity/image_color', 10)

        self.left_img = None
        self.right_img = None
        self.left_header = None

        # ---------- StereoSGBM parameters ----------
        window_size = 5
        min_disp = 0
        num_disp = 16 * 18  # must be divisible by 16

        # ---------- SAFE SGBM mode selection ----------
        # Prefer cv2 constant if present, otherwise use numeric value.
        # 0=SGBM, 1=HH, 2=3WAY, 3=HH4
        mode_3way = getattr(cv2, "STEREO_SGBM_MODE_SGBM_3WAY", 3)
        self.sgbm_mode = int(mode_3way)  # 2 is 3WAY

        self.left_matcher = cv2.StereoSGBM_create(
            minDisparity=min_disp,
            numDisparities=num_disp,
            blockSize=window_size,
            P1=8 * 3 * window_size**2,
            P2=32 * 3 * window_size**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=self.sgbm_mode
        )

        # ---------- WLS (optional; requires ximgproc) ----------
        self.has_ximgproc = hasattr(cv2, "ximgproc")

        if self.has_ximgproc:
            try:
                self.right_matcher = cv2.ximgproc.createRightMatcher(self.left_matcher)

                self.wls = cv2.ximgproc.createDisparityWLSFilter(
                    matcher_left=self.left_matcher
                )
                self.wls.setLambda(8000)
                self.wls.setSigmaColor(1.5)

                self.get_logger().info(
                    f"Stereo disparity node started (SGBM mode={self.sgbm_mode}) + WLS. "
                    "Publishes raw + color disparity."
                )
            except Exception as e:
                # If ximgproc exists but fails (rare), fall back cleanly
                self.has_ximgproc = False
                self.right_matcher = None
                self.wls = None
                self.get_logger().warn(
                    f"cv2.ximgproc present but failed to init WLS/RightMatcher: {e}. "
                    "Falling back to left-only disparity."
                )
        else:
            self.right_matcher = None
            self.wls = None
            self.get_logger().warn(
                "OpenCV ximgproc not found. Publishing left-only disparity (no WLS). "
                "If you need WLS, install an OpenCV build with ximgproc."
            )

    def left_cb(self, msg: Image):
        self.left_header = msg.header
        self.left_img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.compute()

    def right_cb(self, msg: Image):
        self.right_img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.compute()

    def compute(self):
        if self.left_img is None or self.right_img is None or self.left_header is None:
            return

        # Convert to grayscale
        grayL = cv2.cvtColor(self.left_img, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(self.right_img, cv2.COLOR_BGR2GRAY)

        # Histogram equalization (optional)
        grayL = cv2.equalizeHist(grayL)
        grayR = cv2.equalizeHist(grayR)

        # Compute left disparity (pixels as float32)
        dispL = self.left_matcher.compute(grayL, grayR).astype(np.float32) / 16.0

        if self.has_ximgproc and self.right_matcher is not None and self.wls is not None:
            # Right disparity
            dispR = self.right_matcher.compute(grayR, grayL).astype(np.float32) / 16.0
            # WLS filtering
            disp = self.wls.filter(dispL, grayL, None, dispR).astype(np.float32)
        else:
            # No WLS: publish dispL directly
            disp = dispL

        # Clean invalid values
        disp[~np.isfinite(disp)] = 0.0
        disp[disp < 0.0] = 0.0

        # ---------- Publish RAW disparity (32FC1) ----------
        disp_raw_msg = self.bridge.cv2_to_imgmsg(disp, encoding='32FC1')
        disp_raw_msg.header = self.left_header
        self.pub_disp_raw.publish(disp_raw_msg)

        # ---------- Publish COLOR disparity (BGR8) ----------
        disp_vis = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX)
        disp_vis = disp_vis.astype(np.uint8)
        disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_TURBO)

        disp_color_msg = self.bridge.cv2_to_imgmsg(disp_color, encoding='bgr8')
        disp_color_msg.header = self.left_header
        self.pub_disp_color.publish(disp_color_msg)

        # Clear frames (simple sync behavior)
        self.left_img = None
        self.right_img = None


def main():
    rclpy.init()
    node = StereoDisparityNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()