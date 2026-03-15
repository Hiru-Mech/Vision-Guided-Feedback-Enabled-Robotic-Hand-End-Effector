#!/usr/bin/env python3
"""
FastSAM Object Cloud Extractor (Cleaner primitive-fitting clouds)

WHAT THIS VERSION DOES (exactly what you asked):
✅ FastSAM runs on FULL image (no cropping).
✅ Gripper point and red exclusion box are INDEPENDENT:
   - Gripper point (for "nearest_gripper" distance): gripper_u_ratio, gripper_v_ratio
   - Exclusion box (fixed location): box_u_ratio, box_v_ratio, box_size_px
✅ Any object whose bbox overlaps the red box OR centroid inside red box is ignored.
✅ Debug shows ONLY:
   - pink gripper point
   - ONE big red exclusion box
   - green box for the selected object

Keeps your cloud pipeline:
- mask erosion
- min_disp validity
- robust depth + radius filtering
- publishes raw + clean clouds

CHANGE ADDED (ONLY):
✅ Publishes selected object 2D binary mask as mono8:
   - topic: /fastsam/selected_mask (or set by param 'mask_topic')
"""

import os
import numpy as np
import cv2

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header
from cv_bridge import CvBridge
from sensor_msgs_py import point_cloud2

from message_filters import Subscriber, ApproximateTimeSynchronizer

from ultralytics import FastSAM
from vision_msgs.msg import Detection2DArray, Detection2D, BoundingBox2D, ObjectHypothesisWithPose


def dist_point_to_bbox(px: int, py: int, x1: int, y1: int, x2: int, y2: int) -> float:
    """Euclidean distance from point (px,py) to axis-aligned bbox [x1,y1,x2,y2]. 0 if inside."""
    cx = min(max(px, x1), x2)
    cy = min(max(py, y1), y2)
    dx = px - cx
    dy = py - cy
    return float((dx * dx + dy * dy) ** 0.5)


def pack_rgb_u32_from_bgr(bgr: np.ndarray) -> np.ndarray:
    """bgr: (N,3) uint8 -> packed uint32 RGB field."""
    return (
        (bgr[:, 2].astype(np.uint32) << 16) |
        (bgr[:, 1].astype(np.uint32) << 8) |
        (bgr[:, 0].astype(np.uint32))
    )


def create_cloud_xyzrgb(header: Header, pts_xyz: np.ndarray, bgr: np.ndarray) -> PointCloud2:
    """
    pts_xyz: (N,3) float32/float64
    bgr:     (N,3) uint8
    """
    rgb = pack_rgb_u32_from_bgr(bgr)

    cloud_arr = np.zeros((pts_xyz.shape[0],), dtype=[
        ('x', np.float32),
        ('y', np.float32),
        ('z', np.float32),
        ('rgb', np.uint32),
    ])
    cloud_arr['x'] = pts_xyz[:, 0].astype(np.float32)
    cloud_arr['y'] = pts_xyz[:, 1].astype(np.float32)
    cloud_arr['z'] = pts_xyz[:, 2].astype(np.float32)
    cloud_arr['rgb'] = rgb

    fields = [
        PointField(name='x',   offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name='y',   offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name='z',   offset=8,  datatype=PointField.FLOAT32, count=1),
        PointField(name='rgb', offset=12, datatype=PointField.UINT32,  count=1),
    ]
    return point_cloud2.create_cloud(header, fields, cloud_arr)


def robust_filter_depth_and_radius(
    pts: np.ndarray,
    cols: np.ndarray,
    z_gate_m: float,
    radius_k: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Robust point filtering:
    - depth gate around median z
    - radial gate around centroid using MAD
    """
    if pts.shape[0] < 30:
        return pts, cols

    z = pts[:, 2]
    z_med = float(np.median(z))
    if z_gate_m > 0:
        keep_z = np.abs(z - z_med) <= float(z_gate_m)
        pts = pts[keep_z]
        cols = cols[keep_z]
        if pts.shape[0] < 30:
            return pts, cols

    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c[None, :], axis=1)
    d_med = float(np.median(d))
    mad = float(np.median(np.abs(d - d_med))) + 1e-9
    scale = 1.4826 * mad
    thresh = d_med + float(radius_k) * scale
    keep_r = d <= thresh
    return pts[keep_r], cols[keep_r]


def boxes_overlap(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2) -> bool:
    """Axis-aligned bbox overlap test (inclusive)."""
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


class FastSAMObjectCloudNode(Node):
    def __init__(self):
        super().__init__('fastsam_object_cloud_node')
        self.bridge = CvBridge()

        # ------------------ FastSAM params ------------------
        self.declare_parameter('weights', 'FastSAM-s')
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf', 0.6)
        self.declare_parameter('iou', 0.8)

        # basic filtering
        self.declare_parameter('min_pixels', 300)
        self.declare_parameter('min_bbox_w', 20)
        self.declare_parameter('min_bbox_h', 20)
        self.declare_parameter('morph_open', True)
        self.declare_parameter('morph_ksize', 3)

        # reject huge masks / border-touching
        self.declare_parameter('max_area_ratio', 0.30)
        self.declare_parameter('touch_border_reject', True)

        # ------------------ Selection point (gripper ref) ------------------
        # You change this freely (v=0.4 etc). It MUST NOT move the red box.
        self.declare_parameter('gripper_u_ratio', 0.90)
        self.declare_parameter('gripper_v_ratio', 0.40)

        self.declare_parameter('select_mode', 'nearest_gripper')  # 'nearest_gripper' or 'rightmost'

        # ------------------ Fixed exclusion box (independent) ------------------
        # This is the RED box location. Keep it fixed (v=0.2 etc).
        self.declare_parameter('box_u_ratio', 0.90)
        self.declare_parameter('box_v_ratio', 0.20)
        self.declare_parameter('box_size_px', 220)

        # Reject if centroid inside OR bbox overlaps the red box
        self.declare_parameter('reject_if_overlap_box', True)

        # ------------------ Stereo/Q + cloud params ------------------
        self.declare_parameter('calib_npz', '')
        self.declare_parameter('frame_id', '')      # if empty -> use left_msg.header.frame_id
        self.declare_parameter('step', 1)
        self.declare_parameter('max_z', 4.0)

        # Disparity / mask quality controls
        self.declare_parameter('min_disp', 2.0)
        self.declare_parameter('mask_erode', True)
        self.declare_parameter('mask_erode_ksize', 3)

        # Robust 3D filtering
        self.declare_parameter('z_gate_m', 0.12)
        self.declare_parameter('radius_k', 3.5)

        # publish gates
        self.declare_parameter('min_cloud_points', 100)

        # ------------------ Topics ------------------
        self.declare_parameter('image_topic', '/left/image_rect')
        self.declare_parameter('disp_topic', '/disparity/image_raw')

        self.declare_parameter('instance_topic', '/fastsam/instance_map')
        self.declare_parameter('debug_topic', '/fastsam/debug_image')
        self.declare_parameter('bbox_topic', '/fastsam/bboxes')

        self.declare_parameter('object_cloud_raw_topic', '/fastsam/object_cloud_raw')
        self.declare_parameter('object_cloud_clean_topic', '/fastsam/object_cloud_clean')

        # ------------------ ADDED: Selected binary mask topic ------------------
        self.declare_parameter('mask_topic', '/fastsam/selected_mask')

        # perf
        self.declare_parameter('infer_every_n', 1)

        # ------------------ Read params ------------------
        weights = self.get_parameter('weights').value
        self.device = self.get_parameter('device').value
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.conf = float(self.get_parameter('conf').value)
        self.iou = float(self.get_parameter('iou').value)

        self.min_pixels = int(self.get_parameter('min_pixels').value)
        self.min_bbox_w = int(self.get_parameter('min_bbox_w').value)
        self.min_bbox_h = int(self.get_parameter('min_bbox_h').value)
        self.morph_open = bool(self.get_parameter('morph_open').value)
        self.morph_ksize = int(self.get_parameter('morph_ksize').value)

        self.max_area_ratio = float(self.get_parameter('max_area_ratio').value)
        self.touch_border_reject = bool(self.get_parameter('touch_border_reject').value)

        self.gripper_u_ratio = float(self.get_parameter('gripper_u_ratio').value)
        self.gripper_v_ratio = float(self.get_parameter('gripper_v_ratio').value)
        self.select_mode = str(self.get_parameter('select_mode').value)

        self.box_u_ratio = float(self.get_parameter('box_u_ratio').value)
        self.box_v_ratio = float(self.get_parameter('box_v_ratio').value)
        self.box_size_px = int(self.get_parameter('box_size_px').value)
        self.reject_if_overlap_box = bool(self.get_parameter('reject_if_overlap_box').value)

        calib_path = str(self.get_parameter('calib_npz').value)
        self.frame_id = str(self.get_parameter('frame_id').value)
        self.step = int(self.get_parameter('step').value)
        self.max_z = float(self.get_parameter('max_z').value)

        self.min_disp = float(self.get_parameter('min_disp').value)
        self.mask_erode = bool(self.get_parameter('mask_erode').value)
        self.mask_erode_ksize = int(self.get_parameter('mask_erode_ksize').value)

        self.z_gate_m = float(self.get_parameter('z_gate_m').value)
        self.radius_k = float(self.get_parameter('radius_k').value)

        self.min_cloud_points = int(self.get_parameter('min_cloud_points').value)

        self.image_topic = str(self.get_parameter('image_topic').value)
        self.disp_topic = str(self.get_parameter('disp_topic').value)

        self.instance_topic = str(self.get_parameter('instance_topic').value)
        self.debug_topic = str(self.get_parameter('debug_topic').value)
        self.bbox_topic = str(self.get_parameter('bbox_topic').value)
        self.object_cloud_raw_topic = str(self.get_parameter('object_cloud_raw_topic').value)
        self.object_cloud_clean_topic = str(self.get_parameter('object_cloud_clean_topic').value)

        # ------------------ ADDED: read mask topic ------------------
        self.mask_topic = str(self.get_parameter('mask_topic').value)

        self.infer_every_n = max(1, int(self.get_parameter('infer_every_n').value))
        self._frame_counter = 0

        # ------------------ Load Q ------------------
        if not calib_path:
            self.get_logger().error("calib_npz parameter is empty. Provide stereo_calibration.npz path.")
            raise RuntimeError("Missing calib_npz")

        calib_path = os.path.expanduser(calib_path)
        if not os.path.exists(calib_path):
            self.get_logger().error(f"Calibration file not found: {calib_path}")
            raise RuntimeError("Invalid calib_npz path")

        cal = np.load(calib_path)
        if "Q" not in cal.files:
            self.get_logger().error("Key 'Q' not found in npz.")
            raise RuntimeError("npz missing Q")

        self.Q = cal["Q"].astype(np.float64)

        # ------------------ Model ------------------
        self.get_logger().info(f"Loading FastSAM weights: {weights}")
        self.model = FastSAM(weights)

        # ------------------ Publishers ------------------
        self.pub_instance = self.create_publisher(Image, self.instance_topic, 10)
        self.pub_debug = self.create_publisher(Image, self.debug_topic, 10)
        self.pub_bbox = self.create_publisher(Detection2DArray, self.bbox_topic, 10)
        #self.pub_obj_cloud_raw = self.create_publisher(PointCloud2, self.object_cloud_raw_topic, 10)
        self.pub_obj_cloud_clean = self.create_publisher(PointCloud2, self.object_cloud_clean_topic, 10)

        # ------------------ ADDED: publish selected mask ------------------
        self.pub_mask = self.create_publisher(Image, self.mask_topic, 10)

        # ------------------ Subscribers ------------------
        self.sub_left = Subscriber(self, Image, self.image_topic)
        self.sub_disp = Subscriber(self, Image, self.disp_topic)

        self.sync = ApproximateTimeSynchronizer([self.sub_left, self.sub_disp], queue_size=20, slop=0.06)
        self.sync.registerCallback(self.cb)

        self._last_inst = None
        self._last_dbg = None
        self._last_det_arr = None

        self.get_logger().info(
            f"Started.\n"
            f"Gripper point ratios: (u={self.gripper_u_ratio}, v={self.gripper_v_ratio})\n"
            f"Fixed box ratios:     (u={self.box_u_ratio}, v={self.box_v_ratio}), box_size_px={self.box_size_px}\n"
            f"reject_if_overlap_box={self.reject_if_overlap_box}, select_mode={self.select_mode}"
        )

    def _compute_fixed_box(self, W: int, H: int) -> tuple[int, int, int, int]:
        """Fixed red box centered at (box_u_ratio, box_v_ratio)."""
        cx = int(np.clip(self.box_u_ratio, 0.0, 1.0) * W)
        cy = int(np.clip(self.box_v_ratio, 0.0, 1.0) * H)
        box = int(max(10, self.box_size_px))
        half = box // 2

        x1 = int(np.clip(cx - half, 0, W - 1))
        y1 = int(np.clip(cy - half, 0, H - 1))
        x2 = int(np.clip(cx + half, 0, W - 1))
        y2 = int(np.clip(cy + half, 0, H - 1))

        if x2 <= x1:
            x2 = min(W - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(H - 1, y1 + 1)

        return x1, y1, x2, y2

    def run_fastsam_and_select(self, bgr: np.ndarray, header) -> tuple[np.ndarray, np.ndarray, Detection2DArray]:
        H, W = bgr.shape[:2]
        img_area = float(H * W)

        # independent gripper point (selection reference)
        gu = int(np.clip(self.gripper_u_ratio, 0.0, 1.0) * W)
        gv = int(np.clip(self.gripper_v_ratio, 0.0, 1.0) * H)

        # independent fixed red box
        bx1, by1, bx2, by2 = self._compute_fixed_box(W, H)

        # FastSAM inference on FULL image
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = self.model(rgb, device=self.device, imgsz=self.imgsz, conf=self.conf, iou=self.iou,verbose=False)
        
        inst = np.zeros((H, W), dtype=np.int32)
        dbg = bgr.copy()

        # draw gripper point (pink)
        cv2.circle(dbg, (gu, gv), 6, (255, 0, 255), -1)
        cv2.putText(dbg, "gripper_ref", (gu + 8, gv - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

        # draw fixed red box ONLY
        cv2.rectangle(dbg, (bx1, by1), (bx2, by2), (0, 0, 255), 3)
        cv2.putText(dbg, "GRIPPER_ZONE", (bx1, max(0, by1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)

        det_arr = Detection2DArray()
        det_arr.header = header
        candidates = []

        if results and results[0].masks is not None:
            masks = results[0].masks.data.detach().cpu().numpy()  # (N, hm, wm)

            for m in masks:
                m = (m > 0.5).astype(np.uint8)
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

                if self.morph_open:
                    k = max(1, int(self.morph_ksize))
                    if k % 2 == 0:
                        k += 1
                    kernel = np.ones((k, k), np.uint8)
                    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)

                m_bool = m.astype(bool)
                pix = int(m_bool.sum())
                if pix < self.min_pixels:
                    continue

                area_ratio = float(pix) / img_area
                if area_ratio > self.max_area_ratio:
                    continue

                if self.touch_border_reject:
                    if m_bool[0, :].any() or m_bool[-1, :].any() or m_bool[:, 0].any() or m_bool[:, -1].any():
                        continue

                ys, xs = np.where(m_bool)
                if ys.size == 0:
                    continue

                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())

                bw = (x2 - x1)
                bh = (y2 - y1)
                if bw < self.min_bbox_w or bh < self.min_bbox_h:
                    continue

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                centroid_inside = (bx1 <= cx <= bx2) and (by1 <= cy <= by2)
                overlap = boxes_overlap(x1, y1, x2, y2, bx1, by1, bx2, by2)

                if self.reject_if_overlap_box:
                    if centroid_inside or overlap:
                        continue
                else:
                    if centroid_inside:
                        continue

                d = dist_point_to_bbox(gu, gv, x1, y1, x2, y2)
                candidates.append((d, x2, m_bool, x1, y1, x2, y2))

        chosen = None
        if candidates:
            if self.select_mode == 'rightmost':
                chosen = max(candidates, key=lambda t: t[1])
            else:
                chosen = min(candidates, key=lambda t: t[0])

        if chosen is not None:
            d_best, x2_best, m_best, x1, y1, x2, y2 = chosen
            obj_id = 1
            inst[m_best] = obj_id

            cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(dbg, f"id:{obj_id} d={d_best:.1f}",
                        (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

            det = Detection2D()
            det.header = header
            bbox = BoundingBox2D()
            bbox.center.position.x = float((x1 + x2) / 2.0)
            bbox.center.position.y = float((y1 + y2) / 2.0)
            bbox.size_x = float(x2 - x1)
            bbox.size_y = float(y2 - y1)
            det.bbox = bbox

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(obj_id)
            hyp.hypothesis.score = 1.0
            det.results.append(hyp)
            det_arr.detections.append(det)

        return inst, dbg, det_arr

    def publish_object_clouds(self, left_bgr: np.ndarray, disp: np.ndarray, inst: np.ndarray, left_header):
        obj_mask = (inst == 1)

        if self.mask_erode:
            k = max(1, int(self.mask_erode_ksize))
            if k % 2 == 0:
                k += 1
            kernel = np.ones((k, k), np.uint8)
            obj_mask_u8 = (obj_mask.astype(np.uint8) * 255)
            obj_mask_u8 = cv2.erode(obj_mask_u8, kernel, iterations=1)
            obj_mask = obj_mask_u8 > 0

        valid_disp = np.isfinite(disp) & (disp > float(self.min_disp))
        mask = valid_disp & obj_mask
        if not mask.any():
            return

        s = max(1, int(self.step))
        disp_s = disp[::s, ::s]
        left_s = left_bgr[::s, ::s, :]
        mask_s = mask[::s, ::s]
        if not mask_s.any():
            return

        points_3d = cv2.reprojectImageTo3D(disp_s, self.Q)
        pts = points_3d[mask_s]
        col = left_s[mask_s]
        if pts.shape[0] == 0:
            return

        z = pts[:, 2]
        good = np.isfinite(z) & (z > 0.0) & (z < float(self.max_z))
        pts = pts[good]
        col = col[good]
        if pts.shape[0] == 0:
            return

        header = Header()
        header.stamp = left_header.stamp
        header.frame_id = self.frame_id if self.frame_id else left_header.frame_id

        #if pts.shape[0] >= self.min_cloud_points:
            #raw_msg = create_cloud_xyzrgb(header, pts, col)
            #self.pub_obj_cloud_raw.publish(raw_msg)

        pts_c, col_c = robust_filter_depth_and_radius(
            pts=pts, cols=col, z_gate_m=float(self.z_gate_m), radius_k=float(self.radius_k)
        )
        self.get_logger().info(f"point_cloud_clean points: {pts_c.shape[0]}")

        if pts_c.shape[0] < self.min_cloud_points:
            return

        clean_msg = create_cloud_xyzrgb(header, pts_c, col_c)
        self.pub_obj_cloud_clean.publish(clean_msg)

    def cb(self, left_msg: Image, disp_msg: Image):
        left_bgr = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='bgr8')
        disp = self.bridge.imgmsg_to_cv2(disp_msg, desired_encoding='passthrough').astype(np.float32)

        self._frame_counter += 1
        do_infer = (self._frame_counter % self.infer_every_n == 0)

        if do_infer or self._last_inst is None:
            inst, dbg, det_arr = self.run_fastsam_and_select(left_bgr, left_msg.header)
            self._last_inst = inst
            self._last_dbg = dbg
            self._last_det_arr = det_arr
        else:
            inst = self._last_inst
            dbg = self._last_dbg
            det_arr = self._last_det_arr
            det_arr.header = left_msg.header

        inst_msg = self.bridge.cv2_to_imgmsg(inst.astype(np.int32), encoding='32SC1')
        inst_msg.header = left_msg.header
        self.pub_instance.publish(inst_msg)

        # ------------------ ADDED: publish selected binary mask (mono8) ------------------
        mask_u8 = ((inst == 1).astype(np.uint8) * 255)
        mask_msg = self.bridge.cv2_to_imgmsg(mask_u8, encoding='mono8')
        mask_msg.header = left_msg.header
        self.pub_mask.publish(mask_msg)

        dbg_msg = self.bridge.cv2_to_imgmsg(dbg, encoding='bgr8')
        dbg_msg.header = left_msg.header
        self.pub_debug.publish(dbg_msg)

        self.pub_bbox.publish(det_arr)
        self.publish_object_clouds(left_bgr, disp, inst, left_msg.header)


def main():
    rclpy.init()
    node = FastSAMObjectCloudNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()