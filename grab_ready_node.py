#!/usr/bin/env python3
"""
Grab-Ready Detector (NO FastSAM, NO Depth) — Reference Difference + Voting
+ Uses LAST /shape_label

REQUIRED BEHAVIOR (as you asked):
✅ Detect ONLY when:
   1) /gripper/ideal_state == True   (your "Idle")
   2) /ack_expired == False

✅ If /ack_expired becomes True:
   - stop detecting immediately
   - publish /grab_ready False
   - reset voting

✅ /ui/update_ref True:
   - recapture references immediately (NO warmup check)
   - print when recapture starts + when finished
"""

import os
import time
from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from cv_bridge import CvBridge


class GrabReadyDiffNode(Node):
    def __init__(self):
        super().__init__("grab_ready_diff_node")
        self.bridge = CvBridge()

        # warmup timer reference (startup only)
        self.start_time = time.monotonic()

        # -------------------- Topics --------------------
        self.declare_parameter("image_topic", "/left/image_rect")
        self.declare_parameter("ideal_state_topic", "/gripper/ideal_state")
        self.declare_parameter("update_ref_topic", "ui/update_ref")
        self.declare_parameter("ack_expired_topic", "/ack_expired")  # NEW

        # shape label topic
        self.declare_parameter("shape_label_topic", "/shape_label")
        self.declare_parameter("log_shape_every_n", 10)

        # -------------------- ROI --------------------
        self.declare_parameter("box_u_ratio", 0.90)
        self.declare_parameter("box_v_ratio", 0.20)
        self.declare_parameter("box_size_px", 220)

        # Optional palm ignore rectangle INSIDE ROI (set w/h=0 to disable)
        self.declare_parameter("ignore_x", 0)
        self.declare_parameter("ignore_y", 0)
        self.declare_parameter("ignore_w", 0)
        self.declare_parameter("ignore_h", 0)

        # -------------------- References (LIVE ONLY) --------------------
        self.declare_parameter("capture_ref_count", 5)
        self.declare_parameter("save_live_refs_dir", "")
        self.declare_parameter("startup_warmup_s", 10.0)

        # -------------------- Preprocess --------------------
        self.declare_parameter("use_clahe", True)
        self.declare_parameter("blur_ksize", 5)

        # Canny for edges
        self.declare_parameter("canny_t1", 50)
        self.declare_parameter("canny_t2", 150)

        # Intensity diff threshold (per-pixel)
        self.declare_parameter("diff_thresh_int", 25)

        # -------------------- Decision thresholds (PERCENT) --------------------
        self.declare_parameter("Tint_pct", 3.0)
        self.declare_parameter("Tedge_pct", 1.0)

        self.declare_parameter("Amin_default_pct", 1.5)
        self.declare_parameter("Amin_slender_cylinder_pct", 0.8)
        self.declare_parameter("Amin_cylinder_pct", 1.2)
        self.declare_parameter("Amin_cuboid_pct", 1.6)
        self.declare_parameter("Amin_sphere_pct", 1.5)
        self.declare_parameter("Amin_planar_pct", 1.3)

        # Voting / stability
        self.declare_parameter("vote_window", 5)
        self.declare_parameter("vote_on_needed", 3)
        self.declare_parameter("off_needed", 5)
        self.declare_parameter("min_interval_ms", 0)

        # Debug
        self.declare_parameter("publish_debug_mask", False)
        self.declare_parameter("debug_mask_topic", "/grab_ready/diff_mask")

        # -------------------- State --------------------
        self.ideal_state: bool = False
        self.ack_expired: bool = True  # default safe: expired until proven fresh
        self._last_ack_expired: Optional[bool] = None

        # capture control
        self.request_capture: bool = True   # startup capture
        self.force_capture: bool = False    # bypass warmup when True
        self.capturing: bool = False
        self.capture_target: int = 0
        self.capture_done: int = 0

        self.live_refs: List[np.ndarray] = []
        self.refs: List[np.ndarray] = []

        self.valid_mask: Optional[np.ndarray] = None
        self.valid_count: int = 0

        self.vote_window = int(self.get_parameter("vote_window").value)
        self.vote_on_needed = int(self.get_parameter("vote_on_needed").value)
        self.off_needed = int(self.get_parameter("off_needed").value)
        self.votes = deque(maxlen=self.vote_window)
        self.off_streak = 0
        self.grab_ready = False

        self.last_process_t = 0.0

        # last object type
        self.last_shape: Optional[str] = None
        self._shape_rx_count = 0

        # -------------------- Pub/Sub --------------------
        img_topic = str(self.get_parameter("image_topic").value)
        ideal_topic = str(self.get_parameter("ideal_state_topic").value)
        upd_topic = str(self.get_parameter("update_ref_topic").value)
        ack_exp_topic = str(self.get_parameter("ack_expired_topic").value)
        shape_topic = str(self.get_parameter("shape_label_topic").value)

        self.create_subscription(Image, img_topic, self.on_image, 10)
        self.create_subscription(Bool, ideal_topic, self.on_ideal, 10)
        self.create_subscription(Bool, upd_topic, self.on_update_ref, 10)
        self.create_subscription(Bool, ack_exp_topic, self.on_ack_expired, 10)  # NEW
        self.create_subscription(String, shape_topic, self.on_shape_label, 10)

        self.pub_ready = self.create_publisher(Bool, "/grab_ready", 10)

        self.pub_debug_mask = None
        if bool(self.get_parameter("publish_debug_mask").value):
            self.pub_debug_mask = self.create_publisher(
                Image, str(self.get_parameter("debug_mask_topic").value), 1
            )

        self.get_logger().info(
            "GrabReadyDiffNode started.\n"
            f"  image_topic: {img_topic}\n"
            f"  shape_label_topic: {shape_topic}\n"
            f"  ideal_state_topic: {ideal_topic}\n"
            f"  update_ref_topic: {upd_topic}\n"
            f"  ack_expired_topic: {ack_exp_topic}\n"
            f"  startup_warmup_s: {float(self.get_parameter('startup_warmup_s').value)}\n"
            f"  capture_ref_count: {int(self.get_parameter('capture_ref_count').value)}\n"
            f"  NOTE: Detects ONLY when ideal_state=True AND ack_expired=False."
        )

    # -------------------- Callbacks --------------------
    def on_ideal(self, msg: Bool):
        self.ideal_state = bool(msg.data)

    def on_ack_expired(self, msg: Bool):
        self.ack_expired = bool(msg.data)
        if self._last_ack_expired is None or self._last_ack_expired != self.ack_expired:
            self.get_logger().info(f"[GRAB] /ack_expired -> {self.ack_expired}")
            self._last_ack_expired = self.ack_expired

        if self.ack_expired:
            # stop immediately
            self._reset_voting(False)
            self.publish_ready(False)

    def on_update_ref(self, msg: Bool):
        if msg.data:
            self.get_logger().info("[GRAB] /ui/update_ref=True -> IMMEDIATE recapture requested (no warmup).")
            self.force_capture = True
            self.request_capture = True

    def on_shape_label(self, msg: String):
        s = (msg.data or "").strip().lower()
        if not s:
            return

        if s == "thin":
            s = "slender_cylinder"
        elif s == "flat":
            s = "planar"

        self.last_shape = s

        self._shape_rx_count += 1
        n = int(self.get_parameter("log_shape_every_n").value)
        if n <= 1 or (self._shape_rx_count % n) == 0:
            self.get_logger().info(f"[GRAB] RX /shape_label: {self.last_shape}")

    def on_image(self, msg: Image):
        # Throttle if needed
        min_ms = int(self.get_parameter("min_interval_ms").value)
        now = time.time()
        if min_ms > 0 and (now - self.last_process_t) * 1000.0 < min_ms:
            return
        self.last_process_t = now

        try:
            frame_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge error: {e}")
            return

        H, W = frame_bgr.shape[:2]

        # Reference capture (startup warmup applies ONLY for startup, not forced update_ref)
        if self.request_capture:
            warmup_s = float(self.get_parameter("startup_warmup_s").value)

            if not self.force_capture:
                if time.monotonic() - self.start_time < warmup_s:
                    return

            forced = self.force_capture
            self.force_capture = False

            if forced:
                self.get_logger().info("[GRAB] Starting IMMEDIATE recapture now (forced by /ui/update_ref).")
            else:
                self.get_logger().info("[GRAB] Starting STARTUP capture now (warmup satisfied).")

            self._start_capture(frame_bgr, W, H)
            self.request_capture = False
            self.publish_ready(False)
            return

        # capture mode
        if self.capturing:
            self._try_capture_one(frame_bgr, W, H)
            self.publish_ready(False)
            return

        # REQUIRED GATE: stop detecting if ack expired
        if self.ack_expired:
            self._reset_voting(False)
            self.publish_ready(False)
            return

        # REQUIRED GATE: detect only when "Idle" (ideal_state) is True
        if not self.ideal_state:
            self._reset_voting(False)
            self.publish_ready(False)
            return

        if len(self.refs) == 0:
            self.publish_ready(False)
            return

        cur = self._extract_preprocess_roi(frame_bgr, W, H)
        if cur is None or self.valid_count <= 0:
            self.publish_ready(False)
            return

        best = None
        for ref in self.refs:
            tint_pct, diff_mask = self._intensity_change_score_pct(cur, ref)
            tedge_pct = self._edge_change_score_pct(cur, ref)
            amin_pct = self._largest_blob_area_pct(diff_mask)

            if best is None or tint_pct < best["tint_pct"]:
                best = {
                    "tint_pct": tint_pct,
                    "tedge_pct": tedge_pct,
                    "amin_pct": amin_pct,
                    "diff_mask": diff_mask,
                }

        Tint_pct = float(self.get_parameter("Tint_pct").value)
        Tedge_pct = float(self.get_parameter("Tedge_pct").value)
        Amin_pct = self._amin_for_shape_pct(self.last_shape)

        hit = ((best["tint_pct"] > Tint_pct) or (best["tedge_pct"] > Tedge_pct)) and (best["amin_pct"] >= Amin_pct)

        # voting
        self.votes.append(1 if hit else 0)
        if hit:
            self.off_streak = 0
        else:
            self.off_streak += 1

        if sum(self.votes) >= self.vote_on_needed:
            self.grab_ready = True
        if self.off_streak >= self.off_needed:
            self.grab_ready = False

        self.publish_ready(self.grab_ready)

        if self.pub_debug_mask is not None:
            dbg = (best["diff_mask"] * 255).astype(np.uint8)
            dbg_msg = self.bridge.cv2_to_imgmsg(dbg, encoding="mono8")
            dbg_msg.header = msg.header
            self.pub_debug_mask.publish(dbg_msg)

        self.get_logger().info(
            f"[GRAB] ideal={int(self.ideal_state)} ack_expired={int(self.ack_expired)} "
            f"shape={self.last_shape} Amin_pct={Amin_pct:.2f}% | "
            f"tint={best['tint_pct']:.2f}% tedge={best['tedge_pct']:.2f}% blob={best['amin_pct']:.2f}% | "
            f"hit={int(hit)} ready={int(self.grab_ready)}"
        )

    # -------------------- per-shape Amin (PERCENT) --------------------
    def _amin_for_shape_pct(self, shape: Optional[str]) -> float:
        if not shape:
            return float(self.get_parameter("Amin_default_pct").value)

        s = shape.strip().lower()

        if s == "slender_cylinder":
            return float(self.get_parameter("Amin_slender_cylinder_pct").value)
        if s == "cylinder":
            return float(self.get_parameter("Amin_cylinder_pct").value)
        if s == "cuboid":
            return float(self.get_parameter("Amin_cuboid_pct").value)
        if s == "sphere":
            return float(self.get_parameter("Amin_sphere_pct").value)
        if s == "planar":
            return float(self.get_parameter("Amin_planar_pct").value)

        return float(self.get_parameter("Amin_default_pct").value)

    # -------------------- ROI helpers --------------------
    def _compute_fixed_box(self, W: int, H: int) -> Tuple[int, int, int, int]:
        u = float(self.get_parameter("box_u_ratio").value)
        v = float(self.get_parameter("box_v_ratio").value)
        box = int(self.get_parameter("box_size_px").value)
        box = max(10, box)
        half = box // 2

        cx = int(np.clip(u, 0.0, 1.0) * W)
        cy = int(np.clip(v, 0.0, 1.0) * H)

        x1 = int(np.clip(cx - half, 0, W - 1))
        y1 = int(np.clip(cy - half, 0, H - 1))
        x2 = int(np.clip(cx + half, 0, W - 1))
        y2 = int(np.clip(cy + half, 0, H - 1))

        if x2 <= x1:
            x2 = min(W - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(H - 1, y1 + 1)

        return x1, y1, x2, y2

    def _build_valid_mask(self, roi_w: int, roi_h: int) -> np.ndarray:
        mask = np.ones((roi_h, roi_w), dtype=bool)

        ix = int(self.get_parameter("ignore_x").value)
        iy = int(self.get_parameter("ignore_y").value)
        iw = int(self.get_parameter("ignore_w").value)
        ih = int(self.get_parameter("ignore_h").value)

        if iw > 0 and ih > 0:
            x1 = max(0, ix)
            y1 = max(0, iy)
            x2 = min(roi_w, ix + iw)
            y2 = min(roi_h, iy + ih)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = False
        return mask

    # -------------------- Preprocess / scoring (PERCENT) --------------------
    def _extract_preprocess_roi(self, frame_bgr: np.ndarray, W: int, H: int) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = self._compute_fixed_box(W, H)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        if bool(self.get_parameter("use_clahe").value):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

        k = int(self.get_parameter("blur_ksize").value)
        if k >= 3 and (k % 2 == 1):
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        if (self.valid_mask is None) or (self.valid_mask.shape != gray.shape):
            self.valid_mask = self._build_valid_mask(gray.shape[1], gray.shape[0])
            self.valid_count = int(np.count_nonzero(self.valid_mask))
        else:
            self.valid_count = int(np.count_nonzero(self.valid_mask)) if self.valid_mask is not None else 0

        return gray

    def _to_pct(self, count: int) -> float:
        if self.valid_count <= 0:
            return 0.0
        return (float(count) / float(self.valid_count)) * 100.0

    def _intensity_change_score_pct(self, cur: np.ndarray, ref: np.ndarray) -> Tuple[float, np.ndarray]:
        if cur.shape != ref.shape:
            ref = cv2.resize(ref, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_AREA)

        diff = cv2.absdiff(cur, ref)
        thr = int(self.get_parameter("diff_thresh_int").value)
        _, binm = cv2.threshold(diff, thr, 1, cv2.THRESH_BINARY)

        if self.valid_mask is not None:
            binm = (binm.astype(bool) & self.valid_mask).astype(np.uint8)

        changed = int(np.count_nonzero(binm))
        return self._to_pct(changed), binm

    def _edge_change_score_pct(self, cur: np.ndarray, ref: np.ndarray) -> float:
        if cur.shape != ref.shape:
            ref = cv2.resize(ref, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_AREA)

        t1 = int(self.get_parameter("canny_t1").value)
        t2 = int(self.get_parameter("canny_t2").value)

        e1 = cv2.Canny(cur, t1, t2)
        e2 = cv2.Canny(ref, t1, t2)
        ex = (cv2.bitwise_xor(e1, e2) > 0)

        if self.valid_mask is not None:
            ex = ex & self.valid_mask

        changed = int(np.count_nonzero(ex))
        return self._to_pct(changed)

    def _largest_blob_area_pct(self, bin_mask_01: np.ndarray) -> float:
        m = (bin_mask_01 * 255).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

        num, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num <= 1:
            return 0.0
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(areas.max()) if areas.size else 0
        return self._to_pct(largest)

    # -------------------- Reference management (LIVE ONLY) --------------------
    def _rebuild_refs(self):
        self.refs = []
        self.refs.extend(self.live_refs)

    def _start_capture(self, frame_bgr: np.ndarray, W: int, H: int):
        self.capture_target = int(self.get_parameter("capture_ref_count").value)
        self.capture_done = 0
        self.live_refs = []
        self.capturing = True

        save_dir = str(self.get_parameter("save_live_refs_dir").value).strip()
        self._save_live_dir = os.path.expanduser(save_dir) if save_dir else ""
        if self._save_live_dir:
            os.makedirs(self._save_live_dir, exist_ok=True)

        self.get_logger().info(f"[GRAB] Capturing {self.capture_target} live refs now (no ideal_state gate).")
        self._try_capture_one(frame_bgr, W, H)

    def _try_capture_one(self, frame_bgr: np.ndarray, W: int, H: int):
        if not self.capturing:
            return

        if self.capture_done >= self.capture_target:
            self.capturing = False
            self._rebuild_refs()
            self._reset_voting(False)
            self.get_logger().info(f"[GRAB] Recapture DONE. Live refs={len(self.live_refs)} total refs={len(self.refs)}")
            return

        roi_gray = self._extract_preprocess_roi(frame_bgr, W, H)
        if roi_gray is None:
            return

        # reject captures that are too different from the first live ref
        if len(self.live_refs) >= 1:
            tint_pct, _ = self._intensity_change_score_pct(roi_gray, self.live_refs[0])
            if tint_pct > float(self.get_parameter("Tint_pct").value) * 0.5:
                return

        self.live_refs.append(roi_gray)

        if self._save_live_dir:
            cv2.imwrite(os.path.join(self._save_live_dir, f"live_ref_{self.capture_done:02d}.png"), roi_gray)

        self.capture_done += 1

        if self.capture_done >= self.capture_target:
            self.capturing = False
            self._rebuild_refs()
            self._reset_voting(False)
            self.get_logger().info(f"[GRAB] Recapture DONE. Live refs={len(self.live_refs)} total refs={len(self.refs)}")

    # -------------------- Output / voting --------------------
    def _reset_voting(self, ready: bool):
        self.votes.clear()
        self.off_streak = 0
        self.grab_ready = bool(ready)

    def publish_ready(self, ready: bool):
        msg = Bool()
        msg.data = bool(ready)
        self.pub_ready.publish(msg)


def main():
    rclpy.init()
    node = GrabReadyDiffNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()