#!/usr/bin/env python3
"""
ROS2 Feature Extractor + RF Inference (NO CSV, NO Interactive Marker)

Subscribes:
  /fastsam/object_cloud_clean   (sensor_msgs/PointCloud2)
  /fastsam/selected_mask        (sensor_msgs/Image, mono8)

Publishes:
  /shape_features     (std_msgs/Float32MultiArray)  -- 17 features (order below)
  /shape_label        (std_msgs/String)             -- predicted class label (RF output)
  /shape_confidence   (std_msgs/Float32)            -- prediction confidence (max prob)

Display:
  - Prints prediction + confidence to terminal (throttled).

Model files (default from package share):
  models/random_forest_model.joblib
  models/label_encoder.joblib
  models/feature_order.joblib

IMPORTANT:
  - Preprocessing + analyzers are unchanged from your code.
  - Only change vs previous joblib version: feature_order name mapping is NORMALIZED
    (case-insensitive) to avoid 'Cylinder_circularity_cv' vs 'cylinder_circularity_cv' issues.
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import os
import math
import time
from typing import Optional, Tuple, List

import numpy as np
import joblib

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2, Image
from std_msgs.msg import String, Float32, Float32MultiArray
from sensor_msgs_py import point_cloud2
from cv_bridge import CvBridge

from message_filters import Subscriber, ApproximateTimeSynchronizer

from ament_index_python.packages import get_package_share_directory


FEATURE_NAMES = [
    "linearity",
    "first_plane_inlier_ratio",
    "radial_std_norm",
    "cylinder_circularity_cv",
    "second_plane_inlier_ratio",
    "planarity",
    "angle_between_top_2_planes",
    "lambda3_norm",
    "sphere_fit_residual_norm",
    "L_over_H",
    "L_over_W",
    "W_over_H",
    "lambda1_norm",
    "lambda2_norm",
    "circularity_2d",
    "aspect_ratio_2d",
    "solidity_2d",
]


# ----------------------------
# Basic geometry helpers
# ----------------------------

def pc2_to_xyz(msg: PointCloud2) -> np.ndarray:
    """Read xyz from PointCloud2 with skip_nans=True."""
    pts = []
    for p in point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
        pts.append([p[0], p[1], p[2]])
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    xyz = np.asarray(pts, dtype=np.float32)

    # extra guard: remove inf
    m = np.isfinite(xyz).all(axis=1)
    return xyz[m]


def voxel_downsample(xyz: np.ndarray, voxel: float) -> np.ndarray:
    """Simple voxel grid subsample: keep one point per occupied voxel."""
    if xyz.shape[0] == 0:
        return xyz
    v = float(max(1e-9, voxel))
    q = np.floor(xyz / v).astype(np.int32)
    _, idx = np.unique(q, axis=0, return_index=True)
    return xyz[idx]


def pca_eigs(xyz_centered: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return eigenvalues (desc) and eigenvectors (columns, desc).
    xyz_centered: Nx3 already centered.
    """
    if xyz_centered.shape[0] < 3:
        w = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        V = np.eye(3, dtype=np.float64)
        return w, V
    C = (xyz_centered.T @ xyz_centered) / max(1, xyz_centered.shape[0] - 1)
    w, V = np.linalg.eigh(C)  # asc
    idx = np.argsort(w)[::-1]
    w = w[idx]
    V = V[:, idx]
    return w.astype(np.float64), V.astype(np.float64)


def sphere_fit_lstsq(xyz: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Least squares sphere fit. Returns (center, radius) or (None, None)."""
    if xyz.shape[0] < 20:
        return None, None
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    A = np.column_stack((2 * x, 2 * y, 2 * z, np.ones_like(x)))
    b = x * x + y * y + z * z
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, cz, d = sol
    r2 = cx * cx + cy * cy + cz * cz + d
    if not np.isfinite(r2) or r2 <= 1e-12:
        return None, None
    return np.array([cx, cy, cz], dtype=np.float64), float(math.sqrt(r2))


def make_uv_from_axis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Given axis (3,), create two orthonormal vectors u,v perpendicular to axis."""
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    a = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(axis, a)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(axis, u)
    v = v / (np.linalg.norm(v) + 1e-12)
    return u, v


def cylinder_circularity_cv(xyz: np.ndarray, axis: np.ndarray, center: np.ndarray, nbins: int = 24) -> float:
    """
    Circularity consistency around axis:
      - project points to plane normal to axis
      - compute per-angle-bin median radius
      - return CV = std(medians)/mean(medians)
    """
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    u, v = make_uv_from_axis(axis)

    vec = xyz - center[None, :]
    x2 = vec @ u
    y2 = vec @ v
    r = np.sqrt(x2 * x2 + y2 * y2)
    ang = np.arctan2(y2, x2)

    bins = np.linspace(-math.pi, math.pi, nbins + 1)
    meds = []
    for i in range(nbins):
        m = (ang >= bins[i]) & (ang < bins[i + 1])
        if int(m.sum()) > 10:
            meds.append(np.median(r[m]))
    if len(meds) < 8:
        return 1.0
    meds = np.asarray(meds, dtype=np.float64)
    return float(np.std(meds) / (np.mean(meds) + 1e-12))


def radial_std_norm_to_axis(xyz: np.ndarray, axis: np.ndarray, center: np.ndarray) -> float:
    """
    Radial std normalized to mean radius, using distance to the main axis.
    """
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    vec = xyz - center[None, :]
    proj = (vec @ axis)[:, None] * axis[None, :]
    perp = vec - proj
    r = np.linalg.norm(perp, axis=1)
    mu = float(np.mean(r)) + 1e-12
    return float(np.std(r) / mu)


def ransac_plane(
    xyz: np.ndarray,
    dist_thresh: float,
    iters: int,
    min_inliers: int
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    Simple RANSAC plane: ax+by+cz+d=0 with unit normal.
    Returns (plane [a,b,c,d] or None, inlier_mask).
    """
    n = xyz.shape[0]
    if n < 3:
        return None, np.zeros((n,), dtype=bool)

    best_inliers = np.zeros((n,), dtype=bool)
    best_count = 0
    best_plane = None

    rng = np.random.default_rng()

    for _ in range(int(iters)):
        idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = xyz[idx[0]], xyz[idx[1]], xyz[idx[2]]

        v1 = p2 - p1
        v2 = p3 - p1
        nrm = np.cross(v1, v2)
        nn = np.linalg.norm(nrm)
        if nn < 1e-12:
            continue
        nrm = nrm / nn
        d = -float(np.dot(nrm, p1))

        dist = np.abs(xyz @ nrm + d)
        inliers = dist <= float(dist_thresh)
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
            best_plane = np.array([nrm[0], nrm[1], nrm[2], d], dtype=np.float64)

    if best_plane is None or best_count < int(min_inliers):
        return None, np.zeros((n,), dtype=bool)

    pts = xyz[best_inliers]
    c = pts.mean(axis=0)
    X = pts - c
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    nrm = vh[-1, :]
    nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
    d = -float(np.dot(nrm, c))
    plane = np.array([nrm[0], nrm[1], nrm[2], d], dtype=np.float64)

    dist = np.abs(xyz @ nrm + d)
    inliers = dist <= float(dist_thresh)
    return plane, inliers


def angle_between_normals_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    n1 = n1 / (np.linalg.norm(n1) + 1e-12)
    n2 = n2 / (np.linalg.norm(n2) + 1e-12)
    c = float(abs(np.dot(n1, n2)))
    c = max(-1.0, min(1.0, c))
    return float(math.degrees(math.acos(c)))


# ----------------------------
# 2D mask features
# ----------------------------

def mask_2d_features(mask_u8: np.ndarray) -> Tuple[float, float, float]:
    """
    Returns: (circularity, aspect_ratio, solidity)
    If mask is empty: returns (0, 0, 0)
    """
    import cv2

    if mask_u8 is None or mask_u8.size == 0:
        return 0.0, 0.0, 0.0

    m = (mask_u8 > 0).astype(np.uint8)
    if int(m.sum()) < 10:
        return 0.0, 0.0, 0.0

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0, 0.0
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area <= 1e-9:
        return 0.0, 0.0, 0.0

    peri = float(cv2.arcLength(cnt, True)) + 1e-12
    circularity = float(4.0 * math.pi * area / (peri * peri))

    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w / (h + 1e-12))

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull)) + 1e-12
    solidity = float(area / hull_area)

    return circularity, aspect_ratio, solidity


# ----------------------------
# Main Node
# ----------------------------

class GestureFeatureExtractor(Node):
    def __init__(self):
        super().__init__("feature_extractor_node")

        self.bridge = CvBridge()

        # Topics
        self.declare_parameter("cloud_topic", "/fastsam/object_cloud_clean")
        self.declare_parameter("mask_topic", "/fastsam/selected_mask")

        # Publishing
        self.declare_parameter("features_topic", "/shape_features")
        self.declare_parameter("label_topic", "/shape_label")
        self.declare_parameter("confidence_topic", "/shape_confidence")

        # Preprocess params
        self.declare_parameter("min_points", 80)
        self.declare_parameter("voxel_size", 0.001)  # meters

        # -------- ADDED (kept exactly as your code): adaptive voxel threshold --------
        self.declare_parameter("adaptive_voxel_threshold", 999999)
        # ---------------------------------------------------------------------------

        # Plane RANSAC params
        self.declare_parameter("plane_dist_thresh", 0.008)  # meters
        self.declare_parameter("plane_iters", 250)
        self.declare_parameter("plane_min_inliers", 60)

        # Model paths (default: from package share/models)
        pkg_share = get_package_share_directory("stereo_vision")
        default_models_dir = os.path.join(pkg_share, "models")
        self.declare_parameter("model_path", os.path.join(default_models_dir, "random_forest_model.joblib"))
        self.declare_parameter("label_encoder_path", os.path.join(default_models_dir, "label_encoder.joblib"))
        self.declare_parameter("feature_order_path", os.path.join(default_models_dir, "feature_order.joblib"))

        self.cloud_topic = str(self.get_parameter("cloud_topic").value)
        self.mask_topic = str(self.get_parameter("mask_topic").value)

        self.features_topic = str(self.get_parameter("features_topic").value)
        self.label_topic = str(self.get_parameter("label_topic").value)
        self.conf_topic = str(self.get_parameter("confidence_topic").value)

        self.min_points = int(self.get_parameter("min_points").value)
        self.voxel_size = float(self.get_parameter("voxel_size").value)

        # -------- kept exactly --------
        self.adaptive_voxel_threshold = int(self.get_parameter("adaptive_voxel_threshold").value)
        # -----------------------------

        self.plane_dist_thresh = float(self.get_parameter("plane_dist_thresh").value)
        self.plane_iters = int(self.get_parameter("plane_iters").value)
        self.plane_min_inliers = int(self.get_parameter("plane_min_inliers").value)

        self.model_path = str(self.get_parameter("model_path").value)
        self.label_encoder_path = str(self.get_parameter("label_encoder_path").value)
        self.feature_order_path = str(self.get_parameter("feature_order_path").value)

        # Publishers
        self.pub_features = self.create_publisher(Float32MultiArray, self.features_topic, 10)
        self.pub_label = self.create_publisher(String, self.label_topic, 10)
        self.pub_conf = self.create_publisher(Float32, self.conf_topic, 10)

        # Sync subscriptions
        self.sub_cloud = Subscriber(self, PointCloud2, self.cloud_topic)
        self.sub_mask = Subscriber(self, Image, self.mask_topic)
        self.sync = ApproximateTimeSynchronizer([self.sub_cloud, self.sub_mask], queue_size=20, slop=0.08)
        self.sync.registerCallback(self.cb_sync)

        # Load model artifacts (joblib)
        self.model = self._load_joblib(self.model_path, "random_forest_model")
        self.label_encoder = self._load_joblib(self.label_encoder_path, "label_encoder")
        self.feature_order = self._load_joblib(self.feature_order_path, "feature_order")

        # ---------------- CHANGED: normalized feature name mapping (case-insensitive) ----------------
        def _norm_feat_name(s: str) -> str:
            return str(s).strip().lower()

        self._feat_name_to_idx = {_norm_feat_name(n): i for i, n in enumerate(FEATURE_NAMES)}
        self._model_feat_indices = []
        for n in self.feature_order:
            k = _norm_feat_name(n)
            if k not in self._feat_name_to_idx:
                raise RuntimeError(
                    f"feature_order contains '{n}' which is not in FEATURE_NAMES (after normalization)."
                )
            self._model_feat_indices.append(self._feat_name_to_idx[k])
        # -------------------------------------------------------------------------------------------

        # For terminal display throttle
        self._last_print_t = 0.0
        self.declare_parameter("print_period_s", 0.25)
        self.print_period_s = float(self.get_parameter("print_period_s").value)

        self.get_logger().info(
            "Started RF inference (NO interactive marker, NO CSV).\n"
            f"Sub: {self.cloud_topic}, {self.mask_topic}\n"
            f"Pub: {self.features_topic}, {self.label_topic}, {self.conf_topic}\n"
            f"Model: {self.model_path}\n"
            f"Encoder: {self.label_encoder_path}\n"
            f"Feature order: {self.feature_order_path}\n"
        )

    def _load_joblib(self, path: str, name: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {name} file: {path}")
        return joblib.load(path)

    # ---------------- main sync callback ----------------

    def cb_sync(self, cloud_msg: PointCloud2, mask_msg: Image):
        xyz = pc2_to_xyz(cloud_msg)
        mask_u8 = self.bridge.imgmsg_to_cv2(mask_msg, desired_encoding="mono8")

        pts_raw = int(xyz.shape[0])

        if xyz.shape[0] < self.min_points:
            return

        # ---------------- ADAPTIVE VOXEL DOWNSAMPLE (unchanged) ----------------
        if pts_raw > self.adaptive_voxel_threshold:
            xyz = voxel_downsample(xyz, self.voxel_size)
        # ---------------------------------------------------------------------

        if xyz.shape[0] < self.min_points:
            return

        center = xyz.mean(axis=0).astype(np.float64)
        X = (xyz.astype(np.float64) - center[None, :])

        w, V = pca_eigs(X)
        s = float(w.sum()) + 1e-12
        w_norm = w / s

        lambda1_norm = float(w_norm[0])
        lambda2_norm = float(w_norm[1])
        lambda3_norm = float(w_norm[2])

        linearity = float((w_norm[0] - w_norm[1]) / (w_norm[0] + 1e-12))
        planarity = float((w_norm[1] - w_norm[2]) / (w_norm[0] + 1e-12))

        axis = V[:, 0]

        proj = X @ V
        mins = proj.min(axis=0)
        maxs = proj.max(axis=0)
        dims = (maxs - mins).astype(np.float64)
        d_sorted = np.sort(dims)[::-1]
        L = float(d_sorted[0] + 1e-12)
        Wd = float(d_sorted[1] + 1e-12)
        H = float(d_sorted[2] + 1e-12)

        L_over_H = float(L / H)
        L_over_W = float(L / Wd)
        W_over_H = float(Wd / H)

        plane1, in1 = ransac_plane(
            X, dist_thresh=self.plane_dist_thresh, iters=self.plane_iters, min_inliers=self.plane_min_inliers
        )
        first_plane_inlier_ratio = float(in1.sum() / max(1, X.shape[0]))

        angle_between_top_2_planes = 0.0
        second_plane_inlier_ratio = 0.0

        if plane1 is not None and int(in1.sum()) >= self.plane_min_inliers:
            X2 = X[~in1]
            if X2.shape[0] >= self.plane_min_inliers:
                plane2, in2 = ransac_plane(
                    X2, dist_thresh=self.plane_dist_thresh, iters=self.plane_iters, min_inliers=self.plane_min_inliers
                )
                if plane2 is not None:
                    second_plane_inlier_ratio = float(in2.sum() / max(1, X.shape[0]))
                    angle_between_top_2_planes = angle_between_normals_deg(plane1[:3], plane2[:3])

        radial_std_norm = radial_std_norm_to_axis(X, axis, np.zeros(3, dtype=np.float64))
        cylinder_circ_cv = cylinder_circularity_cv(X, axis, np.zeros(3, dtype=np.float64), nbins=24)

        sph_c, sph_r = sphere_fit_lstsq(X)
        sphere_fit_residual_norm = 1.0
        if sph_c is not None and sph_r is not None:
            d = np.linalg.norm(X - sph_c[None, :], axis=1)
            res = np.median(np.abs(d - sph_r))
            sphere_fit_residual_norm = float(res / (sph_r + 1e-12))

        circ2d, ar2d, sol2d = mask_2d_features(mask_u8)

        feat = np.array([
            linearity,
            first_plane_inlier_ratio,
            radial_std_norm,
            cylinder_circ_cv,
            second_plane_inlier_ratio,
            planarity,
            angle_between_top_2_planes,
            lambda3_norm,
            sphere_fit_residual_norm,
            L_over_H,
            L_over_W,
            W_over_H,
            lambda1_norm,
            lambda2_norm,
            circ2d,
            ar2d,
            sol2d,
        ], dtype=np.float32)

        # publish features (unchanged)
        msg_out = Float32MultiArray()
        msg_out.data = feat.tolist()
        self.pub_features.publish(msg_out)

        # Reorder to model expected feature order (inference only)
        x_model = feat[self._model_feat_indices].astype(np.float32)[None, :]

        # Predict label + confidence
        try:
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(x_model)[0]
                idx = int(np.argmax(proba))
                conf = float(proba[idx])
            else:
                pred = self.model.predict(x_model)[0]
                conf = 1.0
                idx = pred

            # decode label
            if self.label_encoder is not None and hasattr(self.label_encoder, "inverse_transform"):
                pred_label = str(self.label_encoder.inverse_transform([int(idx)])[0])
            else:
                if hasattr(self.model, "classes_") and isinstance(idx, (int, np.integer)):
                    pred_label = str(self.model.classes_[int(idx)])
                else:
                    pred_label = str(idx)

        except Exception as e:
            self.get_logger().warn(f"Model inference failed: {e}")
            return

        # publish label + confidence
        out_label = String()
        out_label.data = pred_label
        self.pub_label.publish(out_label)

        out_conf = Float32()
        out_conf.data = float(conf)
        self.pub_conf.publish(out_conf)

        # terminal display (throttled)
        #now = time.time()
        #if (now - self._last_print_t) >= self.print_period_s:
         #   self._last_print_t = now
         #   self.get_logger().info(
          #      f"Pred: {pred_label} | conf={conf:.3f} | pts_raw={pts_raw} | pts_used={int(xyz.shape[0])}"
           # )


def main():
    rclpy.init()
    node = GestureFeatureExtractor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()