#!/usr/bin/env python3
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from std_msgs.msg import String, Float32, Bool

from PyQt5.QtWidgets import (
    QApplication, QLabel, QWidget, QVBoxLayout, QGridLayout,
    QPushButton, QHBoxLayout
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QFont


class StatusGUI(Node):
    def __init__(self):
        super().__init__("status_gui_node")

        # ---- params (match your topics) ----
        self.declare_parameter("shape_label_topic", "/shape_label")
        self.declare_parameter("shape_conf_topic", "/shape_confidence")

        self.declare_parameter("ack_topic", "/finger_pattern_ack")
        self.declare_parameter("pattern_topic", "/finger_pattern")

        self.declare_parameter("grab_ready_topic", "/grab_ready")
        self.declare_parameter("ideal_state_topic", "/gripper/ideal_state")

        self.declare_parameter("cmd_topic", "/finger_control_cmd")
        self.declare_parameter("update_ref_topic", "ui/update_ref")

        # same logic as com_node
        self.declare_parameter("ack_fresh_window_s", 15.0)

        # ---- read params ----
        self.shape_label_topic = str(self.get_parameter("shape_label_topic").value)
        self.shape_conf_topic  = str(self.get_parameter("shape_conf_topic").value)

        self.ack_topic     = str(self.get_parameter("ack_topic").value)
        self.pattern_topic = str(self.get_parameter("pattern_topic").value)

        self.grab_ready_topic  = str(self.get_parameter("grab_ready_topic").value)
        self.ideal_state_topic = str(self.get_parameter("ideal_state_topic").value)

        self.cmd_topic        = str(self.get_parameter("cmd_topic").value)
        self.update_ref_topic = str(self.get_parameter("update_ref_topic").value)

        self.ack_fresh_window_s = float(self.get_parameter("ack_fresh_window_s").value)

        # ---- state ----
        self.shape = "Waiting..."
        self.confidence = 0.0
        self.auto_mode = None  # True/False/None

        self.grab_ready = False
        self.ideal_state = False

        self.last_sent_pattern = "-----"
        self.last_ack_pattern = "-----"
        self.last_ack_time_mono = 0.0

        # ---- pubs ----
        self.pub_cmd = self.create_publisher(String, self.cmd_topic, 10)
        self.pub_update_ref = self.create_publisher(Bool, self.update_ref_topic, 10)

        # IMPORTANT: make ack_expired "stick" for late subscribers (TRANSIENT_LOCAL)
        qos_ack = QoSProfile(depth=1)
        qos_ack.reliability = ReliabilityPolicy.RELIABLE
        qos_ack.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.pub_ack_expired = self.create_publisher(Bool, "/ack_expired", qos_ack)

        # ---- subs ----
        self.create_subscription(String, self.shape_label_topic, self._on_shape, 10)
        self.create_subscription(Float32, self.shape_conf_topic, self._on_conf, 10)

        self.create_subscription(String, self.pattern_topic, self._on_pattern, 10)
        self.create_subscription(String, self.ack_topic, self._on_ack, 10)

        self.create_subscription(Bool, self.grab_ready_topic, self._on_grab_ready, 10)
        self.create_subscription(Bool, self.ideal_state_topic, self._on_ideal_state, 10)

    # ---- callbacks ----
    def _on_shape(self, msg: String):
        self.shape = msg.data

    def _on_conf(self, msg: Float32):
        self.confidence = float(msg.data)

    def _on_pattern(self, msg: String):
        s = (msg.data or "").strip()
        if s:
            self.last_sent_pattern = s

    def _on_ack(self, msg: String):
        data = (msg.data or "").strip()
        if not data:
            return

        # AUTO mode comes from ACK topic
        if data.startswith("AUTO:"):
            val = data[5:].strip().lower()
            if val == "on":
                self.auto_mode = True
            elif val == "off":
                self.auto_mode = False
            return

        # ACK freshness + last acked pattern
        if data.startswith("ACK:"):
            self.last_ack_time_mono = time.monotonic()
            self.last_ack_pattern = data[4:].strip() or "-----"
            return

    def _on_grab_ready(self, msg: Bool):
        self.grab_ready = bool(msg.data)

    def _on_ideal_state(self, msg: Bool):
        self.ideal_state = bool(msg.data)

    # ---- actions ----
    def send_state_query(self):
        m = String()
        m.data = "state?"
        self.pub_cmd.publish(m)

    def send_update_ref(self):
        m = Bool()
        m.data = True
        self.pub_update_ref.publish(m)

    # ---- helpers ----
    def ack_is_fresh(self) -> bool:
        if self.last_ack_time_mono <= 0.0:
            return False
        return (time.monotonic() - self.last_ack_time_mono) <= self.ack_fresh_window_s


class GUIWindow(QWidget):
    def __init__(self, ros_node: StatusGUI):
        super().__init__()
        self.node = ros_node

        self.setWindowTitle("Controller + Vision Status")
        self.setGeometry(200, 200, 520, 340)

        root = QVBoxLayout()

        title = QLabel("System Status")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        root.addWidget(title)

        grid = QGridLayout()

        label_font = QFont()
        label_font.setPointSize(14)
        label_font.setBold(True)

        value_font = QFont()
        value_font.setPointSize(14)

        def mk_label(txt):
            l = QLabel(txt)
            l.setFont(label_font)
            return l

        def mk_value(txt="---"):
            v = QLabel(txt)
            v.setFont(value_font)
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            return v

        # --- rows ---
        self.v_shape = mk_value()
        self.v_conf  = mk_value()
        self.v_auto  = mk_value()
        self.v_ideal = mk_value()
        self.v_grab  = mk_value()

        # Pattern + dot
        self.v_pattern = mk_value()
        self.dot = QLabel("●")
        self.dot.setFont(QFont("Arial", 18, QFont.Bold))
        self.dot.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)

        # Build grid
        r = 0
        grid.addWidget(mk_label("Shape:"), r, 0);        grid.addWidget(self.v_shape, r, 1); r += 1
        grid.addWidget(mk_label("Confidence:"), r, 0);   grid.addWidget(self.v_conf,  r, 1); r += 1
        grid.addWidget(mk_label("Auto Mode:"), r, 0);    grid.addWidget(self.v_auto,  r, 1); r += 1
        grid.addWidget(mk_label("Ideal:"), r, 0);        grid.addWidget(self.v_ideal, r, 1); r += 1
        grid.addWidget(mk_label("Grab Ready:"), r, 0);   grid.addWidget(self.v_grab,  r, 1); r += 1

        grid.addWidget(mk_label("Last Pattern:"), r, 0)
        pat_row = QHBoxLayout()
        pat_row.addWidget(self.v_pattern)
        pat_row.addWidget(self.dot)
        pat_row.addStretch(1)
        pat_wrap = QWidget()
        pat_wrap.setLayout(pat_row)
        grid.addWidget(pat_wrap, r, 1)
        r += 1

        root.addLayout(grid)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_state = QPushButton("Request State Update")
        self.btn_ref   = QPushButton("Update Reference Frame")
        self.btn_stop_all = QPushButton("STOP ALL")

        self.btn_state.clicked.connect(self.node.send_state_query)
        self.btn_ref.clicked.connect(self.node.send_update_ref)
        self.btn_stop_all.clicked.connect(self.close)

        self.btn_state.setMinimumHeight(40)
        self.btn_ref.setMinimumHeight(40)
        self.btn_stop_all.setMinimumHeight(40)

        btn_row.addWidget(self.btn_state)
        btn_row.addWidget(self.btn_ref)
        btn_row.addWidget(self.btn_stop_all)
        root.addLayout(btn_row)

        self.setLayout(root)

        # UI update timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_text)
        self.timer.start(100)

    def update_text(self):
        self.v_shape.setText(str(self.node.shape))
        self.v_conf.setText(f"{self.node.confidence:.2f}")

        if self.node.auto_mode is True:
            self.v_auto.setText("ON")
        elif self.node.auto_mode is False:
            self.v_auto.setText("OFF")
        else:
            self.v_auto.setText("UNKNOWN")

        self.v_ideal.setText("TRUE" if self.node.ideal_state else "FALSE")
        self.v_grab.setText("TRUE" if self.node.grab_ready else "FALSE")

        self.v_pattern.setText(self.node.last_sent_pattern)

        # Dot color based on ACK freshness
        fresh = self.node.ack_is_fresh()
        if fresh:
            self.dot.setStyleSheet("color: #00c853;")  # green
        else:
            self.dot.setStyleSheet("color: #d50000;")  # red

        # REQUIRED CHANGE: publish /ack_expired CONTINUOUSLY (so it "stays")
        expired = not fresh
        msg = Bool()
        msg.data = bool(expired)
        self.node.pub_ack_expired.publish(msg)

    def closeEvent(self, event):
        try:
            if hasattr(self, "timer") and self.timer is not None:
                self.timer.stop()
        except Exception:
            pass
        event.accept()


def main():
    rclpy.init()

    ros_node = StatusGUI()

    app = QApplication(sys.argv)
    window = GUIWindow(ros_node)
    window.show()

    spin_timer = QTimer()
    spin_timer.timeout.connect(lambda: rclpy.spin_once(ros_node, timeout_sec=0.0))
    spin_timer.start(10)

    exit_code = app.exec_()

    try:
        spin_timer.stop()
    except Exception:
        pass

    ros_node.destroy_node()
    rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()