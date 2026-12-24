"""电磁铁（激光挡片）控制小软件（独立于 LFA 主软件）。

硬件：UNO（D7）→ 继电器模块 → 推拉电磁铁。
协议：solenoid_firmware v1.1 的 TRAIN / RETRACT / STATE / ID。

功能
----
设置脉冲数、通电时长和周期（相邻两次通电起点之间的时间），
点“施加脉冲”后由板子自计时连发；点“立即停止”随时断电。

线程模型与加热片小软件一致：串口收发放在 HeaterWorker 式的后台线程，
界面只提交命令、读共享状态；连发期间后台线程顺便读板子的
DONE PULSE / DONE TRAIN / ABORT 事件，用来显示进度。

用法::

    D:/MINICONDA/envs/casimir/python.exe -m solenoid.solenoid_gui
    # 或双击 solenoid/run.bat
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtWidgets

# 允许直接按脚本运行（python solenoid/solenoid_gui.py）时也能找到包
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from solenoid.solenoid_link import (CH340_VID, SolenoidError,  # noqa: E402
                                        SolenoidLink, list_ports)
else:
    from .solenoid_link import (CH340_VID, SolenoidError,  # noqa: E402
                                SolenoidLink, list_ports)


def period_to_off(period_ms: int, on_ms: int) -> int:
    """周期（通电起点间隔）换算成固件的 off_ms。"""
    return int(period_ms) - int(on_ms)


class SolenoidWorker(QtCore.QThread):
    """串口工作线程：执行界面命令，并在连发期间读取板子事件。"""

    state_changed = QtCore.Signal(dict)
    message = QtCore.Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cmd: "queue.Queue[tuple]" = queue.Queue()
        self._lock = threading.RLock()
        self._link: SolenoidLink | None = None
        self._connected = False
        self._training = False
        self._state = {
            "connected": False, "firmware": "", "port": "",
            "max_ms": 3000, "busy": False, "count": 0, "error": "",
        }
        self._stop = False

    # -- 界面调用 ----------------------------------------------------------
    def submit(self, *cmd) -> None:
        self._cmd.put(cmd)

    def stop(self) -> None:
        self._stop = True
        self._cmd.put(("quit",))

    # -- 线程主体 ----------------------------------------------------------
    def run(self) -> None:
        while not self._stop:
            try:
                cmd = self._cmd.get(timeout=0.02)
            except queue.Empty:
                cmd = None

            if cmd is not None:
                kind = cmd[0]
                if kind == "quit":
                    break
                if kind == "connect":
                    self._do_connect(cmd[1])
                elif kind == "disconnect":
                    self._do_disconnect()
                elif kind == "train":
                    self._do_train(int(cmd[1]), int(cmd[2]), int(cmd[3]))
                elif kind == "stop":
                    self._do_stop()

            self._poll_events()
            self._emit_state()

    # -- 命令实现 ----------------------------------------------------------
    def _do_connect(self, port: str) -> None:
        self._do_disconnect()
        self.message.emit(f"正在打开 {port} …", False)
        link = SolenoidLink(port)
        try:
            fw = link.open(port)
        except Exception as exc:                                  # noqa: BLE001
            self.message.emit(str(exc), True)
            self._connected = False
            self._publish(connected=False, error=str(exc), port=port)
            return
        with self._lock:
            self._link = link
            self._connected = True
            self._training = False
        self.message.emit(
            f"已连接 {port}，固件 v{fw}，通电上限 {link.max_ms} ms", False)
        self._publish(connected=True, firmware=fw, port=port,
                      max_ms=link.max_ms, busy=False, count=0, error="")

    def _do_disconnect(self) -> None:
        link, self._link = self._link, None
        self._connected = False
        self._training = False
        if link is not None:
            try:
                link.close()
            except Exception:                                     # noqa: BLE001
                pass
        self._publish(connected=False, busy=False)

    def _do_train(self, n: int, on_ms: int, period_ms: int) -> None:
        link = self._link
        if not self._connected or link is None:
            self.message.emit("未连接，不能施加脉冲", True)
            return
        off_ms = period_to_off(period_ms, on_ms)
        try:
            with self._lock:
                ack = link.train(n, on_ms, off_ms)
        except Exception as exc:                                  # noqa: BLE001
            self.message.emit(f"施加脉冲失败：{exc}", True)
            self._publish(error=str(exc))
            return
        self._training = True
        self.message.emit(
            f"开始连发：{n} 个脉冲，通电 {on_ms} ms，周期 {period_ms} ms"
            f"（间隔 {off_ms} ms）  [{ack}]", False)
        self._publish(busy=True, error="")

    def _do_stop(self) -> None:
        link = self._link
        self._training = False
        if not self._connected or link is None:
            return
        try:
            with self._lock:
                raw = link.stop()
        except Exception as exc:                                  # noqa: BLE001
            self.message.emit(f"停止失败：{exc}", True)
            return
        self.message.emit(f"已停止：{raw}", False)
        self._publish(busy=False)

    def _poll_events(self) -> None:
        """连发期间读板子主动发来的行，更新进度。"""
        link = self._link
        if not self._connected or link is None or not self._training:
            return
        try:
            with self._lock:
                raw = link.read_event(timeout=0.02)
        except Exception as exc:                                  # noqa: BLE001
            self.message.emit(f"读取事件失败：{exc}", True)
            self._training = False
            self._publish(busy=False, error=str(exc))
            return
        if raw is None:
            return
        if raw.startswith("DONE PULSE"):
            f = {k: v for k, v in (tok.split("=", 1) for tok in raw.split() if "=" in tok)}
            idx = int(f.get("idx", 0))
            self.message.emit(
                f"第 {idx} 个脉冲完成，实测通电 {int(f.get('dur_us', 0)) / 1000:.1f} ms",
                False)
            self._publish(count=idx)
        elif raw.startswith("DONE TRAIN") or raw.startswith("ABORT"):
            self._training = False
            self.message.emit(
                "连发完成" if raw.startswith("DONE TRAIN") else f"连发被中断：{raw}",
                raw.startswith("ABORT"))
            self._publish(busy=False)

    # -- 状态 --------------------------------------------------------------
    def _publish(self, **kw) -> None:
        with self._lock:
            self._state.update(kw)
        self._emit_state()

    def _emit_state(self) -> None:
        with self._lock:
            snap = dict(self._state)
        self.state_changed.emit(snap)


class SolenoidWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("电磁铁控制")
        self.resize(560, 400)
        self.worker = SolenoidWorker(self)
        self.worker.state_changed.connect(self._on_state)
        self.worker.message.connect(self._on_message)
        self.worker.start()

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        # --- 连接区 ---
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("串口"))
        self.cb_port = QtWidgets.QComboBox()
        self.cb_port.setMinimumWidth(240)
        row.addWidget(self.cb_port)
        self.btn_refresh = QtWidgets.QPushButton("刷新")
        self.btn_refresh.clicked.connect(self._refresh_ports)
        row.addWidget(self.btn_refresh)
        self.btn_connect = QtWidgets.QPushButton("连接")
        self.btn_connect.clicked.connect(self._toggle_connect)
        row.addWidget(self.btn_connect)
        lay.addLayout(row)

        self.lbl_conn = QtWidgets.QLabel("未连接")
        self.lbl_conn.setStyleSheet("color:#666;")
        lay.addWidget(self.lbl_conn)

        # --- 脉冲区 ---
        box = QtWidgets.QGroupBox("脉冲设置")
        form = QtWidgets.QFormLayout(box)

        self.sp_n = QtWidgets.QSpinBox()
        self.sp_n.setRange(1, 255)
        self.sp_n.setValue(1)
        self.sp_n.setSuffix(" 个")
        form.addRow("脉冲数", self.sp_n)

        self.sp_on = QtWidgets.QSpinBox()
        self.sp_on.setRange(10, 3000)
        self.sp_on.setSingleStep(10)
        self.sp_on.setValue(100)
        self.sp_on.setSuffix(" ms")
        form.addRow("通电时长", self.sp_on)

        self.sp_period = QtWidgets.QSpinBox()
        self.sp_period.setRange(20, 60000)
        self.sp_period.setSingleStep(100)
        self.sp_period.setValue(1000)
        self.sp_period.setSuffix(" ms")
        self.sp_period.valueChanged.connect(self._update_off_hint)
        self.sp_on.valueChanged.connect(self._update_off_hint)
        form.addRow("周期（起点间隔）", self.sp_period)

        self.lbl_off = QtWidgets.QLabel("—")
        self.lbl_off.setStyleSheet("color:#666;")
        form.addRow("实际断电间隔", self.lbl_off)

        rb = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("施加脉冲")
        self.btn_start.clicked.connect(self._start)
        rb.addWidget(self.btn_start)
        self.btn_stop = QtWidgets.QPushButton("立即停止")
        self.btn_stop.setStyleSheet(
            "QPushButton{background:#c0392b;color:white;font-weight:600;}"
            "QPushButton:disabled{background:#e0b4ae;}")
        self.btn_stop.clicked.connect(self._stop)
        rb.addWidget(self.btn_stop)
        rb.addStretch(1)
        form.addRow(rb)
        lay.addWidget(box)

        # --- 状态 ---
        self.lbl_state = QtWidgets.QLabel("—")
        self.lbl_state.setStyleSheet("color:#1a7f37;font-weight:600;")
        lay.addWidget(self.lbl_state)

        # --- 日志 ---
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        lay.addWidget(self.log, 1)

        self._connected = False
        self._busy = False
        self._max_ms = 3000
        self._refresh_ports()
        self._update_off_hint()
        self._set_controls(False)

    # -- 界面动作 ----------------------------------------------------------
    def _refresh_ports(self) -> None:
        cur = self.cb_port.currentData()
        ports = list_ports()
        self.cb_port.clear()
        for p in ports:
            self.cb_port.addItem(f"{p.device} — {p.description}", p.device)
        idx = -1
        if cur:
            idx = self.cb_port.findData(cur)
        if idx < 0:
            # 默认选 UNO 的 CH340 口，避免连到蓝牙或测温仪串口
            for i, p in enumerate(ports):
                desc = (p.description or "").upper()
                if (getattr(p, "vid", None) == CH340_VID
                        or "CH340" in desc):
                    idx = i
                    break
        if idx < 0 and ports:
            idx = 0
        if idx >= 0:
            self.cb_port.setCurrentIndex(idx)

    def _update_off_hint(self) -> None:
        off = period_to_off(self.sp_period.value(), self.sp_on.value())
        if off < 0:
            self.lbl_off.setText("周期小于通电时长，无法施加")
            self.lbl_off.setStyleSheet("color:#c0392b;")
        else:
            self.lbl_off.setText(f"{off} ms")
            self.lbl_off.setStyleSheet("color:#666;")

    def _toggle_connect(self) -> None:
        if self._connected:
            self.worker.submit("disconnect")
        else:
            port = self.cb_port.currentData() or self.cb_port.currentText()
            if port:
                self.worker.submit("connect", port)

    def _start(self) -> None:
        n = self.sp_n.value()
        on_ms = self.sp_on.value()
        period = self.sp_period.value()
        off = period_to_off(period, on_ms)
        if off < 0:
            self._on_message("周期必须不小于通电时长", True)
            return
        if on_ms > self._max_ms:
            self._on_message(f"通电时长 {on_ms} ms 超过板子上限 {self._max_ms} ms", True)
            return
        self.worker.submit("train", n, on_ms, period)

    def _stop(self) -> None:
        self.worker.submit("stop")

    def _set_controls(self, connected: bool, busy: bool = False) -> None:
        for w in (self.sp_n, self.sp_on, self.sp_period):
            w.setEnabled(connected and not busy)
        self.btn_start.setEnabled(connected and not busy)
        self.btn_stop.setEnabled(connected)

    def _on_state(self, st: dict) -> None:
        self._connected = bool(st.get("connected"))
        self._busy = bool(st.get("busy"))
        self._max_ms = int(st.get("max_ms", 3000))
        self.btn_connect.setText("断开" if self._connected else "连接")
        self._set_controls(self._connected, self._busy)
        if self._connected:
            self.lbl_conn.setText(
                f"已连接 {st.get('port','')} ｜ 固件 v{st.get('firmware','?')}"
                f" ｜ 通电上限 {self._max_ms} ms")
            self.lbl_conn.setStyleSheet("color:#1a7f37;")
            if self._busy:
                self.lbl_state.setText(f"连发中：已完成 {st.get('count', 0)} 个脉冲")
            else:
                self.lbl_state.setText(
                    f"空闲（累计动作 {st.get('count', 0)} 次）")
        else:
            self.lbl_conn.setText("未连接" + (
                f"：{st.get('error')}" if st.get("error") else ""))
            self.lbl_conn.setStyleSheet(
                "color:#c0392b;" if st.get("error") else "color:#666;")
            self.lbl_state.setText("—")

    def _on_message(self, text: str, is_err: bool) -> None:
        prefix = "✗ " if is_err else "· "
        self.log.appendPlainText(prefix + text)

    def closeEvent(self, ev) -> None:
        self.worker.stop()
        self.worker.wait(2500)
        super().closeEvent(ev)


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    w = SolenoidWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
