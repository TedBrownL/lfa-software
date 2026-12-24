"""加热片控制小软件（独立于 LFA 主软件）。

硬件：UNO（D9 PWM）→ MOSFET 模块 → 圆形加热片（12 V，与 UNO 共地）。
协议：solenoid_firmware v1.1 的 HEAT / HEATOFF / STATE / CFG HEATTIMEOUT。

为什么用独立后台线程
--------------------
串口一次读写可能要几十毫秒，心跳又要每 1 s 发一次；如果都放在界面线程，
拖滑条、点按钮会明显卡顿。这里把所有串口操作放在 HeaterWorker(QThread)，
界面只通过命令队列提交请求、定时读共享状态。

心跳与安全
----------
固件超过 heat_timeout_ms（默认 5 s）没有收到新的 HEAT 就自动关断。
界面在线时每 1 s 重发一次当前占空比，相当于心跳；界面崩溃或 USB 断开，
板子自己会在超时后关断。

用法::

    D:/MINICONDA/envs/casimir/python.exe -m heater.heater_gui
    # 或
    D:/MINICONDA/envs/casimir/python.exe heater/heater_gui.py
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtWidgets

# 允许直接按脚本运行（python heater/heater_gui.py）时也能找到包
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from heater.heater_link import (CH340_VID, HeaterError,  # noqa: E402
                                    HeaterLink, list_ports)
else:
    from .heater_link import CH340_VID, HeaterError, HeaterLink, list_ports


class HeaterWorker(QtCore.QThread):
    """串口工作线程：执行界面提交的命令，并周期发送心跳。"""

    HEARTBEAT_S = 1.0

    state_changed = QtCore.Signal(dict)
    message = QtCore.Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cmd: "queue.Queue[tuple]" = queue.Queue()
        self._lock = threading.RLock()
        self._link: HeaterLink | None = None
        self._connected = False
        self._target_pct = 0
        self._wants_heat = False
        self._state = {
            "connected": False, "firmware": "", "port": "",
            "heat_pin": 9, "heat_pct": 0, "heat_pwm": 0,
            "heat_timeout_ms": 5000, "error": "",
        }
        self._stop = False
        self._last_hb = 0.0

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
                cmd = self._cmd.get(timeout=0.05)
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
                elif kind == "set":
                    self._do_set(int(cmd[1]))
                elif kind == "off":
                    self._do_off()
                elif kind == "timeout":
                    self._do_timeout(int(cmd[1]))

            now = time.perf_counter()
            if (self._connected and self._wants_heat
                    and now - self._last_hb >= self.HEARTBEAT_S):
                self._last_hb = now
                link = self._link
                try:
                    with self._lock:
                        link.set_heat(self._target_pct)
                except Exception as exc:                          # noqa: BLE001
                    self.message.emit(f"心跳失败：{exc}", True)
                    self._publish(error=str(exc))

            self._emit_state()

    # -- 命令实现 ----------------------------------------------------------
    def _do_connect(self, port: str) -> None:
        self._do_disconnect()
        self.message.emit(f"正在打开 {port} …", False)
        link = HeaterLink(port)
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
            self._target_pct = 0
            self._wants_heat = False
        self.message.emit(
            f"已连接 {port}，固件 v{fw}，加热引脚 D{link.heat_pin}，"
            f"心跳超时 {link.heat_timeout_ms} ms", False)
        self._publish(connected=True, firmware=fw, port=port,
                      heat_pin=link.heat_pin, heat_pct=0, heat_pwm=0,
                      heat_timeout_ms=link.heat_timeout_ms, error="")

    def _do_disconnect(self) -> None:
        link, self._link = self._link, None
        self._connected = False
        self._wants_heat = False
        self._target_pct = 0
        if link is not None:
            try:
                link.close()
            except Exception:                                     # noqa: BLE001
                pass
        self._publish(connected=False, heat_pct=0, heat_pwm=0)

    def _do_set(self, pct: int) -> None:
        link = self._link
        if not self._connected or link is None:
            self.message.emit("未连接，不能设置加热功率", True)
            return
        try:
            with self._lock:
                st = link.set_heat(pct)
        except Exception as exc:                                  # noqa: BLE001
            self.message.emit(f"设置失败：{exc}", True)
            self._publish(error=str(exc))
            return
        self._target_pct = pct
        self._wants_heat = pct > 0
        self._last_hb = time.perf_counter()
        self._publish(heat_pct=st.heat_pct, heat_pwm=st.heat_pwm, error="")
        self.message.emit(
            f"加热 {st.heat_pct}%（PWM {st.heat_pwm}/255）", False)

    def _do_off(self) -> None:
        link = self._link
        self._wants_heat = False
        self._target_pct = 0
        if not self._connected or link is None:
            return
        try:
            with self._lock:
                st = link.off()
        except Exception as exc:                                  # noqa: BLE001
            self.message.emit(f"关断失败：{exc}", True)
            return
        self._publish(heat_pct=st.heat_pct, heat_pwm=st.heat_pwm, error="")
        self.message.emit("加热已关断", False)

    def _do_timeout(self, ms: int) -> None:
        link = self._link
        if not self._connected or link is None:
            return
        try:
            with self._lock:
                raw = link.set_timeout(ms)
        except Exception as exc:                                  # noqa: BLE001
            self.message.emit(f"设置超时失败：{exc}", True)
            return
        self._publish(heat_timeout_ms=link.heat_timeout_ms)
        self.message.emit(f"心跳超时改为 {ms} ms（{raw}）", False)

    # -- 状态 --------------------------------------------------------------
    def _publish(self, **kw) -> None:
        with self._lock:
            self._state.update(kw)
        self._emit_state()

    def _emit_state(self) -> None:
        with self._lock:
            snap = dict(self._state)
        self.state_changed.emit(snap)


class HeaterWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("加热片控制")
        self.resize(560, 380)
        self.worker = HeaterWorker(self)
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

        # --- 功率区 ---
        box = QtWidgets.QGroupBox("加热功率")
        gl = QtWidgets.QVBoxLayout(box)
        r1 = QtWidgets.QHBoxLayout()
        r1.addWidget(QtWidgets.QLabel("占空比"))
        self.sl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl.setRange(0, 100)
        self.sl.setTickInterval(10)
        self.sl.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        r1.addWidget(self.sl, 1)
        self.sp = QtWidgets.QSpinBox()
        self.sp.setRange(0, 100)
        self.sp.setSuffix(" %")
        r1.addWidget(self.sp)
        self.sl.valueChanged.connect(self.sp.setValue)
        self.sp.valueChanged.connect(self.sl.setValue)
        gl.addLayout(r1)

        r2 = QtWidgets.QHBoxLayout()
        self.btn_apply = QtWidgets.QPushButton("设定功率")
        self.btn_apply.clicked.connect(self._apply)
        r2.addWidget(self.btn_apply)
        self.btn_off = QtWidgets.QPushButton("立即关断")
        self.btn_off.setStyleSheet(
            "QPushButton{background:#c0392b;color:white;font-weight:600;}"
            "QPushButton:disabled{background:#e0b4ae;}")
        self.btn_off.clicked.connect(self._off)
        r2.addWidget(self.btn_off)
        r2.addStretch(1)
        gl.addLayout(r2)
        lay.addWidget(box)

        # --- 心跳超时 ---
        rt = QtWidgets.QHBoxLayout()
        rt.addWidget(QtWidgets.QLabel("失联自动关断超时"))
        self.sp_to = QtWidgets.QSpinBox()
        self.sp_to.setRange(500, 60000)
        self.sp_to.setSingleStep(500)
        self.sp_to.setValue(5000)
        self.sp_to.setSuffix(" ms")
        rt.addWidget(self.sp_to)
        self.btn_to = QtWidgets.QPushButton("写入")
        self.btn_to.clicked.connect(
            lambda: self.worker.submit("timeout", self.sp_to.value()))
        rt.addWidget(self.btn_to)
        rt.addStretch(1)
        lay.addLayout(rt)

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
        self._refresh_ports()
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

    def _toggle_connect(self) -> None:
        if self._connected:
            self.worker.submit("disconnect")
        else:
            port = self.cb_port.currentData() or self.cb_port.currentText()
            if port:
                self.worker.submit("connect", port)

    def _apply(self) -> None:
        self.worker.submit("set", self.sp.value())

    def _off(self) -> None:
        self.worker.submit("off")

    def _set_controls(self, on: bool) -> None:
        for w in (self.sl, self.sp, self.btn_apply, self.btn_off, self.sp_to,
                  self.btn_to):
            w.setEnabled(on)

    def _on_state(self, st: dict) -> None:
        self._connected = bool(st.get("connected"))
        self.btn_connect.setText("断开" if self._connected else "连接")
        self._set_controls(self._connected)
        if self._connected:
            self.lbl_conn.setText(
                f"已连接 {st.get('port','')} ｜ 固件 v{st.get('firmware','?')}"
                f" ｜ 加热引脚 D{st.get('heat_pin', 9)} ｜ 心跳超时 "
                f"{st.get('heat_timeout_ms', 5000)} ms")
            self.lbl_conn.setStyleSheet("color:#1a7f37;")
            self.lbl_state.setText(
                f"当前：{st.get('heat_pct', 0)} %"
                f"（PWM {st.get('heat_pwm', 0)}/255）")
            if not self.sl.isSliderDown():
                self.sl.setValue(int(st.get("heat_pct", 0)))
                self.sp.setValue(int(st.get("heat_pct", 0)))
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
    w = HeaterWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
