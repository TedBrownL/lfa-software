"""电磁铁串口链路（供 solenoid_gui.py 使用）。

硬件：UNO（D7）→ 继电器模块 → 推拉电磁铁，固件 solenoid_firmware v1.1。
协议沿用固件已有命令：
  ID                    握手，返回 SOLENOID v1.1 max_ms=...
  TRAIN <n> <on> <off>  连发 n 个脉冲：通电 on ms、间隔 off ms
  RETRACT / STOP        立即断电、终止连发
  STATE                 查询状态
  CFG POLARITY ...      切换继电器有效电平

周期与间隔
----------
界面上的“周期”指相邻两次通电开始的间隔，所以
    off_ms = 周期 - 通电时长
周期必须大于通电时长，否则相邻脉冲会连成一片。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

DEFAULT_BAUD = 115200
CH340_VID = 0x1A86


class SolenoidError(RuntimeError):
    """链路层失败：打不开、握手不对、板子拒绝命令。"""


@dataclass
class SolenoidState:
    ok: bool = False
    reason: str = ""
    firmware: str = ""
    max_ms: int = 3000
    relay_on: bool = False
    mode: str = "IDLE"
    count: int = 0
    raw: str = ""


def _parse_fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def list_ports() -> list:
    from serial.tools import list_ports as lp
    return list(lp.comports())


class SolenoidLink:
    """到电磁铁固件的串口连接（同步、线程安全）。"""

    def __init__(self, port: str = "COM9", baud: int = DEFAULT_BAUD):
        self.port = port
        self.baud = baud
        self._ser = None
        self._lock = threading.RLock()
        self.firmware = ""
        self.max_ms = 3000

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._ser is not None and getattr(self._ser, "is_open", False)

    def open(self, port: str | None = None) -> str:
        import serial

        if port:
            self.port = port
        with self._lock:
            if self._ser is not None:
                self._close_locked()
            try:
                ser = serial.Serial(self.port, self.baud, timeout=0.2)
            except serial.SerialException as exc:
                raise SolenoidError(
                    f"打不开 {self.port}：{exc}\n"
                    "请确认：板子已上电、USB 是数据线、"
                    "Arduino IDE 串口监视器没有占用该端口。") from exc
            self._ser = ser
        # CH340 打开口会让 UNO 复位，固件约 1.6 s 后打印 READY
        ser.reset_input_buffer()
        time.sleep(1.6)
        ser.reset_input_buffer()
        with self._lock:
            self._write("ID")
            r = self._wait_for({"SOLENOID"}, 2.0)
            if r is None:
                self._write("ID")
                r = self._wait_for({"SOLENOID"}, 2.0)
            if r is None:
                self._close_locked()
                raise SolenoidError(
                    f"{self.port} 没有回应电磁铁固件（ID）。"
                    "请确认已烧写 solenoid_firmware，波特率 115200。")
            parts = r.split()
            self.firmware = parts[1].lstrip("v") if len(parts) > 1 else "?"
            self.max_ms = int(_parse_fields(r).get("max_ms", self.max_ms))
            # 连接后先确保挡片复位
            self._write("RETRACT")
            self._wait_for({"RETRACT"}, 1.0)
        return self.firmware

    def close(self) -> None:
        with self._lock:
            if self._ser is None:
                return
            try:
                self._write("RETRACT")
                self._wait_for({"RETRACT"}, 0.8)
            except Exception:                                     # noqa: BLE001
                pass
            self._close_locked()

    def _close_locked(self) -> None:
        ser, self._ser = self._ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:                                     # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # 收发
    # ------------------------------------------------------------------
    def _write(self, text: str) -> None:
        ser = self._ser
        if ser is None:
            raise SolenoidError("串口未打开")
        ser.write((text + "\n").encode("ascii"))
        ser.flush()

    def _read_line(self, timeout: float = 0.5) -> str | None:
        ser = self._ser
        if ser is None:
            return None
        deadline = time.perf_counter() + timeout
        buf = ""
        while time.perf_counter() < deadline:
            chunk = ser.readline()
            if not chunk:
                continue
            buf += chunk.decode("utf-8", "replace")
            if not buf.endswith("\n"):
                continue
            raw = buf.strip()
            buf = ""
            if not raw:
                continue
            return raw
        return None

    def _wait_for(self, kinds: set[str], timeout: float) -> str | None:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            raw = self._read_line(timeout=max(0.02, deadline - time.perf_counter()))
            if raw is None:
                continue
            if raw.split()[0] in kinds:
                return raw
        return None

    # ------------------------------------------------------------------
    # 业务命令
    # ------------------------------------------------------------------
    def state(self) -> SolenoidState:
        with self._lock:
            if self._ser is None:
                return SolenoidState(ok=False, reason="未连接")
            try:
                self._write("STATE")
                raw = self._wait_for({"STATE"}, 1.5)
            except Exception as exc:                              # noqa: BLE001
                return SolenoidState(ok=False, reason=str(exc))
            if raw is None:
                return SolenoidState(ok=False, reason="STATE 无回复")
            f = _parse_fields(raw)
            return SolenoidState(
                ok=True, raw=raw, firmware=self.firmware,
                max_ms=int(f.get("max_ms", self.max_ms)),
                relay_on=f.get("relay", "OFF") == "ON",
                mode=f.get("mode", "IDLE"),
                count=int(f.get("count", 0)),
            )

    def train(self, n: int, on_ms: int, off_ms: int) -> str:
        """发送 TRAIN 命令，返回 ACK 原文（或抛 SolenoidError）。"""
        n, on_ms, off_ms = int(n), int(on_ms), int(off_ms)
        if not 1 <= n <= 255:
            raise ValueError("脉冲数必须在 1..255")
        if on_ms < 1 or on_ms > self.max_ms:
            raise ValueError(f"通电时长必须在 1..{self.max_ms} ms")
        if off_ms < 0:
            raise ValueError("周期不能小于通电时长")
        with self._lock:
            if self._ser is None:
                raise SolenoidError("未连接")
            self._write(f"TRAIN {n} {on_ms} {off_ms}")
            raw = self._wait_for({"ACK", "ERR"}, 1.5)
            if raw is None:
                raise SolenoidError("TRAIN 无回复")
            if raw.startswith("ERR"):
                raise SolenoidError(f"板子拒绝：{raw}")
            return raw

    def stop(self) -> str:
        with self._lock:
            if self._ser is None:
                raise SolenoidError("未连接")
            self._write("RETRACT")
            raw = self._wait_for({"RETRACT", "ERR"}, 1.5)
            if raw is None:
                raise SolenoidError("RETRACT 无回复")
            return raw

    def read_event(self, timeout: float = 0.1) -> str | None:
        """读板子主动发来的一行（TRAIN 期间 DONE PULSE / DONE TRAIN / ABORT）。"""
        with self._lock:
            return self._read_line(timeout=timeout)
