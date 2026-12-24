"""加热片串口链路：UNO（D9 PWM）→ MOSFET 模块 → 圆形加热片。

协议沿用 solenoid_firmware v1.1：
  HEAT <0..100>    设置 D9 PWM 占空比（百分比），同时刷新心跳
  HEATOFF          立即关断
  STATE            查询当前 heat / heat_pwm / heat_timeout_ms
  ID / PING        握手与探活
  CFG HEATTIMEOUT <ms>  改心跳超时（500..60000 ms，默认 5000）

安全约定
--------
1. 固件每收到一次 HEAT 才刷新心跳；超过 heat_timeout_ms 没再收到就自动
   关断并回 ``HEATOFF TIMEOUT``。界面必须周期重发 HEAT（默认 1 s）。
2. 打开串口时 CH340 会让 UNO 复位约 1.6 s；握手前先等它稳定。
3. 所有收发都在同一把锁里完成，避免心跳线程与用户点击抢回包。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

DEFAULT_BAUD = 115200
DEFAULT_TIMEOUT_MS = 5000
CH340_VID = 0x1A86


class HeaterError(RuntimeError):
    """链路层失败：打不开、握手不对、板子拒绝命令。"""


@dataclass
class HeaterState:
    ok: bool = False
    reason: str = ""
    firmware: str = ""
    heat_pin: int = 9
    heat_pct: int = 0
    heat_pwm: int = 0
    heat_timeout_ms: int = DEFAULT_TIMEOUT_MS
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


class HeaterLink:
    """到加热片控制固件的串口连接（同步、线程安全）。"""

    def __init__(self, port: str = "COM9", baud: int = DEFAULT_BAUD):
        self.port = port
        self.baud = baud
        self._ser = None
        self._lock = threading.RLock()
        self.firmware = ""
        self.heat_pin = 9
        self.heat_timeout_ms = DEFAULT_TIMEOUT_MS
        self.heat_pct = 0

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
                ser = serial.Serial(self.port, self.baud, timeout=0.25)
            except serial.SerialException as exc:
                raise HeaterError(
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
                raise HeaterError(
                    f"{self.port} 没有回应加热片固件（ID）。"
                    "请确认已烧写 solenoid_firmware v1.1，波特率 115200。")
            f = _parse_fields(r)
            self.firmware = r.split()[1].lstrip("v") if len(r.split()) > 1 else "?"
            self.heat_pin = int(f.get("heat_pin", self.heat_pin))
            self.heat_timeout_ms = int(f.get("heat_timeout_ms",
                                            self.heat_timeout_ms))
            # 连接后先确保关断，避免上一次会话残留。
            # HEATOFF 会回两行（HEATOFF CMD 和 OK heat=0 …），必须等到 OK，
            # 否则残留的 OK heat=0 会被下一次 set_heat 误读成 0%。
            self._write("HEATOFF")
            self._wait_for({"OK"}, 1.5)
            self.heat_pct = 0
        return self.firmware

    def close(self) -> None:
        with self._lock:
            if self._ser is None:
                return
            try:
                self._write("HEATOFF")
                self._wait_for({"OK"}, 0.8)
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
            raise HeaterError("串口未打开")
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
            kind = raw.split()[0]
            if kind in kinds:
                return raw
        return None

    # ------------------------------------------------------------------
    # 业务命令
    # ------------------------------------------------------------------
    def state(self) -> HeaterState:
        with self._lock:
            if self._ser is None:
                return HeaterState(ok=False, reason="未连接")
            try:
                self._write("STATE")
                raw = self._wait_for({"STATE"}, 1.5)
            except Exception as exc:                              # noqa: BLE001
                return HeaterState(ok=False, reason=str(exc))
            if raw is None:
                return HeaterState(ok=False, reason="STATE 无回复")
            f = _parse_fields(raw)
            st = HeaterState(
                ok=True, raw=raw,
                firmware=self.firmware,
                heat_pin=self.heat_pin,
                heat_pct=int(f.get("heat", 0)),
                heat_pwm=int(f.get("heat_pwm", 0)),
                heat_timeout_ms=int(f.get("heat_timeout_ms",
                                          self.heat_timeout_ms)),
            )
            self.heat_pct = st.heat_pct
            return st

    def set_heat(self, pct: int) -> HeaterState:
        """设置占空比 0..100，并刷新心跳。"""
        pct = int(pct)
        if pct < 0 or pct > 100:
            raise ValueError("加热百分比必须在 0..100")
        with self._lock:
            if self._ser is None:
                raise HeaterError("未连接")
            self._write(f"HEAT {pct}")
            raw = self._wait_for({"OK", "ERR"}, 1.5)
            if raw is None:
                raise HeaterError("HEAT 无回复")
            if raw.startswith("ERR"):
                raise HeaterError(f"板子拒绝：{raw}")
            f = _parse_fields(raw)
            self.heat_pct = int(f.get("heat", pct))
            return HeaterState(
                ok=True, raw=raw, firmware=self.firmware,
                heat_pin=self.heat_pin,
                heat_pct=self.heat_pct,
                heat_pwm=int(f.get("pwm", 0)),
                heat_timeout_ms=self.heat_timeout_ms)

    def off(self) -> HeaterState:
        with self._lock:
            if self._ser is None:
                raise HeaterError("未连接")
            self._write("HEATOFF")
            # 固件先回 HEATOFF CMD，再回 OK heat=0 …；必须等到 OK 才算结束，
            # 否则这条 OK heat=0 留着会被下一次 set_heat 当成自己的回复。
            raw = self._wait_for({"OK"}, 1.5)
            if raw is None:
                raise HeaterError("HEATOFF 无回复")
            self.heat_pct = 0
            return HeaterState(
                ok=True, raw=raw, firmware=self.firmware,
                heat_pin=self.heat_pin, heat_pct=0, heat_pwm=0,
                heat_timeout_ms=self.heat_timeout_ms)

    def set_timeout(self, ms: int) -> str:
        with self._lock:
            self._write(f"CFG HEATTIMEOUT {int(ms)}")
            raw = self._wait_for({"OK", "ERR"}, 1.5)
            if raw is None:
                raise HeaterError("CFG HEATTIMEOUT 无回复")
            if raw.startswith("ERR"):
                raise HeaterError(raw)
            self.heat_timeout_ms = int(ms)
            return raw
