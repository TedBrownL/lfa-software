"""串口通信看门狗 —— 端口失效时立刻发现、保留数据、自动重连。

**它不能防止端口失效。** 这一层解决的是"失效之后怎么把损失降到最小"：

  1. **早发现**：后台定期 PING，端口一死就报警，而不是等下一次下命令
     才发现（那时可能已经过了几十秒，实验窗口早就错过了）；
  2. **不丢数据**：失效瞬间把已知的最后状态、失效时刻、已记录动作落盘，
     事后能判断这次实验数据从哪一刻开始不可信；
  3. **自动重连**：端口恢复后重开连接，并把中断区间记下来，
     而不是静默地接上让曲线看起来连续；
  4. **审计**：每次失效记下错误码与发生时刻，攒够样本可以判断
     到底是"动作时死"还是"空闲时死"。

为什么不在这里调 pnputil 复位设备：它需要管理员权限，且"端口已 error 31
时能否救回来"尚未验证（见 tools/soft_reset_test.py）。留了 hook，
等真机验证过再启用，避免在没证据的情况下依赖它。

用法::

    from watchdog import SerialWatchdog

    wd = SerialWatchdog(port="COM9", on_event=lambda e: print(e.describe()))
    wd.start()              # 后台线程开始巡检
    ...
    if not wd.healthy:
        print("端口已失效：", wd.last_error)
    wd.stop()
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # pragma: no cover - 环境缺失时给出明确提示
    raise SystemExit("缺少 pyserial，请用 D:/MINICONDA/envs/casimir/python.exe 运行")


EventKind = Literal["open_ok", "open_fail", "lost", "recovered", "checksum_mismatch"]


@dataclass
class Event:
    """看门狗观察到的一次状态变化。"""

    kind: EventKind
    at: float                   # time.perf_counter()
    wall: str                   # 人类可读的墙钟时间
    detail: str = ""
    error_code: int | None = None

    def describe(self) -> str:
        tag = {
            "open_ok": "已连接",
            "open_fail": "连接失败",
            "lost": "**端口失效**",
            "recovered": "已恢复",
            "checksum_mismatch": "回复异常",
        }.get(self.kind, self.kind)
        tail = f" ({self.detail})" if self.detail else ""
        return f"[{self.wall}] {tag}{tail}"


def _wall() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"


def _error_code(exc: Exception) -> int | None:
    """从 pyserial / OSError 里掏出 Windows 错误码，便于分类。"""
    for arg in getattr(exc, "args", ()):
        if isinstance(arg, int):
            return arg
    # pyserial 常把原始异常塞在 args[1] 或 __cause__
    for cand in (getattr(exc, "args", (None, None))[1] if len(getattr(exc, "args", ())) > 1 else None,
                 getattr(exc, "__cause__", None)):
        if isinstance(cand, OSError) and cand.winerror:
            return cand.winerror
    return None


@dataclass
class WatchdogStats:
    checks: int = 0
    failures: int = 0
    losses: int = 0
    reconnects: int = 0
    max_latency_ms: float = 0.0
    last_latency_ms: float = 0.0
    history: list[Event] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "checks": self.checks,
            "failures": self.failures,
            "losses": self.losses,
            "reconnects": self.reconnects,
            "max_latency_ms": round(self.max_latency_ms, 3),
            "last_latency_ms": round(self.last_latency_ms, 3),
            "events": [
                {"kind": e.kind, "wall": e.wall, "detail": e.detail,
                 "error_code": e.error_code}
                for e in self.history
            ],
        }


class _Transaction:
    """``with wd.transaction():`` 的上下文管理器，独占串口期间让看门狗停手。"""

    __slots__ = ("_wd",)

    def __init__(self, wd: "SerialWatchdog"):
        self._wd = wd

    def __enter__(self):
        # 等正在进行的探活结束，避免在它读到一半时抢句柄
        self._wd._busy.set()
        return self._wd._ser

    def __exit__(self, *exc):
        self._wd._busy.clear()
        return False


class SerialWatchdog:
    """后台巡检一个串口，发现失效就报告并尝试恢复。

    参数
        port        端口名，如 "COM9"
        baud        波特率（与固件一致，115200）
        interval    巡检间隔（秒）。0.2 s 足够，开销可忽略
        probe       探活命令。默认 PING，固件须回应 PONG
        on_event    状态变化回调（在巡检线程里调用，别做重活）
        auto_reconnect  失效后是否自动重连
        audit_path  若给出，每次事件都追加写入该 jsonl 文件
    """

    def __init__(
        self,
        port: str = "COM9",
        baud: int = 115200,
        interval: float = 0.2,
        probe: str = "PING",
        reply_prefix: str = "PONG",
        on_event: Callable[[Event], None] | None = None,
        auto_reconnect: bool = True,
        audit_path: str | None = None,
    ):
        self.port = port
        self.baud = baud
        self.interval = interval
        self.probe = probe
        self.reply_prefix = reply_prefix
        self.on_event = on_event
        self.auto_reconnect = auto_reconnect
        self.audit_path = audit_path

        self.stats = WatchdogStats()
        self._ser: serial.Serial | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._healthy = False
        self._last_error: str = ""
        self._last_error_code: int | None = None
        self._lost_since: float | None = None
        # 业务层正在用串口时置位，看门狗暂停探活。
        # 共用一个句柄时两边都会消费对方的回包，必须让路。
        self._busy = threading.Event()

    # -- 状态 -------------------------------------------------------------

    @property
    def healthy(self) -> bool:
        return self._healthy

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def lost_since(self) -> float | None:
        """失效起点（perf_counter）。None 表示当前正常。"""
        return self._lost_since

    # -- 连接 -------------------------------------------------------------

    def open(self) -> bool:
        """打开端口并做一次握手。返回是否成功。"""
        try:
            self._ser = serial.Serial(self.port, self.baud, timeout=0.15)
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {str(exc)[-90:]}"
            self._emit(Event("open_fail", time.perf_counter(), _wall(),
                             self._last_error, _error_code(exc)))
            self._healthy = False
            return False

        # CH340 打开会让 UNO 复位，等固件起来
        time.sleep(1.6)
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass

        ok = self._probe_once(record=False)
        self._healthy = ok
        if ok:
            self._emit(Event("open_ok", time.perf_counter(), _wall(),
                             f"{self.port} 已连接并握手"))
        return ok

    def close(self) -> None:
        with self._lock:
            if self._ser and self._ser.is_open:
                try:
                    self._ser.write(b"RETRACT\n")
                    self._ser.flush()
                except Exception:
                    pass
                try:
                    self._ser.close()
                except Exception:
                    pass
            self._ser = None
        self._healthy = False

    # -- 巡检 -------------------------------------------------------------

    def _probe_once(self, record: bool = True) -> bool:
        """发一次探活命令，判断端口是否还能正常收发。

        这里刻意**只验 PING/PONG**，不去读温度或状态 —— 看门狗的职责是
        回答"链路通不通"，业务层的错误不该让它误判成硬件失效。
        """
        if not self._ser:
            return False
        t0 = time.perf_counter()
        try:
            self._ser.reset_input_buffer()
            self._ser.write((self.probe + "\n").encode("ascii"))
            self._ser.flush()
        except Exception as exc:
            self._last_error = f"写失败 {type(exc).__name__}: {str(exc)[-90:]}"
            self._last_error_code = _error_code(exc)
            if record:
                self.stats.failures += 1
            return False

        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            try:
                chunk = self._ser.readline()
            except Exception as exc:
                self._last_error = f"读失败 {type(exc).__name__}: {str(exc)[-90:]}"
                self._last_error_code = _error_code(exc)
                if record:
                    self.stats.failures += 1
                return False
            if chunk:
                line = chunk.decode("utf-8", "replace").strip()
                dt = (time.perf_counter() - t0) * 1000.0
                if record:
                    self.stats.checks += 1
                    self.stats.last_latency_ms = dt
                    self.stats.max_latency_ms = max(self.stats.max_latency_ms, dt)
                if line.startswith(self.reply_prefix):
                    return True
                # 收到了别的东西（比如 READY），不算失败，继续等
        self._last_error = "探活超时（1 s 内无 PONG）"
        self._last_error_code = None
        if record:
            self.stats.failures += 1
        return False

    def _emit(self, ev: Event) -> None:
        self.stats.history.append(ev)
        if self.audit_path:
            try:
                os.makedirs(os.path.dirname(self.audit_path) or ".", exist_ok=True)
                with open(self.audit_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(
                        {"kind": ev.kind, "wall": ev.wall, "detail": ev.detail,
                         "error_code": ev.error_code}, ensure_ascii=False) + "\n")
            except Exception:
                pass
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def _loop(self) -> None:
        """巡检主循环。

        整个循环必须兜住异常：这是后台线程，一旦因未捕获异常退出，
        看门狗会看起来"还在运行"而实际上已经死了 —— 那比没有看门狗更危险。
        """
        while not self._stop.is_set():
            try:
                self._loop_once()
            except Exception as exc:      # noqa: BLE001 - 后台线程必须自愈
                self._healthy = False
                self._last_error = f"看门狗内部异常 {type(exc).__name__}: {str(exc)[-80:]}"
                self._last_error_code = None
            self._stop.wait(self.interval)

    def _loop_once(self) -> None:
        # 业务层正在收发，让路。此时既不探活也不判定健康，
        # 因为"没收到 PONG"可能只是回包被业务层读走了，不是链路问题。
        if self._busy.is_set():
            return

        ok = self._probe_once()

        if ok and not self._healthy:
            # 从失效中恢复
            self._healthy = True
            down = (time.perf_counter() - self._lost_since) if self._lost_since else 0.0
            self._lost_since = None
            self.stats.reconnects += 1
            self._emit(Event("recovered", time.perf_counter(), _wall(),
                             f"中断 {down:.1f} s 后恢复"))

        elif not ok and self._healthy:
            self._healthy = False
            self._lost_since = time.perf_counter()
            self.stats.losses += 1
            self._emit(Event("lost", time.perf_counter(), _wall(),
                             self._last_error, self._last_error_code))

            if self.auto_reconnect:
                # 端口已经坏了，句柄必须丢掉，否则一直读到同一个错误
                with self._lock:
                    try:
                        if self._ser:
                            self._ser.close()
                    except Exception:
                        pass
                    self._ser = None
                time.sleep(1.0)
                if self.open():
                    self._healthy = True
                    down = (time.perf_counter() - self._lost_since)
                    self._lost_since = None
                    self.stats.reconnects += 1
                    self._emit(Event("recovered", time.perf_counter(), _wall(),
                                     f"重连成功，中断 {down:.1f} s"))

        elif not ok and not self._healthy:
            # 持续不通：每 4 s 试一次重连，别刷屏
            if self.auto_reconnect and self._ser is None:
                time.sleep(4.0)
                self.open()

    # -- 生命周期 ---------------------------------------------------------

    def start(self) -> bool:
        """连接并启后台巡检。返回初始连接是否成功（失败也会继续试）。"""
        ok = self.open()
        self._thread = threading.Thread(target=self._loop, name="serial-watchdog", daemon=True)
        self._thread.start()
        return ok

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.close()

    # -- 给业务层用 -------------------------------------------------------

    def serial(self) -> serial.Serial | None:
        """取当前连接给业务代码用。失效期间返回 None，避免在坏句柄上写。"""
        return self._ser if self._healthy else None

    def transaction(self):
        """业务层发命令期间用它包住，看门狗会自动让路。

        共用一个串口句柄时，两边的 ``readline`` 会互相抢走对方的回包 ——
        看门狗可能把业务的 ``DONE`` 读走，业务也可能把探活的 ``PONG``
        当成回复。这不是概率问题，是必然会发生。
        用 ``with wd.transaction():`` 把一段收发包起来即可。
        """
        return _Transaction(self)

    def mark_abnormal(self, detail: str) -> None:
        """业务层发现回复异常（非链路问题）时调用，只记审计不改健康状态。"""
        self._emit(Event("checksum_mismatch", time.perf_counter(), _wall(), detail))

    def dump_state(self, path: str) -> None:
        """把当前统计落盘，端口失效时保住证据。"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.stats.to_dict(), f, ensure_ascii=False, indent=2)
