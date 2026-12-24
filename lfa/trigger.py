"""激光触发通道：推拉电磁铁（UNO + 继电器）给出激光脉冲，同时确定时间零点。

为什么需要这一层
----------------
1064 nm 激光器是**连续**的，LFA 要的是脉冲。机械方案用挡片遮挡光路：
电磁铁通电把挡片拉开（光通过），断电由弹簧回位（挡光）。于是"什么时候出光"
由单片机的 GPIO 决定，而不是由上位机掐表。

时间零点怎么来的
----------------
固件在开始通电的那一刻记下自己的 ``micros()``，并把 ``t_us`` 随 ACK 回给电脑。
所以零点不是"按下按钮的时刻"（那个时刻到真正出光有 USB 延迟，实测 5 ms 量级），
而是**板子自己记下的通电时刻**，再由电脑算出它对应哪一刻的 PC 单调时钟：

    zero_perf_ns = board_us * 1000 + offset_ns
    offset_ns    = t_recv_ns - board_us * 1000 - rtt / 2      （空口校准）

其中 ``offset`` 用 PING 往返多次取中位数得到；假设上下行延迟对称，
残余误差约为 RTT 的一半抖动（本机 RTT ≈ 5.3 ms，抖动 < 0.3 ms）。
不确定度会随每次开火一起上报，写进实验配置。

与采集数据的对齐
----------------
采集进程记录的是 ``perf_counter_ns()``，与这里用的是同一个系统时间基
（Windows 上基于 QPC，全系统共用）。因此零点可以直接与温度样本相减，
得到"脉冲后第几秒"——包括零点**之前**已经采到的那段基线（负时间）。

线程模型
--------
开串口要等 CH340 复位（约 1.6 s），连发脉冲可能要几秒，都不能阻塞界面。
本模块所有耗时操作都在内部线程里跑，界面只做两件事：提交命令、轮询状态。
"""

from __future__ import annotations

import statistics
import threading
import time
from dataclasses import dataclass

NS = 1_000_000_000
US = 1_000
BOARD_WRAP_US = 1 << 32          # UNO micros() 是 uint32，约 71 分钟回绕一次

DEFAULT_BAUD = 115200
#: 固件默认的脉宽上限（ms），连上后会从 ID 回复里读到真实值
DEFAULT_MAX_ON_MS = 3000
#: 加热片心跳间隔（s）。固件默认 5 s 收不到 HEAT 就自动关断，
#: 这里留足余量；开火期间命令串行化会短暂占住串口，但单脉冲只有百毫秒量级。
HEAT_HEARTBEAT_S = 1.0
#: 固件默认的加热心跳超时（ms），连上后从 ID 回复里读到真实值
DEFAULT_HEAT_TIMEOUT_MS = 5000


class TriggerError(RuntimeError):
    """链路层面的失败（打不开、握手不对、板子拒绝命令）。"""


@dataclass
class FireResult:
    """一次触发（单脉冲或连发）的结果。"""

    ok: bool = False
    reason: str = ""
    zero_perf_ns: int = 0        # 时间零点：首个脉冲通电时刻（PC 单调时钟）
    board_us: int = 0            # 板载时间戳（原始值）
    on_ms: int = 0               # 单个脉冲的通电时长
    off_ms: int = 0              # 相邻脉冲之间的断电时长
    n_pulses: int = 0
    ack_rtt_ms: float = 0.0      # 命令发出 → ACK 收到
    offset_ms: float = 0.0       # 校准出的板子→PC 时基偏差
    uncertainty_ms: float = 0.0  # 零点估计的不确定度（RTT 抖动的一半）
    done_count: int = 0          # 收到的 DONE PULSE 个数
    done_ok: bool = False        # 是否收齐并正常结束
    detail: str = ""             # 给人看的补充说明


class SolenoidLink:
    """一条到电磁铁固件的串口链路（可在后台线程里干活）。

    界面侧的用法::

        link = SolenoidLink()
        link.open_async("COM9")
        # …轮询 link.snapshot() 直到 state 变为 "ready"
        link.fire_async(on_ms=100, n_pulses=1, off_ms=0)
        # …轮询 link.snapshot()，用 result_seq 判断有没有新结果
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.port = ""
        self.firmware = ""
        self.max_ms = DEFAULT_MAX_ON_MS
        self.rtt_ms = 0.0
        self.offset_ms = 0.0
        self.uncertainty_ms = 0.0

        self.state = "disconnected"      # disconnected/connecting/ready/error
        self.message = "未连接"

        self._ser = None
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        # 串口命令的事务锁：开火（写命令→等 ACK→等 DONE）与加热心跳
        # 共用一条串口，必须整段串行化，否则一方的 _wait_for 会吞掉
        # 另一方的回包（ACK/DONE 被当成"不相干的行"丢掉）。
        self._io_lock = threading.RLock()

        # ---- 加热片（同一块 UNO 的 D9 PWM）----
        self.heat_timeout_ms = DEFAULT_HEAT_TIMEOUT_MS
        self.heat_error = ""
        self._heat_pct = 0            # 目标占空比（用户设定）
        self._heat_applied = 0        # 固件已确认的占空比
        self._heat_dirty = False      # 有未经固件确认的变更
        self._heat_last_sent = 0.0
        self._heat_wake = threading.Event()
        self._heat_stop = threading.Event()
        self._heat_thread: threading.Thread | None = None

        # 板载 micros() 回绕处理：记一对 (原始读数, 展开后的绝对 µs)
        self._ref_raw: int | None = None
        self._ref_abs: int = 0
        self._offset_ns = 0

        self.last_result = FireResult()
        self.result_seq = 0              # 每产生一个新结果 +1，界面据此判断"新的"
        #: connecting 的起始时刻，用于超时兜底（见 :meth:`stuck_seconds`）
        self._connecting_since = 0.0
        #: 开火序号。界面在 fire_async 后只认"这一次"的结果，
        #: 后台线程开工前的 last_result 属于上一轮，不能当成本次结论。
        self._fire_token = 0
        self._fire_token_done = 0
        self.busy = False
        self._busy_kind = ""

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self.state == "ready" and not self.busy

    @property
    def stuck_seconds(self) -> float:
        """connecting 已经持续了多少秒（不在 connecting 时为 0）。

        界面上用它做兜底提示：正常情况下连接 <5 s（打开 20 ms + 板子复位
        1.6 s + 7 次 PING 校准 ~0.1 s）。超过 15 s 还没结果，说明后台线程
        已经卡死，与其让用户瞪着「正在打开」不如明说。
        """
        if self.state != "connecting" or not self._connecting_since:
            return 0.0
        return time.perf_counter() - self._connecting_since

    def snapshot(self) -> dict:
        """给界面用的状态快照（只读，不加锁做复杂计算）。"""
        return {
            "state": self.state,
            "message": self.message,
            "port": self.port,
            "firmware": self.firmware,
            "rtt_ms": self.rtt_ms,
            "offset_ms": self.offset_ms,
            "uncertainty_ms": self.uncertainty_ms,
            "busy": self.busy,
            "busy_kind": self._busy_kind,
            "result_seq": self.result_seq,
            "heat_pct": self._heat_pct,
            "heat_applied": self._heat_applied,
            "heat_error": self.heat_error,
            "heat_timeout_ms": self.heat_timeout_ms,
        }

    # ------------------------------------------------------------------
    # 后台任务调度
    # ------------------------------------------------------------------
    def _spawn(self, kind: str, fn, *args) -> bool:
        with self._lock:
            if self.busy:
                return False
            self.busy = True
            self._busy_kind = kind
        self._thread = threading.Thread(target=self._run, args=(fn, args),
                                        daemon=True, name=f"lfa-trig-{kind}")
        self._thread.start()
        return True

    def _run(self, fn, args) -> None:
        try:
            fn(*args)
        except Exception as exc:                                  # noqa: BLE001
            # 线程里的异常必须落到状态上，否则界面会永远停在"忙"
            self.state = "error"
            # TriggerError 的文本本身就是给人看的说明，不前缀类名
            self.message = (str(exc) if isinstance(exc, TriggerError)
                            else f"{type(exc).__name__}: {exc}")
            if self._busy_kind == "fire":
                # 异常也必须让"本次开火"有个结论，否则界面永远等不到结果
                self._finish_fire(FireResult(ok=False, reason=self.message),
                                  getattr(self, "_fire_token", 0))
        finally:
            with self._lock:
                self.busy = False
                self._busy_kind = ""

    # ------------------------------------------------------------------
    # 连接
    # ------------------------------------------------------------------
    def open_async(self, port: str) -> bool:
        if self.state == "ready":
            return False
        if self.busy:
            # 不能先置 connecting 再 spawn：spawn 失败（正忙）时没有线程
            # 会把状态推进下去，界面就会永久停在「正在打开 COMx …」，
            # 按钮也一直是灰的——这是一条真实的死路，必须提前挡住。
            self.message = "上一条命令还在执行，请稍候再连接"
            return False
        self.state = "connecting"
        self.message = f"正在打开 {port} …"
        self._connecting_since = time.perf_counter()
        if not self._spawn("open", self._do_open, port):
            self.state = "error"
            self.message = "连接任务未能启动（链路忙）"
            return False
        return True

    def _do_open(self, port: str) -> None:
        import serial

        # CH340 打开口会让 UNO 复位，固件启动约 1.6 s 后才打 READY
        try:
            ser = serial.Serial(port, DEFAULT_BAUD, timeout=0.3)
        except serial.SerialException as exc:
            raise TriggerError(self._explain(exc, port)) from exc

        with self._lock:
            self._ser = ser
            self.port = port
            self._ref_raw = None
        ser.reset_input_buffer()
        time.sleep(1.6)
        ser.reset_input_buffer()

        fw = self._handshake()
        self.rtt_ms, self.offset_ms, self.uncertainty_ms = self._calibrate(n=7)
        with self._lock:
            self.firmware = fw
            self.state = "ready"
            self.message = f"已连接 {port}（固件 v{fw}，RTT {self.rtt_ms:.1f} ms）"
        self._start_heat_loop()

    def _handshake(self) -> str:
        """确认对面是电磁铁固件，并读回脉宽上限。"""
        self._write("ID")
        r = self._wait_for({"SOLENOID"}, 2.0) or self._wait_for({"SOLENOID"}, 2.0)
        if r is None:
            self._write("PING")
            if self._wait_for({"PONG"}, 1.5) is None:
                raise TriggerError(
                    f"{self.port} 有响应但不是电磁铁固件。\n"
                    "请确认已烧写 solenoid_firmware.ino，波特率 115200。")
            raise TriggerError(f"{self.port} 是电磁铁固件但没有 ID 回复，"
                               "可能是旧版本固件，请重新烧写。")
        self.max_ms = r.get_int("max_ms", DEFAULT_MAX_ON_MS)
        self.heat_timeout_ms = r.get_int("heat_timeout_ms",
                                         DEFAULT_HEAT_TIMEOUT_MS)
        raw = r.raw
        i = raw.find("v")
        j = i + 1
        while j < len(raw) and (raw[j].isdigit() or raw[j] == "."):
            j += 1
        return raw[i + 1:j] if i >= 0 and j > i + 1 else "?"

    def _calibrate(self, n: int = 7) -> tuple[float, float, float]:
        """用 PING 往返测出板载时钟与 PC 单调时钟的偏差。

        返回值：``(rtt_ms, offset_ms, uncertainty_ms)``。
        offset = PC 时刻 − 板载时刻 − RTT/2，假设上下行对称。
        不确定度取各次 offset 的 MAD 折算（对称性假设带来的系统误差不在内，
        但本机实测重复性好于 0.3 ms）。
        """
        offs, rtts = [], []
        for _ in range(max(3, n)):
            t0 = time.perf_counter_ns()
            self._write("PING")
            r = self._wait_for({"PONG"}, 1.0)
            t1 = time.perf_counter_ns()
            if r is None:
                continue
            board_ns = self._to_abs_us(r.get_int("t_us")) * US
            rtt = t1 - t0
            offs.append(t1 - board_ns - rtt // 2)
            rtts.append(rtt)
        if not offs:
            raise TriggerError("校准失败：PING 没有回音")
        off = int(statistics.median(offs))
        with self._lock:
            self._offset_ns = off
        rtt_ms = statistics.median(rtts) / 1e6
        spread = statistics.median([abs(o - off) for o in offs]) / 1e6
        return rtt_ms, off / 1e6, max(spread, 0.05)

    def close(self) -> None:
        ser = self._ser
        self._heat_stop.set()
        self._heat_wake.set()
        self._heat_dirty = False
        self._heat_pct = 0
        self._heat_applied = 0
        th = self._heat_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)
        with self._lock:
            self._ser = None
            self.state = "disconnected"
            self.message = "未连接"
            # 如果后台线程卡在"打开/握手"里永远不返回，busy 会一直是 True，
            # 之后任何重连都会被 _spawn 挡掉。这里主动清掉，让用户点
            # 「重试连接」真的能再试一次（那条僵尸线程已无法回收，
            # 但它持有的旧句柄已被本方法关闭，不会再碰新连接）。
            self.busy = False
            self._busy_kind = ""
        self._connecting_since = 0.0
        if ser is not None:
            try:
                ser.write(b"RETRACT\n")
                ser.flush()
                time.sleep(0.02)
            except Exception:                                     # noqa: BLE001
                pass
            try:
                ser.close()
            except Exception:                                     # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # 触发
    # ------------------------------------------------------------------
    def fire_async(self, on_ms: int, n_pulses: int = 1,
                   off_ms: int = 0) -> bool:
        if self.state != "ready" or self._ser is None:
            with self._lock:
                self.last_result = FireResult(
                    ok=False, reason="激光触发链路未连接，无法施加脉冲")
                self.result_seq += 1
            return False
        with self._lock:
            # 关键：把上一次的结果显式标成"陈旧"。后台线程真正开工前
            # last_result 仍指向上一轮（甚至初始的空结果），界面只看
            # result_seq 就会把旧结果当成本次开火的结论——那样每次实验
            # 都会在开火瞬间被判成"脉冲未施加"。
            self._fire_token = self._fire_token + 1
            self._fire_token_done = -1
            token = self._fire_token
        return self._spawn("fire", self._do_fire, int(on_ms),
                           int(n_pulses), int(off_ms), token)

    @property
    def fire_pending(self) -> bool:
        """是否有一次开火还没出结果（界面据此决定"等"还是"读结论"）。"""
        with self._lock:
            return self._fire_token != self._fire_token_done

    @property
    def fire_token(self) -> int:
        with self._lock:
            return self._fire_token

    def _finish_fire(self, res: FireResult, token: int = 0) -> None:
        with self._lock:
            self.last_result = res
            if token:
                self._fire_token_done = token
            self.result_seq += 1
        if not res.ok:
            self.message = res.reason

    def _do_fire(self, on_ms: int, n_pulses: int, off_ms: int,
                 token: int = 0) -> None:
        # 整个"写命令 → 等 ACK → 等 DONE"是一个事务，期间不允许加热心跳
        # 插进来抢回包。
        with self._io_lock:
            self._do_fire_locked(on_ms, n_pulses, off_ms, token)

    def _do_fire_locked(self, on_ms: int, n_pulses: int, off_ms: int,
                        token: int = 0) -> None:
        if on_ms < 1:
            on_ms = 1
        if on_ms > self.max_ms:
            self._finish_fire(token=token, res=FireResult(
                ok=False, on_ms=on_ms, n_pulses=n_pulses, off_ms=off_ms,
                reason=f"脉宽 {on_ms} ms 超过固件上限 {self.max_ms} ms，未施加脉冲"))
            return

        if n_pulses <= 1:
            cmd = f"PULL {on_ms}"
        else:
            if n_pulses > 255:
                self._finish_fire(token=token, res=FireResult(
                    ok=False, reason="脉冲数超过 255，固件不支持"))
                return
            cmd = f"TRAIN {n_pulses} {on_ms} {off_ms}"

        t_send = time.perf_counter_ns()
        self._write(cmd)
        ack = self._wait_for({"ACK", "ERR"}, 1.5)
        t_ack = time.perf_counter_ns()
        if ack is None:
            self._finish_fire(token=token, res=FireResult(
                ok=False, on_ms=on_ms, n_pulses=n_pulses, off_ms=off_ms,
                reason="命令发出后没有 ACK：板子可能已掉线（USB 失效）"))
            return
        if ack.kind == "ERR":
            self._finish_fire(token=token, res=FireResult(
                ok=False, on_ms=on_ms, n_pulses=n_pulses, off_ms=off_ms,
                reason=f"板子拒绝了命令：{ack.raw}"))
            return

        # ---- 时间零点：板子自己记的通电时刻 ----
        raw_us = ack.get_int("t_us")
        board_abs_us = self._to_abs_us(raw_us)
        with self._lock:
            offset_ns = self._offset_ns
        zero_ns = board_abs_us * US + offset_ns

        # ---- 等动作结束（确认脉宽真的执行了） ----
        total_s = n_pulses * (on_ms + off_ms) / 1000.0
        deadline = time.perf_counter() + total_s + 2.5
        done = 0
        done_ok = n_pulses == 1          # PULL 没有 DONE TRAIN，靠 DONE PULSE 计
        detail = ""
        while time.perf_counter() < deadline:
            r = self._read_line(timeout=0.4)
            if r is None:
                continue
            if r.kind == "DONE" and "idx" in r.fields:
                done += 1
                if n_pulses > 1 and done >= n_pulses:
                    done_ok = True
                if n_pulses == 1 and done >= 1:
                    # 单脉冲收齐即可结束，原来要空等到 deadline（约 2.7 s），
                    # 既拖慢界面也会挡住加热心跳
                    break
            elif r.kind == "DONE" and r.raw.endswith("DONE TRAIN"):
                # "DONE TRAIN" 没有 key=value 字段，只能按整行判断
                done_ok = True
                break
            elif r.kind in {"ABORT", "ERR"}:
                detail = r.raw
                break

        if done == 0 and n_pulses == 1:
            done_ok = False
        res = FireResult(
            ok=True,
            zero_perf_ns=int(zero_ns),
            board_us=int(raw_us),
            on_ms=on_ms, off_ms=off_ms, n_pulses=n_pulses,
            ack_rtt_ms=(t_ack - t_send) / 1e6,
            offset_ms=offset_ns / 1e6,
            uncertainty_ms=self.uncertainty_ms,
            done_count=done,
            done_ok=done_ok,
            detail=detail or (f"{done}/{n_pulses} 个脉冲已执行"
                              if done else ""),
        )
        if not done_ok:
            res.reason = ("脉冲已发出，但没有收到完整的结束回报："
                          f"{done}/{n_pulses}（{detail or '超时'}）")
        self._finish_fire(res, token)

    # ------------------------------------------------------------------
    # 加热片（D9 PWM，与电磁铁共用这块 UNO）
    # ------------------------------------------------------------------
    @property
    def heat_pct(self) -> int:
        return self._heat_pct

    def _start_heat_loop(self) -> None:
        if self._heat_thread is not None and self._heat_thread.is_alive():
            return
        self._heat_stop.clear()
        self._heat_thread = threading.Thread(
            target=self._heat_loop, daemon=True, name="lfa-heat")
        self._heat_thread.start()

    def set_heat_async(self, pct: int) -> bool:
        """设置加热片占空比 0..100（异步，由后台心跳线程下发并周期刷新）。"""
        pct = int(pct)
        if pct < 0 or pct > 100:
            raise ValueError("加热百分比必须在 0..100")
        with self._lock:
            if self.state != "ready" or self._ser is None:
                return False
            self._heat_pct = pct
            self._heat_dirty = True
            self.heat_error = ""
        self._heat_wake.set()
        return True

    def heat_off_async(self) -> bool:
        """立即关断加热片（异步）。"""
        return self.set_heat_async(0)

    def _heat_loop(self) -> None:
        """后台线程：变更立即下发；占空比 >0 时每 HEAT_HEARTBEAT_S 重发一次。

        固件超过 heat_timeout_ms（默认 5000 ms）没收到 HEAT 会自动关断，
        所以心跳必须持续跑（实验进行中也一样——加热片正是用来维持环境温度的）。
        """
        while not self._heat_stop.is_set():
            with self._lock:
                pct = self._heat_pct
                now = time.perf_counter()
                need = self._heat_dirty or (
                    pct > 0 and now - self._heat_last_sent >= HEAT_HEARTBEAT_S)
            if not need:
                self._heat_wake.wait(0.1)
                self._heat_wake.clear()
                continue
            if self.state != "ready" or self._ser is None:
                self._heat_wake.wait(0.2)
                self._heat_wake.clear()
                continue
            try:
                with self._io_lock:
                    if (self._heat_stop.is_set() or self.state != "ready"
                            or self._ser is None):
                        continue
                    with self._lock:
                        pct = self._heat_pct
                        self._heat_dirty = False
                    if pct > 0:
                        self._write(f"HEAT {pct}")
                    else:
                        self._write("HEATOFF")
                    r = self._wait_for({"OK", "ERR"}, 1.2)
                    if r is None:
                        raise TriggerError("HEAT 无回复")
                    if r.kind == "ERR":
                        raise TriggerError(f"板子拒绝加热命令：{r.raw}")
                    with self._lock:
                        self._heat_applied = r.get_int("heat", pct)
                        self._heat_last_sent = time.perf_counter()
                        self.heat_error = ""
            except Exception as exc:                              # noqa: BLE001
                with self._lock:
                    self.heat_error = (str(exc) if isinstance(exc, TriggerError)
                                       else f"{type(exc).__name__}: {exc}")
                self._heat_wake.wait(0.3)
                self._heat_wake.clear()

    def submit_retract(self) -> None:
        """让挡片回到挡光位（弹簧回位，本身就是断电态）。"""
        if self._ser is None:
            return
        try:
            self._write("RETRACT")
        except Exception:                                         # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # 串口收发（只被后台线程调用）
    # ------------------------------------------------------------------
    def _explain(self, exc: Exception, port: str) -> str:
        msg = str(exc)
        lines = [f"打不开 {port}：{msg}", "",
                 "排查顺序：",
                 "  1. UNO 的 USB 线插好了吗（要数据线，不是充电线）？",
                 "  2. Arduino IDE 的串口监视器是不是还开着（会独占串口）？",
                 "  3. 设备管理器里端口号变了？点「刷新」重新选。"]
        if "31" in msg or "没有发挥作用" in msg:
            lines += ["",
                      "错误 31：驱动在、句柄能打开，但底层 USB 传输失败。",
                      "**拔掉 USB 重插**基本都能恢复。"]
        return "\n".join(lines)

    def _write(self, text: str) -> None:
        ser = self._ser
        if ser is None:
            raise TriggerError("串口未打开")
        ser.write((text + "\n").encode("ascii"))
        ser.flush()
        if self.verbose:
            print(f"  >> {text}")

    def _read_line(self, timeout: float = 0.5):
        """读一整行；**行尾未到就继续读**，绝不把半行当整行返回。

        为什么必须这样：``serial.readline()`` 返回的是"缓冲区里到换行为止
        的内容"，超时时给的是**半行**。早期实现直接把它交给解析器，结果
        ``DONE PULSE on_us=... idx=1`` 被 USB 分包成两截后，前半截变成
        ``kind='DONE PULSE on_us... off_u'``、后半截 ``s=1734567 ...``，
        于是"收到 DONE"永远判不成立。真机上表现为：脉冲明明执行了
        （温度有 1.09 °C 的峰），却报"未收到完整的结束回报"。
        实测该链路一次 write 的字符是逐段到达的，不能假设 readline 一次到位。
        """
        ser = self._ser
        if ser is None:
            return None
        deadline = time.perf_counter() + timeout
        buf = ""
        while time.perf_counter() < deadline:
            chunk = ser.readline()
            if not chunk:
                continue
            try:
                text = chunk.decode("utf-8", "replace")
            except Exception:                                     # noqa: BLE001
                continue
            buf += text
            # readline 只在遇到 \n 时算"完整行"；没有 \n 就是半行，接着读
            if not buf.endswith("\n"):
                continue
            raw = buf.strip()
            buf = ""
            if not raw:
                continue
            if self.verbose:
                print(f"  << {raw}")
            return _Reply.parse(raw)
        return None

    def _wait_for(self, kinds: set[str], timeout: float):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            r = self._read_line(timeout=max(0.02, deadline - time.perf_counter()))
            if r is not None and r.kind in kinds:
                return r
        return None

    # ------------------------------------------------------------------
    # 板载 micros() 回绕展开
    # ------------------------------------------------------------------
    def _to_abs_us(self, raw_us: int) -> int:
        """把 32 位（会回绕的）板载 µs 展开成单调递增的绝对 µs。"""
        with self._lock:
            if self._ref_raw is None:
                self._ref_raw = raw_us
                self._ref_abs = raw_us
                return raw_us
            delta = (raw_us - self._ref_raw) & (BOARD_WRAP_US - 1)
            if delta >= BOARD_WRAP_US // 2:
                # 向后跳了：板子重启过（micros 归零）或读数异常
                self._ref_raw = raw_us
                self._ref_abs = raw_us
                return raw_us
            self._ref_abs += delta
            self._ref_raw = raw_us
            return self._ref_abs


class _Reply:
    """板子的一行回复。"""

    __slots__ = ("raw", "kind", "fields")

    def __init__(self, raw: str, kind: str, fields: dict):
        self.raw = raw
        self.kind = kind
        self.fields = fields

    @classmethod
    def parse(cls, raw: str) -> "_Reply":
        parts = raw.split()
        kind = parts[0]
        fields: dict[str, str] = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                fields[k] = v
        return cls(raw=raw, kind=kind, fields=fields)

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(self.fields.get(key, default))
        except (TypeError, ValueError):
            return default
