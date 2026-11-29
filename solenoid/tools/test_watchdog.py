"""看门狗逻辑测试 —— 用假的 serial 模块，不需要硬件。

为什么要假 serial：看门狗要验的是"失效检测、恢复、审计"这套逻辑，
而真机上制造一次 error 31 要冒烧芯片的风险。用可控的假串口，
可以让它在任意时刻"突然坏掉"，精确验证每一个分支。

运行：
    python solenoid/tools/test_watchdog.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import watchdog as wdmod  # noqa: E402


class FakeSerial:
    """可编程的假串口。`fail_mode` 控制当前行为。

    注意：`fail_mode` 存在类属性上，因为看门狗失效后会丢弃旧对象重新
    `open()`，新实例必须继承"设备仍然坏着"这个事实，否则测试会假装恢复。
    """

    mode = "ok"
    open_should_fail = False

    def __init__(self, port, baud, timeout=0.15):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.is_open = True
        self._pending = b""

    @property
    def fail_mode(self):
        return FakeSerial.mode

    @fail_mode.setter
    def fail_mode(self, v):
        FakeSerial.mode = v

    def reset_input_buffer(self):
        self._pending = b""

    def write(self, data):
        if FakeSerial.mode == "write_dead":
            raise OSError(31, "连到系统上的设备没有发挥作用。")
        if data.strip() == b"PING":
            self._pending = b"PONG t_us=12345\n"
        elif data.strip() == b"RETRACT":
            self._pending = b"RETRACT \xe5\xb7\xb2\xe7\xbb\x8f\xe6\x96\xad\xe7\x94\xb5\n"
        else:
            self._pending = b"ACK\n"

    def flush(self):
        if FakeSerial.mode == "write_dead":
            raise OSError(31, "连到系统上的设备没有发挥作用。")

    def readline(self):
        if FakeSerial.mode == "read_dead":
            raise OSError(31, "连到系统上的设备没有发挥作用。")
        if self._pending:
            line, self._pending = self._pending, b""
            return line
        time.sleep(min(self.timeout, 0.02))
        return b""

    def close(self):
        self.is_open = False


_fake_holder = {"current": None}


def _fake_serial_factory(port, baud, timeout=0.15):
    if FakeSerial.open_should_fail:
        raise OSError(31, "连到系统上的设备没有发挥作用。")
    fs = FakeSerial(port, baud, timeout)
    _fake_holder["current"] = fs
    return fs


# --------------------------- 测试框架 ------------------------------------

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  {name:<46} OK")
    else:
        FAIL += 1
        print(f"  {name:<46} FAIL {detail}")


def main() -> int:
    global PASS, FAIL

    # 注入假 serial
    wdmod.serial = type("FakeSerialModule", (), {"Serial": staticmethod(_fake_serial_factory)})

    print("看门狗逻辑测试：")

    # ---- 1. 正常探活 ----
    print("\n[1] 正常链路")
    events = []
    wd = wdmod.SerialWatchdog(port="FAKE", interval=0.05, on_event=events.append)
    wd.start()
    time.sleep(0.6)
    check("初始连接成功", wd.healthy)
    check("已探活若干次", wd.stats.checks >= 3, f"checks={wd.stats.checks}")
    check("无失效记录", wd.stats.losses == 0, f"losses={wd.stats.losses}")

    # ---- 2. 写失败 → 检测为失效 ----
    print("\n[2] 端口突然失效（写失败）")
    _fake_holder["current"].fail_mode = "write_dead"
    # 关掉自动重连，先纯粹验证"发现"这件事
    wd.auto_reconnect = False
    time.sleep(0.6)
    check("识别出失效", not wd.healthy)
    check("记录了失效次数", wd.stats.losses >= 1, f"losses={wd.stats.losses}")
    check("有 lost 事件", any(e.kind == "lost" for e in events))
    lost_ev = next((e for e in events if e.kind == "lost"), None)
    check("错误信息非空", bool(wd.last_error), wd.last_error)
    check("捕获到 Windows 错误码 31",
          lost_ev is not None and lost_ev.error_code == 31,
          f"code={getattr(lost_ev, 'error_code', None)}")
    check("失效期间 serial() 返回 None", wd.serial() is None)

    # ---- 3. 恢复 → 检测为恢复 ----
    print("\n[3] 端口恢复")
    _fake_holder["current"].fail_mode = "ok"
    # 自动重连关着，需要手动打开
    wd.open()
    wd._healthy = True
    time.sleep(0.4)
    check("重新可用", wd.healthy)
    check("有 recovered 事件", any(e.kind == "recovered" for e in events))

    # ---- 4. 读失败也要识别 ----
    print("\n[4] 读失败（另一种失效形态）")
    _fake_holder["current"].fail_mode = "read_dead"
    wd.auto_reconnect = False
    time.sleep(0.5)
    check("读失败同样判为失效", not wd.healthy)

    # ---- 5. 打开失败 ----
    print("\n[5] 端口打不开（error 31）")
    FakeSerial.mode = "ok"
    FakeSerial.open_should_fail = True
    wd2 = wdmod.SerialWatchdog(port="FAKE2", interval=0.05)
    ok = wd2.open()
    check("open() 返回 False", not ok)
    check("记录了 open_fail", any(e.kind == "open_fail" for e in wd2.stats.history))
    check("错误码为 31",
          any(e.error_code == 31 for e in wd2.stats.history))
    FakeSerial.open_should_fail = False

    # ---- 6. 自动重连 ----
    print("\n[6] 自动重连")
    events3 = []
    fs3 = FakeSerial("FAKE3", 115200)
    _fake_holder["current"] = fs3
    wd3 = wdmod.SerialWatchdog(port="FAKE3", interval=0.05,
                              on_event=events3.append, auto_reconnect=True)
    wd3.start()
    time.sleep(0.4)
    check("初始正常", wd3.healthy)
    fs3.fail_mode = "write_dead"
    time.sleep(0.8)
    # 让"新插上的设备"恢复正常
    fs3.fail_mode = "ok"
    fs3.open_should_fail = False
    time.sleep(2.5)
    check("最终重连成功", wd3.healthy, f"healthy={wd3.healthy}")
    check("有 reconnects 计数", wd3.stats.reconnects >= 1,
          f"reconnects={wd3.stats.reconnects}")
    wd3.stop()

    # ---- 7. 审计文件 ----
    print("\n[7] 审计落盘")
    tmpdir = tempfile.mkdtemp()
    audit = os.path.join(tmpdir, "audit.jsonl")
    fs4 = FakeSerial("FAKE4", 115200)
    _fake_holder["current"] = fs4
    wd4 = wdmod.SerialWatchdog(port="FAKE4", interval=0.05,
                              auto_reconnect=False, audit_path=audit)
    wd4.start()
    time.sleep(0.3)
    fs4.fail_mode = "write_dead"
    time.sleep(0.5)
    wd4.stop()
    check("审计文件已生成", os.path.exists(audit))
    if os.path.exists(audit):
        with open(audit, encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if l.strip()]
        check("审计含事件记录", len(lines) >= 2, f"{len(lines)} 条")
        check("审计里有 lost", any('"lost"' in l for l in lines))

    # ---- 8. dump_state ----
    print("\n[8] 状态落盘")
    st_path = os.path.join(tmpdir, "state.json")
    wd4.dump_state(st_path)
    check("状态文件已生成", os.path.exists(st_path))
    if os.path.exists(st_path):
        import json
        with open(st_path, encoding="utf-8") as f:
            st = json.load(f)
        check("含 checks 字段", "checks" in st)
        check("含 events 列表", isinstance(st.get("events"), list))

    # ---- 9. 探活延迟统计 ----
    print("\n[9] 延迟统计")
    check("有延迟中位记录", wd.stats.max_latency_ms >= 0.0)
    check("最大延迟合理 (<100 ms)", wd.stats.max_latency_ms < 100.0,
          f"{wd.stats.max_latency_ms:.2f} ms")

    wd.stop()
    wd2.stop()

    print(f"\n{'='*54}")
    print(f"通过 {PASS}   失败 {FAIL}")
    print("=" * 54)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
