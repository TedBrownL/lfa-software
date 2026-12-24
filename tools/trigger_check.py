"""激光触发链路的离线测试（不需要真机）。

用什么：``solenoid/tools/firmware_sim.py`` 是固件协议的 Python 复刻，
把 ``serial.Serial`` 换成它，:class:`lfa.trigger.SolenoidLink` 就走在与真机
完全相同的代码路径上（握手、校准、开火、解析、异常分支）。

验什么：
  1. 握手与时钟校准能给出合理的 RTT / 偏差；
  2. 单脉冲的零点由板载时间戳换算，落在"命令发出之后"的合理区间内；
  3. 连发（TRAIN）能收齐全部 DONE PULSE；
  4. 板子拒绝超上限的脉宽时，不静默、如实报错；
  5. 端口失效（写入即抛 error 31）时，状态变为 error 而不是卡在"忙"。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/trigger_check.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "solenoid", "tools"))

import serial                                                        # noqa: E402

import firmware_sim                                                  # noqa: E402
from lfa.trigger import SolenoidLink                                  # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


def wait_until(fn, timeout=5.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if fn():
            return True
        time.sleep(0.01)
    return False


def new_link() -> SolenoidLink:
    """用模拟器顶替真串口，返回一个已连上的链路。"""
    serial.Serial = firmware_sim.FakeSerial
    link = SolenoidLink()
    link.open_async("SIM")
    ok = wait_until(lambda: link.state in ("ready", "error"), timeout=10.0)
    if not ok:
        raise RuntimeError("连接超时")
    return link


def main() -> int:
    print("=" * 66)
    print("激光触发链路离线测试（固件模拟器）")
    print("=" * 66)

    print("\n[1] 连接与校准")
    link = new_link()
    check(link.state == "ready", "状态 ready", link.state + " " + link.message)
    sn = link.snapshot()
    check(0.0 < sn["rtt_ms"] < 50.0, "RTT 合理", f"{sn['rtt_ms']:.2f} ms")
    check(abs(sn["offset_ms"]) < 1e6, "时钟偏差被算出",
          f"{sn['offset_ms']:.1f} ms")
    check(sn["firmware"] == f"{firmware_sim.FW_MAJOR}.{firmware_sim.FW_MINOR}",
          "固件版本", sn["firmware"])
    check(link.max_ms == 3000, "读到脉宽上限", str(link.max_ms))

    print("\n[2] 单脉冲：零点来自板载时间戳")
    seq0 = link.result_seq
    t_cmd = time.perf_counter_ns()
    ok = link.fire_async(on_ms=60, n_pulses=1)
    check(ok, "fire_async 被接受")
    check(wait_until(lambda: link.result_seq > seq0, timeout=5.0), "产生了结果")
    r = link.last_result
    check(r.ok, "结果 ok", r.reason)
    check(r.n_pulses == 1 and r.on_ms == 60, "参数回显正确",
          f"{r.n_pulses}×{r.on_ms}ms")
    check(r.zero_perf_ns > t_cmd, "零点晚于命令发出时刻",
          f"{(r.zero_perf_ns - t_cmd) / 1e6:.2f} ms")
    check((r.zero_perf_ns - t_cmd) / 1e6 < 50.0, "零点偏差在 USB 延迟量级内",
          f"{(r.zero_perf_ns - t_cmd) / 1e6:.2f} ms")
    check(r.done_count == 1 and r.done_ok, "收到 DONE PULSE",
          f"done={r.done_count} ok={r.done_ok}")
    # 脉宽由板子自己计时，偏差应在固件循环粒度（亚毫秒）
    check(r.uncertainty_ms > 0, "不确定度已给出", f"±{r.uncertainty_ms:.2f} ms")

    print("\n[3] 连发：3 个脉冲")
    seq0 = link.result_seq
    link.fire_async(on_ms=40, n_pulses=3, off_ms=120)
    check(wait_until(lambda: link.result_seq > seq0, timeout=8.0), "产生了结果")
    r = link.last_result
    check(r.ok and r.n_pulses == 3, "3 个脉冲被接受", r.reason)
    check(r.done_count == 3, "收齐 3 个 DONE PULSE", f"done={r.done_count}")
    check(r.done_ok, "连发正常结束")

    print("\n[4] 超上限脉宽：必须如实拒绝，不能静默截断")
    seq0 = link.result_seq
    link.fire_async(on_ms=99999, n_pulses=1)
    check(wait_until(lambda: link.result_seq > seq0, timeout=3.0), "产生了结果")
    r = link.last_result
    check(not r.ok, "被拒绝", r.reason)
    check("超过固件上限" in r.reason, "拒绝理由明确", r.reason[:40])

    print("\n[5] 端口失效：状态必须变成 error，不能卡在忙")
    link2 = new_link()
    real_write = firmware_sim.FakeSerial.write
    calls = {"n": 0}

    def dying_write(self, data):
        calls["n"] += 1
        if b"PULL" in data:
            raise OSError(31, "连到系统上的设备没有发挥作用。", None)
        return real_write(self, data)

    firmware_sim.FakeSerial.write = dying_write
    try:
        seq0 = link2.result_seq
        link2.fire_async(on_ms=60, n_pulses=1)
        check(wait_until(lambda: link2.result_seq > seq0, timeout=5.0),
              "失效也产生了结果")
        r = link2.last_result
        check(not r.ok, "结果标记为失败", r.reason[:40])
        check(not link2.busy, "不再处于忙状态")
    finally:
        firmware_sim.FakeSerial.write = real_write

    print("\n" + "=" * 66)
    if _fail:
        print(f"失败 {len(_fail)} 项：")
        for name in _fail:
            print("  - " + name)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
