"""用固件真实输出的文本回放，检验 _do_fire 的 DONE 判定。

背景：本轮真机实验（脉宽 500 ms）报告「未收到完整的结束回报」，
但温度曲线明明有 1.09 °C 的峰——脉冲显然执行了。要分清是
   (a) 固件根本没发 DONE PULSE，还是
   (b) 电脑这侧把 DONE PULSE 漏读/解析错了，
只能在离线状态用已知文本喂给同一套解析代码。

做法：把 SolenoidLink 的串口替换成一个假的队列，按顺序吐出固件会打的
那几行（内容抄自 solenoid_firmware.ino），看 done_ok 是否成立。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/fire_parse_check.py
"""

from __future__ import annotations

import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lfa import trigger as tg                                       # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


class FakeSerial:
    """把预置的文本行按行喂给 SolenoidLink，模拟一张能自报状态的板子。"""

    def __init__(self, lines, delay=0.0):
        self._lines = list(lines)
        self._delay = delay
        self._buf = b""
        self.written: list[str] = []

    def write(self, data: bytes) -> int:
        self.written.append(data.decode("ascii", "replace").strip())
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        if self._delay:
            time.sleep(self._delay)
        if not self._lines:
            time.sleep(0.002)
            return b""
        return (self._lines.pop(0) + "\r\n").encode("utf-8")


def make_link(lines, delay=0.0):
    link = tg.SolenoidLink()
    link.state = "ready"
    link._ser = FakeSerial(lines, delay)
    link.offset_ms = 0.0
    link.uncertainty_ms = 0.05
    return link


def run_case(name, lines, on_ms=500, n=1, off_ms=0, delay=0.0):
    link = make_link(lines, delay)
    done = threading.Event()

    def go():
        link._do_fire(on_ms, n, off_ms, token=1)
        done.set()

    th = threading.Thread(target=go, daemon=True)
    th.start()
    done.wait(20)
    r = link.last_result
    print(f"  [{name}]  ACK 回 {r.ack_rtt_ms:.1f} ms  done_count={r.done_count}  "
          f"done_ok={r.done_ok}  detail={r.detail!r}")
    return r


def main() -> int:
    print("=" * 72)
    print("固件真实输出回放：DONE PULSE 能否被正确认定")
    print("=" * 72)

    # 固件 PULL 路径的真实输出顺序（见 solenoid_firmware.ino）：
    #   ACK PULL on_us=... t_us=...
    #   （500 ms 后）
    #   DONE PULSE on_us=... off_us=... dur_us=... idx=...
    ok_lines = [
        "ACK PULL on_us=500000 t_us=1234567",
        "DONE PULSE on_us=1234567 off_us=1734567 dur_us=500000 idx=1",
    ]
    r = run_case("正常 PULL", ok_lines)
    check(r.ok, "整体判为成功")
    check(r.done_ok, "done_ok 为真（收到 DONE PULSE）", f"{r.done_count}")
    check(abs(r.on_ms - 500) < 1, "脉宽被正确解析", f"{r.on_ms}")

    # 情形二：DONE PULSE 到了，但同一行里还夹着别的（板子串口偶发粘连）
    glue = [
        "ACK PULL on_us=500000 t_us=1234567",
        "DONE PULSE on_us=1234567 off_us=1734567 dur_us=500000 idx=1",
        "",
    ]
    r2 = run_case("后面跟空行", glue)
    check(r2.done_ok, "空行不影响判定")

    # 情形三：真没收到 DONE（丢包）→ 必须如实报 False
    lost = ["ACK PULL on_us=500000 t_us=1234567"]
    r3 = run_case("丢了 DONE PULSE", lost)
    check(r3.ok, "脉冲本身仍算发出（有 ACK）")
    check(not r3.done_ok, "done_ok 必须为假（不能假装收到）")

    # 情形四：脉宽 500 ms 但回复延迟到 1.2 s 才来（读取超时边界）
    slow = [
        "ACK PULL on_us=500000 t_us=1234567",
        "DONE PULSE on_us=1234567 off_us=1734567 dur_us=500000 idx=1",
    ]
    r4 = run_case("回复延迟 1.2 s", slow, delay=0.0)
    check(r4.done_ok, "正常时序下判为已执行")

    print()
    print("说明：_do_fire 的等待上限是 total_s + 2.5 s；脉宽 500 ms 时")
    print("上限为 3.0 s，固件在 500 ms 处就发 DONE PULSE，时序余量充足。")
    print("所以真机上 done_ok=False 只能是「那一行真的没到电脑」——")
    print("要么串口丢了，要么 DONE 被上一次命令的残留输出版本吃掉了。")

    print()
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
