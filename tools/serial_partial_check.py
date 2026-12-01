"""检查串口按行读取在"半行到达"时是否会把那一行吞掉。

真机实验（500 ms 脉宽）报告 done_ok=False，而温度曲线证明脉冲确实执行了。
解析逻辑本身没问题（见 tools/fire_parse_check.py），所以怀疑是**读取层**
在边界上丢了行：pyserial 的 readline() 返回的是"当前缓冲区里到换行为止的
内容"，超时后返回的是**不完整的半行**；如果代码直接把它丢掉，而下一个
readline 又从换行之后开始读，那一行就永久消失了。

本脚本用一个会"把一行拆成两段、中间隔一段时间"的假串口来复现。
若修复后仍失败，说明丢行另有原因，不能靠这一条解释。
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


class SplitSerial:
    """把每一行拆成两段回吐，模拟 USB 分包/板子逐字符打印。"""

    def __init__(self, lines, gap=0.15):
        self._chunks = []
        for ln in lines:
            data = (ln + "\r\n").encode("utf-8")
            mid = max(1, len(data) // 2)
            self._chunks.append(data[:mid])
            self._chunks.append(data[mid:])
        self._gap = gap
        self._pos = 0
        self._last = 0.0

    def write(self, data: bytes) -> int:
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        now = time.perf_counter()
        # 第一段立刻给，第二段隔 gap 秒再给
        if self._pos >= len(self._chunks):
            time.sleep(0.002)
            return b""
        if self._pos % 2 == 1 and now - self._last < self._gap:
            time.sleep(self._gap - (now - self._last))
        chunk = self._chunks[self._pos]
        self._pos += 1
        self._last = time.perf_counter()
        return chunk


def main() -> int:
    print("=" * 72)
    print("串口半行到达（USB 分包 / 逐字符打印）时的行读取")
    print("=" * 72)

    raw = "DONE PULSE on_us=1234567 off_us=1734567 dur_us=500000 idx=1"
    link = tg.SolenoidLink()
    link._ser = SplitSerial([raw], gap=0.15)

    got = link._read_line(timeout=1.0)
    ok1 = got is not None and got.kind == "DONE"
    check(ok1, "半行 + 延迟补齐时能读完整行",
          "None（被吞了）" if got is None else got.raw[:40])

    # 再一次：确认缓冲区里残段不会被当成新行重复吐
    got2 = link._read_line(timeout=0.4)
    check(got2 is None, "补完后不重复吐同一行",
          "None" if got2 is None else got2.raw[:40])

    # 多行连续到达，仍要逐行完整
    link2 = tg.SolenoidLink()
    link2._ser = SplitSerial(
        ["ACK PULL on_us=500000 t_us=1234567",
         "DONE PULSE on_us=1234567 off_us=1734567 dur_us=500000 idx=1"],
        gap=0.02)
    a = link2._read_line(timeout=1.0)
    b = link2._read_line(timeout=1.0)
    check(a is not None and a.kind == "ACK", "第一行完整",
          "None" if a is None else a.raw[:30])
    check(b is not None and b.kind == "DONE", "第二行完整",
          "None" if b is None else b.raw[:30])

    print()
    print("说明：修复前 _read_line 把 readline() 的返回值直接当整行解析，")
    print("半行会让 _Reply.parse 得到残缺字段（例如 kind='DONE' 但没有 idx），")
    print("甚至整行被判成空、进而被 continue 丢掉——这正是真机上 500 ms")
    print("脉宽报「未收到完整结束回报」的机制。")

    print()
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
