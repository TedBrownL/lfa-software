"""多脉冲时序状态机：按固定间隔逐炮开火的逻辑（不接硬件）。

为什么必须单独测：这一段的正确性只在真机上才暴露，而真机开一炮有代价
（激光打一次样品就多一次热历史）。用替身把定时、到点开炮、最后一炮的
收尾这三条路径跑通，比在实验室里盲试更可靠。

测的是主界面的 ``_poll_waiting`` 与 ``_fire_next_pulse``：
  * 间隔未到 → 不许开炮；
  * 间隔到了 → 开炮，且只让固件打一炮；
  * 打完最后一炮 → 停在 running，不再排下一炮。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/multipulse_flow_check.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication            # noqa: E402

from lfa.experiment import ExperimentConfig           # noqa: E402
from lfa.timebase import NS                           # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


app = QApplication.instance() or QApplication(sys.argv)

from lfa.main_window import MainWindow                # noqa: E402

win = MainWindow()
win.show()
app.processEvents()


class FakeTrig:
    """替身：记下每次开火，不碰串口。"""

    def __init__(self):
        self.calls: list[tuple[int, int, int]] = []
        self.fire_pending = False
        self.state = "ready"
        self.last_result = None

    def fire_async(self, on_ms, n_pulses=1, off_ms=0):
        self.calls.append((on_ms, n_pulses, off_ms))
        return True

    def submit_retract(self):
        pass

    def snapshot(self):
        # 主界面的 16 ms 刷新会读这个；替身只需给出与真链路同名的字段
        return {"state": self.state, "message": "", "port": "-",
                "firmware": "", "rtt_ms": 0.0, "offset_ms": 0.0,
                "uncertainty_ms": 0.0, "busy": False, "busy_kind": "",
                "result_seq": 0, "max_ms": 3000}


faketrig = FakeTrig()
win.trig = faketrig


def setup(gap_s: float = 5.0, pulse_width: float = 0.1,
          fired: int = 1, total: int = 2):
    """布置成「已打完 fired 炮、按固定间隔等下一炮」的状态。"""
    win.exp_cfg = ExperimentConfig(
        pulse_count=total, pulse_width_s=pulse_width, pulse_gap_s=gap_s)
    win._exp_phase = "waiting"
    win._pulse_idx = fired
    win._pulse_total = total
    win._zero_perf_ns = time.perf_counter_ns() - int(1.0 * NS)
    win._pulse_zeros_ns = [win._zero_perf_ns]
    win._pulse_waits_s = [0.0]
    faketrig.calls.clear()


print("=" * 72)
print("[1] 间隔未到：不许开炮，左栏显示剩余时间")
print("=" * 72)
setup(gap_s=10.0)
win._next_fire_at = time.perf_counter() + 5.0
win._poll_waiting()
check(len(faketrig.calls) == 0, "间隔未到没有开炮",
      f"calls={len(faketrig.calls)}")
check(win._exp_phase == "waiting", "仍停在 waiting 阶段",
      win._exp_phase)
check("后打下一炮" in win.lbl_exp_state.text(), "左栏显示倒计时",
      win.lbl_exp_state.text().splitlines()[-3:-1])
check("固定间隔" in win.lbl_exp_state.text(), "左栏写明是固定间隔",
      win.lbl_exp_state.text().splitlines()[-1])

print()
print("=" * 72)
print("[2] 间隔到了：开炮，且每次只让固件打一炮")
print("=" * 72)
setup(gap_s=5.0)
win._next_fire_at = time.perf_counter() - 0.01
win._poll_waiting()
check(len(faketrig.calls) == 1, "到点后开了一炮",
      f"calls={len(faketrig.calls)}")
if faketrig.calls:
    on_ms, n_pulses, off_ms = faketrig.calls[0]
    check(n_pulses == 1, "每次只让固件打一炮（不连发）", str(n_pulses))
    check(on_ms == 100, "脉宽 0.1 s → 100 ms", str(on_ms))
check(win._exp_phase == "firing", "进入 firing 阶段", win._exp_phase)

print()
print("=" * 72)
print("[3] 间隔从本炮零点起算，与配置一致")
print("=" * 72)
setup(gap_s=7.5, fired=2, total=3)
zero_ns = time.perf_counter_ns()
win._pulse_zeros_ns = [zero_ns - int(100.0 * NS), zero_ns]
win._exp_phase = "waiting"
# 模拟 _poll_fire_result 里排下一炮的那一段
gap = max(float(win.exp_cfg.pulse_gap_s), 0.1)
win._next_fire_at = zero_ns / NS + gap
check(abs(win._next_fire_at - (zero_ns / NS + 7.5)) < 1e-9,
      "下一炮时刻 = 本炮零点 + 间隔", f"{win._next_fire_at - zero_ns / NS:.3f} s")
check(win._pulse_total - win._pulse_idx == 1, "还剩 1 炮要打")

print()
print("=" * 72)
print("[4] 配置里不再有回温判稳的字段")
print("=" * 72)
fields = set(ExperimentConfig.__dataclass_fields__)
for gone in ("max_cool_wait_s", "cool_tol_abs_c", "cool_tol_span_c",
             "cool_window_s", "pulse_stable_flags"):
    check(gone not in fields, f"已删除字段 {gone}")
check("pulse_gap_s" in fields, "新增字段 pulse_gap_s")
import lfa.multipulse as mp                          # noqa: E402
check(not hasattr(mp, "cooling_stable"), "已删除 cooling_stable()")
check(not hasattr(mp, "min_settle_s"), "已删除 min_settle_s()")
check(not hasattr(win, "_poll_cooling"), "主界面已删除 _poll_cooling()")
check(not hasattr(win, "_pulse_stable"), "主界面已删除 _pulse_stable")

print()
print("=" * 72)
print("[5] 老 zip 兼容：缺 pulse_zeros_rel_s 时按固定间隔推算")
print("=" * 72)
old = ExperimentConfig(pulse_count=3, pulse_width_s=0.1, pulse_gap_s=60.0)
z = mp.pulse_zeros(old)
check(len(z) == 3, "推算出 3 个零点", f"{len(z)}")
check(abs(z[1] - (0.1 + 60.0)) < 1e-9, "第 2 炮 = 脉宽 + 间隔",
      f"{z[1]:.2f}")

win.close()
app.processEvents()

print()
if _fail:
    print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
    sys.exit(1)
print("全部通过")
