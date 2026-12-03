"""多脉冲时序状态机：回温判稳 → 逐炮开火的逻辑（不接硬件）。

为什么必须单独测：这一段的正确性**只在真机上才暴露**，而真机开一炮有代价
（激光打一次样品就多一次热历史）。把判稳、最早开炮时刻、超时强制开炮这三条
路径用合成数据跑通，比在实验室里瞎试十次更可靠。

测的是主界面的 ``_poll_cooling`` 与 ``_fire_next_pulse``：
  * 还热着 → 不许开炮；
  * 回到基线且稳定 → 开炮，且 stable=True；
  * 等超过最长等待 → 强制开炮，且 stable=False（结论里要标注）。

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


def feed(elapsed_s: float, temp_c: float, n: int = 400):
    """往 store 里灌一段"最近 elapsed_s 秒"的数据，温度恒为 temp_c。

    store 的时间基是 perf_counter，判稳用的也是它，所以直接把数据点铺在
    [now - elapsed_s, now] 上即可。
    """
    win.store.clear()
    now = time.perf_counter_ns()
    span = int(min(elapsed_s, 2.0) * NS)
    t = np.linspace(now - span, now, n).astype(np.int64)
    y = np.full(n, float(temp_c))
    # 加一点噪声，避免"极差恰好为 0"这种不真实的完美平稳
    y += np.random.default_rng(5).normal(0.0, 0.004, n)
    win.store.append_block(t, t, y)


def setup(pulse_width=0.1, max_wait=5.0, baseline=26.5):
    win.exp_cfg = ExperimentConfig(
        pulse_count=2, pulse_width_s=pulse_width,
        max_cool_wait_s=max_wait, cool_tol_abs_c=0.2,
        cool_tol_span_c=0.05, cool_window_s=1.0)
    win._exp_phase = "cooling"
    win._pulse_idx = 1
    win._pulse_total = 2
    win._pulse_pending_stable = True
    win._baseline_c = baseline
    win._zero_perf_ns = time.perf_counter_ns() - int(3.0 * NS)
    win._pulse_zeros_ns = [win._zero_perf_ns]
    now = time.perf_counter()
    win._cool_from = now - 1.0        # 已过最早开炮时刻
    win._cool_deadline = now + 30.0   # 远未超时
    faketrig.calls.clear()


print("=" * 72)
print("[1] 还没回到基线：不许开炮")
print("=" * 72)
setup()
feed(1.0, 27.6)                       # 比基线高 1.1 °C，但已不涨
win._poll_cooling()
check(len(faketrig.calls) == 0, "热着的时候没有开炮",
      f"calls={len(faketrig.calls)}")
check(win._exp_phase == "cooling", "仍停在 cooling 阶段")
check("等待回温" in win.lbl_exp_state.text(), "左栏说明了在等回温",
      win.lbl_exp_state.text().splitlines()[-1][:28])

print()
print("=" * 72)
print("[2] 正在降温、恰好穿过基线：仍不许开炮")
print("=" * 72)
setup()
win.store.clear()
now = time.perf_counter_ns()
t = np.linspace(now - int(1.0 * NS), now, 500).astype(np.int64)
y = 26.5 + 1.0 - 1.0 * np.linspace(0, 1, 500)   # 从 27.5 线性降到 26.5
win.store.append_block(t, t, y)
win._poll_cooling()
check(len(faketrig.calls) == 0, "降温途中没有开炮",
      f"calls={len(faketrig.calls)}")

print()
print("=" * 72)
print("[3] 回到基线且稳定：开炮，标记为已回温")
print("=" * 72)
setup()
feed(1.0, 26.5)
win._poll_cooling()
check(len(faketrig.calls) == 1, "判稳后开了一炮", f"calls={len(faketrig.calls)}")
if faketrig.calls:
    on_ms, n_pulses, off_ms = faketrig.calls[0]
    check(n_pulses == 1, "每次只让固件打一炮（不再连发）", str(n_pulses))
    check(on_ms == 100, "脉宽 0.1 s → 100 ms", str(on_ms))
check(win._pulse_pending_stable is True, "记录为「已回温」")
check(win._exp_phase == "firing", "进入 firing 阶段")

print()
print("=" * 72)
print("[4] 等超时：强制开炮，并标记为未回温")
print("=" * 72)
setup(max_wait=5.0)
feed(1.0, 27.9)                       # 一直没降下来
win._cool_deadline = time.perf_counter() - 0.1   # 已超时
win._poll_cooling()
check(len(faketrig.calls) == 1, "超时后强制开炮", f"calls={len(faketrig.calls)}")
check(win._pulse_pending_stable is False,
      "记录为「未回温」（结论里会标注）")

print()
print("=" * 72)
print("[5] 最早开炮时刻：升温沿还没走完时不许判稳")
print("=" * 72)
setup(pulse_width=0.1)
feed(1.0, 26.5)                        # 温度已经很平，但时间未到
win._cool_from = time.perf_counter() + 1.0   # 还没到最早开炮时刻
win._poll_cooling()
check(len(faketrig.calls) == 0, "最早开炮时刻之前不开炮",
      f"calls={len(faketrig.calls)}")
check("等升温沿" in win.lbl_exp_state.text(), "左栏说明了在等升温沿走完",
      win.lbl_exp_state.text().splitlines()[-1][:24])

print()
print("=" * 72)
print("[6] 最后一炮打完后停在 running，等用户点结束")
print("=" * 72)
setup()
win._pulse_idx = 2                 # 这是第 2 炮的回报
win._pulse_total = 2
win._pulse_zeros_ns = [win._zero_perf_ns]
win._pulse_waits_s = [0.0]
win._pulse_stable = [True]
win.zero_wall_ns = 0
from lfa.trigger import FireResult                    # noqa: E402
faketrig.fire_pending = False
faketrig.last_result = FireResult(
    ok=True, zero_perf_ns=time.perf_counter_ns(), on_ms=100,
    n_pulses=1, uncertainty_ms=0.5, done_ok=True)
win._exp_phase = "firing"
win._pulse_idx = 1
win._poll_fire_result()
check(win._pulse_idx == 2, "脉冲计数 +1", str(win._pulse_idx))
check(win._exp_phase == "running", "全部打完后停在 running",
      win._exp_phase)
check("结束实验" in win.lbl_exp_state.text(), "左栏提示可以结束了",
      win.lbl_exp_state.text()[-30:].replace("\n", " "))

print()
win.close()
app.processEvents()
for f in ("_lfa_multi_check.zip",):
    pass
if _fail:
    print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
    sys.exit(1)
print("全部通过")
