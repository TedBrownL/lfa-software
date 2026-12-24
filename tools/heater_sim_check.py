"""加热片控制小软件（heater/）的离线验证。

用 solenoid/tools/firmware_sim.py 作为串口后端，不碰真机：
  [1] HeaterLink 握手、读取 heat_pin / heat_timeout_ms
  [2] HEAT 0/25/50/100 的百分比→PWM 换算
  [3] HEATOFF 关断
  [4] 固件心跳超时：超过 heat_timeout_ms 未刷新会自动关断并发 HEATOFF
  [5] CFG HEATTIMEOUT 改超时
  [6] 离屏启动 HeaterWindow：连接、设功率、心跳持续刷新、关断、断开

用法：
    QT_QPA_PLATFORM=offscreen D:/MINICONDA/envs/casimir/python.exe tools/heater_sim_check.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solenoid" / "tools"))

import serial                                                      # noqa: E402

import firmware_sim                                                # noqa: E402

_results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def main() -> int:
    serial.Serial = firmware_sim.FakeSerial

    from heater.heater_link import HeaterLink

    print("[1] HeaterLink 握手")
    lk = HeaterLink("SIM")
    fw = lk.open("SIM")
    check("固件版本 1.1", fw == "1.1", fw)
    check("加热引脚 D9", lk.heat_pin == 9, str(lk.heat_pin))
    check("心跳超时 5000 ms", lk.heat_timeout_ms == 5000,
          str(lk.heat_timeout_ms))

    print("[2] 占空比 → PWM")
    for pct, want in ((0, 0), (25, 64), (50, 128), (100, 255)):
        st = lk.set_heat(pct)
        check(f"HEAT {pct}% → pwm {want}", st.heat_pct == pct
              and st.heat_pwm == want, f"pct={st.heat_pct} pwm={st.heat_pwm}")
    try:
        lk.set_heat(101)
        check("超出 0..100 被拒绝", False)
    except ValueError:
        check("超出 0..100 被拒绝", True)

    print("[3] HEATOFF")
    st = lk.off()
    check("关断后 pct=0 pwm=0", st.heat_pct == 0 and st.heat_pwm == 0,
          f"{st.heat_pct}/{st.heat_pwm}")
    # 关断后立刻再设功率，不能被 HEATOFF 残留的第二行 OK heat=0 污染
    st = lk.set_heat(40)
    check("关断后设 40% 读数正确", st.heat_pct == 40 and st.heat_pwm == 102,
          f"{st.heat_pct}/{st.heat_pwm}")

    print("[4] 心跳超时自动关断")
    lk.set_timeout(500)
    lk.set_heat(80)
    # 等固件超时（模拟器线程按真实时间跑）
    time.sleep(0.8)
    st = lk.state()
    check("超时后自动归零", st.heat_pct == 0 and st.heat_pwm == 0,
          f"{st.heat_pct}/{st.heat_pwm}")

    print("[5] CFG HEATTIMEOUT")
    raw = lk.set_timeout(3000)
    check("改超时为 3000", lk.heat_timeout_ms == 3000, raw)

    print("[6] 界面离屏冒烟")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from heater.heater_gui import HeaterWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = HeaterWindow()
    w.show()
    # 让 worker 连上模拟器
    w.worker.submit("connect", "SIM")
    t0 = time.time()
    while time.time() - t0 < 4 and not w._connected:
        app.processEvents()
        time.sleep(0.02)
    check("界面连接成功", w._connected, w.lbl_conn.text())
    w.sp.setValue(40)
    w._apply()
    t0 = time.time()
    while time.time() - t0 < 2 and "40" not in w.lbl_state.text():
        app.processEvents()
        time.sleep(0.02)
    check("界面显示 40%", "40" in w.lbl_state.text(), w.lbl_state.text())
    # 心跳应持续 2 秒以上不超时（8000 ms 按 1 s 心跳）
    t0 = time.time()
    while time.time() - t0 < 2.2:
        app.processEvents()
        time.sleep(0.02)
    check("心跳期间未掉功率", "40" in w.lbl_state.text(), w.lbl_state.text())
    w._off()
    t0 = time.time()
    while time.time() - t0 < 2 and "当前：0 %" not in w.lbl_state.text():
        app.processEvents()
        time.sleep(0.02)
    check("界面关断显示 0%", "当前：0 %" in w.lbl_state.text(),
          w.lbl_state.text())
    w.worker.submit("disconnect")
    t0 = time.time()
    while time.time() - t0 < 2 and w._connected:
        app.processEvents()
        time.sleep(0.02)
    check("界面断开", not w._connected)
    w.close()
    app.processEvents()

    lk.close()

    passed = sum(1 for _, ok, _ in _results if ok)
    print(f"\n结果：{passed}/{len(_results)} 通过")
    if passed < len(_results):
        for name, ok, detail in _results:
            if not ok:
                print(f"  FAIL: {name}  {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
