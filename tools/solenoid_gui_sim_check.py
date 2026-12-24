"""电磁铁控制小软件（solenoid/solenoid_gui.py）的离线验证。

用 solenoid/tools/firmware_sim.py 作为串口后端：
  [1] SolenoidLink 握手、TRAIN 参数校验
  [2] TRAIN 连发：DONE PULSE 计数、DONE TRAIN 收尾
  [3] RETRACT 停止
  [4] 离屏启动 SolenoidWindow：默认端口、连接、施加 3 个脉冲、日志与状态
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solenoid" / "tools"))

import serial
import firmware_sim

_results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def main() -> int:
    serial.Serial = firmware_sim.FakeSerial
    from solenoid.solenoid_link import SolenoidError, SolenoidLink

    print("[1] 握手与参数校验")
    lk = SolenoidLink("SIM")
    fw = lk.open("SIM")
    check("固件版本 1.1", fw == "1.1", fw)
    check("通电上限 3000 ms", lk.max_ms == 3000, str(lk.max_ms))
    try:
        lk.train(0, 100, 900)
        check("脉冲数 0 被拒绝", False)
    except ValueError:
        check("脉冲数 0 被拒绝", True)
    try:
        lk.train(1, 4000, 0)
        check("通电超上限被拒绝", False)
    except ValueError:
        check("通电超上限被拒绝", True)

    print("[2] TRAIN 连发")
    ack = lk.train(3, 50, 50)
    check("ACK TRAIN", ack.startswith("ACK TRAIN"), ack)
    dones, ended = [], False
    t0 = time.time()
    while time.time() - t0 < 3:
        raw = lk.read_event(0.05)
        if raw is None:
            continue
        if raw.startswith("DONE PULSE"):
            dones.append(raw)
        elif raw.startswith("DONE TRAIN"):
            ended = True
            break
    check("3 个 DONE PULSE", len(dones) == 3, str(len(dones)))
    check("DONE TRAIN 收尾", ended)
    st = lk.state()
    check("结束后空闲且断电", st.ok and st.mode == "IDLE" and not st.relay_on,
          f"{st.mode}/{st.relay_on}")

    print("[3] RETRACT 停止")
    lk.train(5, 200, 200)
    time.sleep(0.05)
    raw = lk.stop()
    check("RETRACT 有回复", raw.startswith("RETRACT"), raw)
    time.sleep(0.1)
    st = lk.state()
    check("停止后空闲且断电", st.ok and st.mode == "IDLE" and not st.relay_on,
          f"{st.mode}/{st.relay_on}")
    lk.close()

    print("[4] 界面离屏冒烟")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from solenoid.solenoid_gui import SolenoidWindow, period_to_off

    check("周期换算 off_ms", period_to_off(1000, 100) == 900)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = SolenoidWindow()
    w.show()
    w.worker.submit("connect", "SIM")
    t0 = time.time()
    while time.time() - t0 < 4 and not w._connected:
        app.processEvents()
        time.sleep(0.02)
    check("界面连接成功", w._connected, w.lbl_conn.text())
    w.sp_n.setValue(3)
    w.sp_on.setValue(50)
    w.sp_period.setValue(100)
    w._start()
    t0 = time.time()
    while time.time() - t0 < 4 and (w._busy or w.worker._state.get("count", 0) < 3):
        app.processEvents()
        time.sleep(0.02)
    log = w.log.toPlainText()
    check("日志出现 3 个脉冲完成", log.count("个脉冲完成") == 3, log)
    check("日志出现连发完成", "连发完成" in log)
    check("结束后空闲", not w._busy, w.lbl_state.text())
    w.close()
    app.processEvents()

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
