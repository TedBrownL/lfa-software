"""主程序集成加热片：离线验证（固件模拟器）。

验什么：
  1. SolenoidLink 连接后能设占空比，心跳持续刷新，超过固件超时也不掉；
  2. 开火（PULL）与心跳共用一条串口，互不抢回包；
  3. 主界面：连接后「设定功率」可点、标签显示加热中；
  4. 开始实验后占空比控件禁用、提交被拒；结果窗口关闭后解锁；
  5. 环境温度仍由用户手填并可写进配置。

用法：
    QT_QPA_PLATFORM=offscreen D:/MINICONDA/envs/casimir/python.exe tools/heater_integration_check.py
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solenoid", "tools"))

import serial                                                        # noqa: E402

import firmware_sim                                                  # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""), flush=True)
    if not cond:
        _fail.append(name)


def pump(app, sec):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < sec:
        app.processEvents()
        time.sleep(0.005)


def main() -> int:
    serial.Serial = firmware_sim.FakeSerial
    from PySide6.QtWidgets import QApplication
    from lfa.trigger import SolenoidLink
    from lfa.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)

    print("[1] SolenoidLink 加热 + 心跳")
    link = SolenoidLink()
    link.open_async("SIM")
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 8 and link.state not in ("ready", "error"):
        time.sleep(0.02)
    check(link.state == "ready", "连接 ready", link.message)
    check(link.heat_timeout_ms == 5000, "读到心跳超时", str(link.heat_timeout_ms))
    check(link.set_heat_async(40), "提交 40% 被接受")
    pump(app, 0.5)
    sn = link.snapshot()
    check(sn["heat_applied"] == 40, "固件确认 40%", str(sn["heat_applied"]))
    # 固件默认 5 s 收不到 HEAT 就自动关断；心跳每秒重发，等 6.5 s 后仍应为 40
    pump(app, 6.5)
    sn = link.snapshot()
    check(sn["heat_applied"] == 40 and not sn["heat_error"],
          "6.5 s 后占空比仍保持（心跳生效）", f"{sn['heat_applied']} {sn['heat_error']}")

    print("[2] 开火与心跳共用串口")
    seq = link.result_seq
    link.fire_async(on_ms=100, n_pulses=1)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 6 and link.result_seq == seq:
        time.sleep(0.01)
    r = link.last_result
    check(r.ok and r.done_ok, "单脉冲成功", r.reason)
    pump(app, 1.5)
    sn = link.snapshot()
    check(sn["heat_applied"] == 40 and not sn["heat_error"],
          "开火后加热仍保持", f"{sn['heat_applied']} {sn['heat_error']}")
    link.set_heat_async(0)
    pump(app, 0.4)
    check(link.snapshot()["heat_applied"] == 0, "关断到 0%")
    link.close()

    print("[3] 主界面控件与锁定")
    import lfa.main_window as mw
    boxes = []
    for k in ("warning", "critical", "information", "question"):
        setattr(mw.QMessageBox, k, staticmethod(
            lambda _p, t, x, *a, **kw: boxes.append((t, x)) or mw.QMessageBox.Ok))
    win = MainWindow()
    win._ensure_signal_ready = lambda: True
    win.refresh_device_settings = lambda auto=False: None
    win._open_device = lambda: None
    win.show()
    app.processEvents()
    win.cb_port.clear()
    win.cb_port.addItem("COM_TEST", "COM_TEST")
    win.cb_port.setCurrentIndex(0)

    check(not win.heat_pct.isEnabled(), "未连接时占空比不可编辑")
    win.cb_trig_port.addItem("SIM", "SIM")
    win.cb_trig_port.setCurrentIndex(win.cb_trig_port.count() - 1)
    win._on_trig_connect()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 8 and win.trig.state != "ready":
        app.processEvents()
        time.sleep(0.02)
    check(win.trig.state == "ready", "界面连接 ready", win.trig.message)
    pump(app, 0.2)
    check(win.heat_pct.isEnabled() and win.btn_heat_apply.isEnabled(),
          "连接后占空比可编辑")
    win.heat_spin.setValue(35)
    win._on_heat_apply()
    pump(app, 0.4)
    check(win.trig.snapshot()["heat_applied"] == 35, "界面提交 35% 生效",
          str(win.trig.snapshot()["heat_applied"]))
    check("35" in win.lbl_heat.text(), "状态标签显示加热中", win.lbl_heat.text())
    win.sp_ambient.setValue(350.0)
    check(win._collect_config().ambient_k == 350.0, "环境温度手填值进配置")

    # 模拟进入实验：直接置锁定
    win._set_heat_locked(True)
    check(not win.heat_spin.isEnabled() and not win.btn_heat_apply.isEnabled()
          and not win.btn_heat_off.isEnabled(), "锁定后控件禁用")
    before = win.trig.snapshot()["heat_pct"]
    win._on_heat_apply()
    check(win.trig.snapshot()["heat_pct"] == before, "锁定后提交被拒")
    pump(app, 1.5)
    check(win.trig.snapshot()["heat_applied"] == 35, "锁定时心跳仍在保持",
          str(win.trig.snapshot()["heat_applied"]))
    win._reset_experiment_ui()
    pump(app, 0.1)
    check(win.heat_spin.isEnabled(), "复位后解锁")
    win.trig.close()
    win.close()

    print("=" * 60)
    if _fail:
        print(f"失败 {len(_fail)} 项：", _fail)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
