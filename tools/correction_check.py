"""校正检查：真机在场时，界面的各项设置与健壮性。

不启动采集的项全靠界面逻辑；需要采集的项只跑很短的窗口。
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_fail = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from lfa.main_window import MainWindow
    from lfa.trigger import FireResult

    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.show()
    app.processEvents()

    # 「开始实验」现在要求激光触发链路就绪。这里是测温侧的校正检查，
    # **不能真的对激光开火**，所以塞一个桩：报告已连接，开火时只回一个
    # 合成的 FireResult（零点取当前单调时钟），不碰任何硬件。
    class StubTrigger:
        state = "ready"
        port = "STUB"
        firmware = "stub"
        busy = False
        fire_pending = False
        result_seq = 0
        last_result = FireResult()

        def open_async(self, port):
            return False

        def close(self):
            pass

        def snapshot(self):
            return {"state": "ready", "message": "桩链路", "port": "STUB",
                    "firmware": "stub", "rtt_ms": 0.0, "offset_ms": 0.0,
                    "uncertainty_ms": 0.05, "busy": False, "busy_kind": "",
                    "result_seq": self.result_seq}

        def fire_async(self, on_ms, n_pulses=1, off_ms=0):
            self.last_result = FireResult(
                ok=True, zero_perf_ns=time.perf_counter_ns(), on_ms=on_ms,
                off_ms=off_ms, n_pulses=n_pulses, uncertainty_ms=0.05,
                done_count=n_pulses, done_ok=True, offset_ms=0.0)
            self.result_seq += 1
            return True

        def submit_retract(self):
            pass

    win.trig = StubTrigger()

    # 无头/无人值守：模态框会永久阻塞，统一改成"静默返回"
    import lfa.main_window as mw

    mw.QMessageBox.warning = staticmethod(lambda *a, **k: mw.QMessageBox.Ok)
    mw.QMessageBox.critical = staticmethod(lambda *a, **k: mw.QMessageBox.Ok)
    mw.QMessageBox.information = staticmethod(lambda *a, **k: mw.QMessageBox.Ok)
    mw.QMessageBox.question = staticmethod(lambda *a, **k: mw.QMessageBox.Yes)

    # 上一轮测试可能把设备平均时间改成 100 ms（那是写设备成功的证明），
    # 这里先恢复成 LFA 推荐值，否则 [4] 的告警对话会把流程打断。
    #
    # 注意：这一步本身就在测"没拿到设备状态时不能崩"——没插 USB 时
    # ``_signal_state`` 是 None，旧代码会在 _sync_avg_spinbox 里下标它而抛
    # TypeError。所以它必须留在这里，且失败要如实报出来。
    print("[0] 写入设备设置（无设备时也不许抛异常）")
    try:
        win._write_device_settings(avg_ms=1, hold=0)
        check(True, "写入设置未抛异常")
    except Exception as exc:                                        # noqa: BLE001
        check(False, "写入设置未抛异常", f"{type(exc).__name__}: {exc}")
    app.processEvents()

    if getattr(win, "_signal_state", None) is None:
        print()
        print("SKIP 未检测到测温仪（_signal_state 为 None）。")
        print("     本脚本的 [1]~[6] 需要真实设备才能验证，已跳过。")
        print("     无硬件时请改跑 tools/experiment_flow_check.py（用桩设备）。")
        win.close()
        return 0 if not _fail else 1

    print("[1] 启动后自动读取设备设置（不应阻塞窗口显示）")
    t0 = time.perf_counter()
    deadline = time.perf_counter() + 5
    while time.perf_counter() < deadline:
        app.processEvents()
        if getattr(win, "_signal_state", None) is not None:
            break
        time.sleep(0.01)
    print(f"    耗时 {(time.perf_counter()-t0)*1000:.0f} ms")
    check(win._signal_state is not None, "设备设置已自动读取")
    check(win.sp_avg.value() == win._signal_state[0], "输入框同步为设备真值",
          f"{win.sp_avg.value()} vs {win._signal_state[0]}")

    print("[2] 单位切换：纵轴与读数同步")
    win.cb_unit.setCurrentIndex(1)
    app.processEvents()
    lbl = win.plot.plot.getPlotItem().getAxis("left").labelText
    check("K" in lbl, "纵轴标注 K", lbl)
    win.cb_unit.setCurrentIndex(0)
    app.processEvents()
    check("°C" in win.plot.plot.getPlotItem().getAxis("left").labelText,
          "纵轴标注 °C")

    print("[3] 脉冲数约束")
    win.sp_pulsen.setValue(0)
    check(win.sp_pulsen.value() >= 1, "不能设为 0", str(win.sp_pulsen.value()))
    win.sp_pulsen.setValue(1)

    print("[4] 采集中禁止修改设备设置")
    win._start_experiment()
    # 实验会先预采集 600 ms 基线再开火；进入 running 才算真正在采集
    deadline = time.perf_counter() + 15
    while time.perf_counter() < deadline and win._exp_phase != "running":
        app.processEvents()
        time.sleep(0.01)
    check(win._exp_phase == "running", "实验已进入采集状态", win._exp_phase)

    ok = win._write_device_settings(avg_ms=100)
    check(not ok, "采集中写设备被拒绝")
    check(win._signal_state[0] == 1, "设备平均时间仍是 1 ms",
          str(win._signal_state[0]))

    print("[5] 结束实验 → 结果窗口 → 关闭后解锁")
    time.sleep(1.5)
    app.processEvents()
    win._stop_experiment()
    deadline = time.perf_counter() + 25
    while time.perf_counter() < deadline and win.result_win is None:
        app.processEvents()
        time.sleep(0.005)
    check(win.result_win is not None, "结果窗口弹出")
    if win.result_win is not None:
        rw = win.result_win
        check(not win.btn_exp_start.isEnabled(), "结果窗口开着时不能开始新实验")
        rw.close()
        app.processEvents()
        time.sleep(0.1)
        app.processEvents()
        check(win.result_win is None, "关闭后置空")
        check(win.btn_exp_start.isEnabled(), "关闭后可再次开始")

    print("[6] 设备状态核对（结束后不应被改动）")
    win.refresh_device_settings(auto=True)
    check(win._signal_state[0] == 1, "平均时间保持 1 ms")
    check(win._signal_state[1] == 0, "智能平均仍关")
    check(win._signal_state[2] == 0, "保持仍关")

    win.close()
    print()
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
