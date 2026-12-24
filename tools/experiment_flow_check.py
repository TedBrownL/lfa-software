"""「开始实验 → 自动施加激光脉冲 → 零点锁定 → 结束 → 结果」端到端测试。

不需要真机：电磁铁用 ``solenoid/tools/firmware_sim.py``（固件协议复刻），
测温数据用合成温升直接灌进 store。这样能验证**集成本身**——状态机、
零点来源、负时间基线、结果窗口与导出——而不受硬件状态影响。

关键验证点：
  1. 没连电磁铁时，「开始实验」必须拒绝（没有零点就没有实验）；
  2. 连上后：预采集基线存在，时间零点由板载时间戳给出，不是按按钮的时刻；
  3. 零点之后确实有一段时间是负的（基线），且结果窗口保留它；
  4. 结束时正确弹出结果窗口，导出 zip 含零点精度信息；
  5. 脉冲未执行时（板子拒绝）如实中止，不产生假数据。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/experiment_flow_check.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solenoid", "tools"))

import serial                                                        # noqa: E402

import firmware_sim                                                  # noqa: E402
from PySide6.QtCore import QTimer                                    # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

from lfa.main_window import MainWindow, PRE_ROLL_MS                   # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""), flush=True)
    if not cond:
        _fail.append(name)


def pump(app, seconds: float) -> None:
    """跑事件循环一段时间（让定时器、后台线程都能推进）。"""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        app.processEvents()
        time.sleep(0.005)


def wait_until(app, fn, timeout=15.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        app.processEvents()
        if fn():
            return True
        time.sleep(0.01)
    return False


def fake_temperature(app, win, zero_hint_ns: int,
                     rise_c: float = 2.5) -> None:
    """按**二维线源模型本身**灌入数据（零点前平坦、零点后按解析式升温）。

    早先这里是"0.08 s 内线性升到顶、再按 0.6 s 衰减"的手工形状，峰几乎
    贴着脉宽末尾（t_peak ≈ 0.11 s vs t₀ = 0.1 s）——那落在 α 反解的病态区，
    会被（正确地）拒绝。合成数据必须符合待检验的模型，否则测的就不是流程。

    取 r=10 mm、α=2e-5 m²/s、t₀=0.1 s：峰在 1.30 s（比值 13 倍，远离病态区），
    6 s 的数据窗足够包住峰与衰减段。
    """
    from lfa.theory import peak_gain, peak_time, theta

    fs = 6500.0
    dur_pre = 0.5
    dur_post = 6.0
    n = int((dur_pre + dur_post) * fs)
    t = np.arange(n) / fs - dur_pre

    y = np.full(n, 25.0, dtype=np.float64)
    if rise_c > 0:
        # shape() 在峰处只有 G≈0.03，所以 amp 必须按"想要的峰值温升"反推，
        # 否则曲线只有几十 mK，会被 MIN_RISE_C 判成"实验未开始"。
        # A = r²/(4α) = (0.01)²/(4×2e-5) = 1.25；shape() 对 t≤0 返回 0，
        # 零点之前的温度严格是基线，不需要减偏置。
        A, t0 = 1.25, 0.1
        t_pk = peak_time(0.01, 2e-5, t0)
        amp = rise_c / peak_gain(A, t_pk, t0)
        y += theta(t, A=A, t0=t0, amp=amp)

    rng = np.random.default_rng(3)
    y += rng.normal(0, 0.02, n)

    perf = (zero_hint_ns + np.round(t * 1e9)).astype(np.int64)
    wall = win.timebase.wall_from_perf_array(perf)
    win.store.clear()
    win.store.append_block(perf, wall, y.astype(np.float32))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)

    # 用模拟器顶替真机串口
    serial.Serial = firmware_sim.FakeSerial

    # 无头环境下模态框会永久阻塞：所有消息框都改成"记录 + 立刻返回默认值"
    import lfa.main_window as mw

    boxes: list[tuple[str, str]] = []

    def _box(kind):
        def fn(_parent, title, text, *a, **kw):
            boxes.append((kind, f"{title}｜{text.splitlines()[0] if text else ''}"))
            if kind == "question":
                return mw.QMessageBox.Yes
            if kind == "information":
                return mw.QMessageBox.Ok
            return mw.QMessageBox.Ok
        return staticmethod(fn)

    orig = {k: getattr(mw.QMessageBox, k)
            for k in ("warning", "critical", "information", "question")}
    for k in orig:
        setattr(mw.QMessageBox, k, _box(k))

    win = MainWindow()
    win.show()
    app.processEvents()
    # 无人值守：跳过设备设置询问与真机采集（FakeSerial 只实现电磁铁协议）
    win._ensure_signal_ready = lambda: True
    win.refresh_device_settings = lambda auto=False: None
    win._open_device = lambda: None
    win.cb_port.clear()
    win.cb_port.addItem("COM_TEST", "COM_TEST")
    win.cb_port.setCurrentIndex(0)

    print("[1] 未连接电磁铁时不允许开始实验")
    win.trig.state = "disconnected"
    boxes.clear()
    win._start_experiment()
    check(any("激光触发未连接" in b[1] for b in boxes),
          "弹出了「激光触发未连接」提示", str(boxes))
    check(win.exp_cfg is None, "没有进入实验状态")
    check(not win.acq.is_running, "没有启动采集")

    print("\n[2] 连接电磁铁（模拟器）")
    idx = win.cb_trig_port.count()
    win.cb_trig_port.addItem("SIM — 模拟 UNO", "SIM")
    win.cb_trig_port.setCurrentIndex(idx)
    win._on_trig_connect()
    ok = wait_until(app, lambda: win.trig.state in ("ready", "error"), 12.0)
    check(ok and win.trig.state == "ready", "链路就绪",
          win.trig.state + " " + win.trig.message)
    win._render_trigger()
    check("✓" in win.lbl_trig.text(), "界面显示已连接", win.lbl_trig.text()[:40])

    print("\n[3] 开始实验 → 自动开火 → 零点锁定")
    # 拦截采集进程：不 spawn 真进程，改由 GUI 线程里的定时器按 6.5 kHz 节奏
    # 追加数据块。用定时器而不是后台线程，是为了复刻真实语义——
    # 真实程序里 store 只被 GUI 线程（收到排队信号时）写入。
    fed = {"stop": False, "t0": 0.0, "n": 0, "next_ns": 0}
    feeder = QTimer(win)
    feeder.setInterval(10)

    def feed_tick():
        if fed["stop"]:
            return
        fs = 6500.0
        n = 64
        perf = (fed["next_ns"]
                + np.arange(n) * int(1e9 / fs)).astype(np.int64)
        fed["next_ns"] = int(perf[-1]) + int(1e9 / fs)
        wall = win.timebase.wall_from_perf_array(perf)
        temp = np.full(n, 25.0, dtype=np.float32)
        win.store.append_block(perf, wall, temp)
        fed["n"] += n
        win._dirty = True
        if win._exp_phase == "arming" and not win._pre_roll_started:
            win._pre_roll_started = True
            win._arm_deadline = time.perf_counter() + PRE_ROLL_MS / 1000.0

    feeder.timeout.connect(feed_tick)

    def fake_start(cfg):
        win.acq._running = True
        win.acq.opened.emit(win.device_info or __import__(
            "lfa.optris", fromlist=["DeviceInfo"]).DeviceInfo(
                port="COM_TEST", baudrate=115200,
                serial_number="SIM", firmware="1.0"))
        fed["t0"] = time.perf_counter()
        fed["next_ns"] = time.perf_counter_ns()
        feeder.start()

    win.acq.start = fake_start
    win._start_experiment()
    check(win.exp_cfg is not None, "进入实验状态")
    check(win._exp_phase in ("starting", "arming"), "状态机已启动", win._exp_phase)
    check(not win.btn_exp_stop.isEnabled(), "开火前「结束实验」不可用")

    # 等预采集倒计时结束并开火
    ok = wait_until(app, lambda: win._exp_phase == "running", 12.0)
    check(ok, "状态机进入 running", win._exp_phase)
    check(win.zero_wall_ns is not None, "零点已确定")
    zero_perf = win.zero_perf_ns()
    check(zero_perf > 0, "零点 perf 时间戳有效")

    fire = win.trig.last_result
    check(fire.ok, "脉冲执行成功", fire.reason)
    check(fire.n_pulses == 1, "按配置发了 1 个脉冲", str(fire.n_pulses))
    check(abs(zero_perf - fire.zero_perf_ns) < 1000,
          "界面零点 = 固件板上时间戳换算值",
          f"差 {zero_perf - fire.zero_perf_ns} ns")
    t_fire_minus_start = (zero_perf - int(fed["t0"] * 1e9)) / 1e6
    check(t_fire_minus_start > PRE_ROLL_MS * 0.5,
          "零点确实在按下按钮之后（有预采集）",
          f"{t_fire_minus_start:.0f} ms")
    check(win.plot._rel_mode, "横轴切到相对模式")
    check(win.btn_exp_stop.isEnabled(), "开火后可以结束实验")

    print("\n[4] 检查零点前基线确实存在")
    pump(app, 0.3)     # 单脉冲收齐即结束（不再空等 2.5 s），让数据再灌一点到零点之后
    tt = (win.store.t_perf_all - zero_perf) / 1e9
    check(float(tt[0]) < -0.3, "数据起点在零点之前（开火前基线）",
          f"{tt[0]:.3f} s")
    check(float(tt[-1]) > 0.0, "数据延续到零点之后", f"{tt[-1]:.3f} s")
    # 换成"零点前平坦 + 零点后升温"的合成温升，供后面的分析用
    fed["stop"] = True
    time.sleep(0.05)
    fake_temperature(app, win, zero_perf)
    win._dirty = True
    tt = (win.store.t_perf_all - zero_perf) / 1e9
    check(float(tt[0]) < -0.3, "合成温升仍从零点前开始", f"{tt[0]:.3f} s")

    print("\n[5] 结束实验 → 结果窗口")
    win.acq.stop = lambda wait_ms=3000: win.acq.stopped.emit()
    win._stop_experiment()
    pump(app, 0.3)
    check(win.result_win is not None, "结果窗口已打开")
    if win.result_win is not None:
        rw = win.result_win
        check(rw.res.ok, "分析判定成功", rw.res.reason)
        check(rw.res.window is not None, "窗口被截取")
        lo = rw.res.window[0] if rw.res.window else 0.0
        check(lo < 0, "展示窗口保留了零点前基线", f"{lo:.3f} s")
        check(rw.res.window[1] > 0, "展示窗口包含峰后段",
              f"{rw.res.window[1]:.3f} s")
        check(rw.cfg.trigger_uncertainty_ms > 0, "配置里记了零点精度",
              f"±{rw.cfg.trigger_uncertainty_ms:.2f} ms")
        check(rw.cfg.trigger_ok, "配置里记了脉冲确认执行")

        print("\n[5b] 热物性（二维线源模型）随整条流程走通")
        th = rw.thermal
        print(f"    α={th.alpha_mm2_s:.3f} mm²/s  k={th.k_w_mk:.2f} W/(m·K)"
              f"  ok={th.ok}  {th.reason}")
        # 合成数据就是按 α=2e-5 m²/s 造的，模型应当把它复原
        check(th.ok, "由本次实验数据算出了 α 与 k", th.reason[:70])
        if th.ok:
            check(abs(th.alpha_mm2_s - 20.0) / 20.0 < 0.10,
                  "α 复原到合成真值 20 mm²/s（误差 <10%）",
                  f"{th.alpha_mm2_s:.3f} mm²/s")
            check(th.fit.ok and th.fit.good,
                  "整条曲线拟合判定为吻合",
                  f"rel_rmse={th.fit.rel_rmse:.1%}")
            check("热扩散系数" in rw.lbl_thermal.text(), "左栏显示了 α")
            check("导热系数" in rw.lbl_thermal.text(), "左栏显示了 k")

        print("\n[6] 导出 zip")
        out = os.path.join(tempfile.gettempdir(), "lfa_flow_check.zip")
        from lfa.result_export import export_result

        export_result(out, rw.cfg, rw.res, rw.t_all, rw.temp_all, "C",
                      smooth_level=0.5)
        check(os.path.exists(out), "zip 已生成")
        with zipfile.ZipFile(out) as z:
            names = z.namelist()
            md = [n for n in names if n.endswith(".md")]
            check(bool(md), "含实验结论.md")
            text = z.read(md[0]).decode("utf-8") if md else ""
        check("电磁铁通电时刻" in text, "结论说明了零点的物理含义")
        check("不确定度" in text, "结论给出了零点精度")
        check("零点前基线" in text, "结论如实记录了预采集基线")
        check("## 热物性（二维线源模型）" in text,
              "结论里含热物性一节（含公式）")
        os.remove(out)

    print("\n[7] 脉冲被拒绝时不得产生假结果")
    rw = win.result_win
    if rw is not None:
        rw.close()
        app.processEvents()
    check(win.result_win is None, "结果窗口已关闭，主界面解锁")

    win._ensure_signal_ready = lambda: True
    win.acq.start = fake_start
    seq = win.trig.result_seq
    orig_pull = firmware_sim.FakeSerial._parse_on

    def reject_long(self, arg):
        return None if arg and int(arg) > 1000 else orig_pull(self, arg)

    firmware_sim.FakeSerial._parse_on = reject_long
    win.sp_pulsew.setValue(5.0)          # 5000 ms，超过固件上限
    win._start_experiment()
    ok = wait_until(app, lambda: win._exp_phase == "idle" or win.trig.result_seq > seq,
                    12.0)
    check(ok, "拒绝被感知到")
    check(win.exp_cfg is None or win._exp_phase != "running",
          "未进入 running（没有零点就没有实验）",
          f"phase={win._exp_phase}")
    firmware_sim.FakeSerial._parse_on = orig_pull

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
