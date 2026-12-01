"""真机完整实验：开激光一次，取温升曲线并算 α / k，导出 zip。

与 ``real_experiment_test.py`` 的区别：那份是"不开激光、验证异常路径"，
这份是**真的开一炮**——走完整的实验状态机（预采集 → 电磁铁遮挡 → 零点
锁定 → 收数据 → 结果窗口 → 导出）。

安全上只做三件事：脉宽固定 0.1 s、脉冲数 1、结束后立刻断电回位。
所有参数从命令行/环境变量进，避免把某次实验的样品参数写死在代码里。

用法::

    python -X utf8 tools/real_run_once.py --radius 9.5 --power 10 \
        --material 不锈钢 --thickness 1.0 --duration 12
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtCore import QTimer                              # noqa: E402
from PySide6.QtWidgets import QApplication                     # noqa: E402

from lfa.main_window import MainWindow                         # noqa: E402

FAILS: list[str] = []


def check(ok, name, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=9.5)
    ap.add_argument("--power", type=float, default=10.0)
    ap.add_argument("--pulse", type=float, default=0.1)
    ap.add_argument("--material", default="不锈钢")
    ap.add_argument("--thickness", type=float, default=1.0)
    ap.add_argument("--absorptivity", type=float, default=1.0)
    ap.add_argument("--rise", type=float, default=0.0,
                    help="遮挡过渡时间 ms（0 = 理想阶跃）")
    ap.add_argument("--duration", type=float, default=12.0,
                    help="开火后继续采样的秒数")
    args = ap.parse_args()

    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.show()
    app.processEvents()

    print(f"测温仪 {win.cb_port.currentData()}  "
          f"电磁铁 {win.cb_trig_port.currentData() if win.cb_trig_port.count() else '—'}")

    print("[1] 读设备设置")
    win.refresh_device_settings(auto=True)
    app.processEvents()
    print("   信号处理:", getattr(win, "_signal_state", None))

    print("[2] 连接电磁铁")
    win._on_trig_connect()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 15 and win.trig.state == "connecting":
        app.processEvents()
        time.sleep(0.02)
    check(win.trig.state == "ready", "电磁铁就绪", win.trig.message)
    if win.trig.state != "ready":
        win.close()
        return 1

    print("[3] 填实验配置")
    win.sp_radius.setValue(args.radius)
    win.sp_power.setValue(args.power)
    win.sp_pulsew.setValue(args.pulse)
    win.sp_pulsen.setValue(1)
    win.sp_thick.setValue(args.thickness)
    win.sp_abs.setValue(args.absorptivity)
    win.cb_material.setCurrentText(args.material)
    app.processEvents()
    print(f"    r={win.sp_radius.value()} mm  P={win.sp_power.value()} W  "
          f"t₀={win.sp_pulsew.value()} s  厚={win.sp_thick.value()} mm  "
          f"材料={win.cb_material.currentText()}")

    print("[4] 开始实验（将自动施加 1 个脉冲）")
    win._start_experiment()
    if win.exp_cfg is None:
        print("   ✗ 实验没有启动")
        win.close()
        return 1

    # 等开火完成（状态机 → running），然后继续采 duration 秒
    t_start = time.perf_counter()
    fired = {"seen": False, "at": 0.0}
    frame = {"n": 0}

    def tick():
        frame["n"] += 1
        if win._exp_phase == "running" and not fired["seen"]:
            fired["seen"] = True
            fired["at"] = time.perf_counter()
            print(f"   开火完成（按下后 {(fired['at'] - t_start) * 1000:.0f} ms）",
                  flush=True)
        if fired["seen"] and time.perf_counter() - fired["at"] > args.duration:
            timer.stop()
            print(f"   采样 {args.duration:g} s，结束实验", flush=True)
            win._stop_experiment()

    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(tick)
    timer.start()

    guard = time.perf_counter() + args.duration + 40
    while time.perf_counter() < guard:
        app.processEvents()
        if win.result_win is not None:
            break
        time.sleep(0.005)

    timer.stop()
    check(win.result_win is not None, "结果窗口已弹出",
          f"总用时 {time.perf_counter() - t_start:.1f} s")
    if win.result_win is None:
        win.close()
        return 1

    rw = win.result_win
    n = len(rw.t_all)
    dur = float(rw.t_all[-1] - rw.t_all[0])
    print(f"[5] 数据：{n:,} 点，{dur:.2f} s，{(n - 1) / dur:,.0f} Hz，"
          f"起点 {rw.t_all[0] * 1000:.0f} ms（负=零点前基线）")
    print(f"    零点精度 ±{rw.cfg.trigger_uncertainty_ms:.2f} ms，"
          f"脉冲确认={rw.cfg.trigger_ok}")

    print("[6] 温升判定")
    print(f"    最大温升 {rw.res.delta_t:.3f} °C   ok={rw.res.ok}")
    if rw.res.reason:
        print(f"    原因：{rw.res.reason}")

    print("[7] 热物性")
    th = rw.thermal
    print(f"    ok={th.ok}  {th.reason}")
    if th.ok:
        print(f"    α = {th.alpha_mm2_s:.3f} ± {th.alpha_err * 1e6:.3f} mm²/s")
        print(f"    k = {th.k_w_mk:.2f} ± {th.k_err:.2f} W/(m·K)"
              f"  (P={th.P_w_m:,.0f} W/m)")
        print(f"    峰：{th.dtheta_peak:.3f} °C @ {th.t_peak_s:.3f} s，"
              f"基线 {th.baseline_c:.2f} °C")
        if th.fit.ok:
            print(f"    拟合：α={th.fit.alpha * 1e6:.3f} mm²/s，"
                  f"残差 {th.fit.rel_rmse * 100:.1f}%，"
                  f"峰偏差 {th.fit.t_peak_dev * 100:+.0f}%  "
                  f"→ {'吻合' if th.fit.good else '不吻合'}")
        for note in th.notes:
            print("      · " + note)

    print("[8] 导出")
    out = os.path.join(ROOT, "data", "result_realshot.zip")
    from lfa.result_export import export_result

    export_result(out, rw.cfg, rw.res, rw.t_all, rw.temp_all, "C",
                  smooth_level=0.5, thermal=th)
    check(os.path.exists(out), "zip 已生成",
          f"{os.path.getsize(out) / 1024:.0f} KB")

    rw.close()
    app.processEvents()
    win.close()

    print()
    if FAILS:
        print(f"失败 {len(FAILS)} 项：" + "、".join(FAILS))
        return 1
    print("完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
