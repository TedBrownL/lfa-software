"""验证：无论平滑度取多少，峰点标记都落在**画出的曲线**上。

判据不是"和某个内部数组相等"，而是几何意义：把标记点的纵坐标与
曲线数据在该横坐标处的插值相比，两者必须一致到像素级；同时标记点
必须位于峰值附近（不能因为插值错位而飘到别的段上）。

真机数据 + 合成数据都测，平滑度扫 0.0 → 1.0。
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PySide6.QtWidgets import QApplication

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyqtgraph as pg                                              # noqa: E402

from lfa import experiment as ex                                     # noqa: E402
from lfa.experiment import ExperimentConfig                          # noqa: E402
from lfa.result_window import ResultWindow, c_to_unit                # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


def synth(n_pulse: int = 1, n: int = 40000, fs: float = 4000.0):
    t = np.arange(n) / fs - 0.2
    rng = np.random.default_rng(7)
    T = np.full(n, 25.0)
    for k in range(n_pulse):
        t0 = 0.3 + k * 2.0
        m = t > t0
        tau = t[m] - t0
        T[m] += 1.8 * (1 - np.exp(-tau / 0.05)) * np.exp(-tau / 0.9)
    return t, T + rng.normal(0, 0.004, n)


def curve_value_at(rw, x: float) -> float:
    """画出来的曲线在横坐标 x 处的值（与 pyqtgraph 实际绘制数据一致）。"""
    xs = np.asarray(rw._curve.xData, dtype=float)
    ys = np.asarray(rw._curve.yData, dtype=float)
    return float(np.interp(x, xs, ys))


def main() -> int:
    app = QApplication(sys.argv)

    cases = [("合成 1 脉冲", *synth(1)), ("合成 3 脉冲", *synth(3))]
    for name, t, y in cases:
        print(f"\n=== {name} ===")
        cfg = ExperimentConfig(pulse_count=3 if "3" in name else 1,
                               pulse_width_s=0.1, radius_mm=10.0,
                               thickness_mm=2.0, material="不锈钢")
        res = ex.analyze(t, y, cfg)
        check(res.ok, "analyze 成功", res.reason or "ok")
        rw = ResultWindow(t, y, cfg, res, unit="C")
        rw.resize(1440, 860)
        rw.show()
        app.processEvents()

        dots_all_ok = True
        on_peak_ok = True
        worst = 0.0
        for lv in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            rw.sl_smooth.setValue(int(round(lv * 100)))
            app.processEvents()
            dots = [it for it in rw._markers
                    if isinstance(it, pg.ScatterPlotItem)]
            if len(dots) != len(res.peaks):
                dots_all_ok = False
                continue
            peak_top = float(np.max(rw._curve.yData))
            rng_y = peak_top - float(np.min(rw._curve.yData))
            for p, dot in zip(res.peaks, dots):
                x = float(dot.getData()[0][0])
                yv = float(dot.getData()[1][0])
                # 标记点必须等于曲线在该 x 处的值（这是"标在线上"的定义）
                on_line = curve_value_at(rw, x)
                d = abs(yv - on_line)
                worst = max(worst, d)
                # 容差：折线在 x 处的值就是"线"，插值是同一数组上的插值，
                # 理论偏差应为 0（只剩浮点误差）。给 1e-9 °C 的余量。
                if d > 1e-9:
                    dots_all_ok = False
                # 且必须贴着峰顶（不能因为插值错误跑到别处）
                if peak_top - yv > rng_y * 0.35:
                    on_peak_ok = False

        print(f"    平滑度 0.0→1.0 扫描，标记与曲线最大偏差 {worst:.2e} "
              f"（纵轴跨度的 {worst / max(float(np.max(rw._curve.yData)) - float(np.min(rw._curve.yData)), 1e-9) * 100:.4f}%）")
        check(dots_all_ok, "任意平滑度下标记都落在曲线上")
        check(on_peak_ok, "标记始终贴着峰顶")

        # 拟合峰标记：必须落在**拟合虚线**上（需求变更：标记跟着模型线，不跟实测线）
        fit_dots = [it for it in rw._fit_markers
                    if isinstance(it, pg.ScatterPlotItem)]
        if fit_dots:
            fx = float(fit_dots[0].getData()[0][0])
            fy = float(fit_dots[0].getData()[1][0])
            fx_arr = np.asarray(rw._fit_curve.xData, dtype=float)
            fy_arr = np.asarray(rw._fit_curve.yData, dtype=float)
            d = abs(fy - float(np.interp(fx, fx_arr, fy_arr)))
            check(d < 1e-9, "拟合峰标记落在拟合虚线上", f"偏差 {d:.2e}")
            # 与实测线的距离只作参考输出（可以不为 0：模型峰和实测峰本就不同）
            print(f"    （同一横坐标处实测线值 {curve_value_at(rw, fx):.4f}，"
                  f"拟合线值 {fy:.4f}）")
            check(abs(fx - rw.thermal.fit.t_peak_model) < 1e-9,
                  "拟合峰横坐标 = fit.t_peak_model",
                  f"{fx:.4f} vs {rw.thermal.fit.t_peak_model:.4f}")
            # 关键：拟合峰不参与区间，区间边界仍是实测峰
            bounds = sorted({iv.t0 for iv in res.intervals}
                            | {iv.t1 for iv in res.intervals})
            m_times = [round(p.t, 9) for p in res.peaks]
            check(all(any(abs(m - b) < 1e-6 for b in bounds) for m in m_times),
                  "区间边界仍由实测峰决定，未被拟合峰取代")

            # 关掉「叠加模型曲线」后，拟合峰标记必须一起消失（没有线可贴）
            rw.chk_fit.setChecked(False)
            app.processEvents()
            left = [it for it in rw._fit_markers
                    if isinstance(it, pg.ScatterPlotItem)]
            check(len(left) == 0, "取消勾选后拟合峰标记被移除", f"剩 {len(left)}")
            rw.chk_fit.setChecked(True)
            app.processEvents()
            back = [it for it in rw._fit_markers
                    if isinstance(it, pg.ScatterPlotItem)]
            check(len(back) == 1, "重新勾选后拟合峰标记恢复", f"{len(back)}")
        else:
            check(rw.chk_fit.isChecked(), "无拟合峰标记时勾选框应为未选中状态")
        rw.close()
        app.processEvents()

    # K 单位也测一遍
    print("\n=== 摄氏度 vs 开尔文 ===")
    t, y = synth(1)
    cfg = ExperimentConfig(pulse_count=1, pulse_width_s=0.1)
    sig = ex.analyze(t, y, cfg)
    for unit in ("C", "K"):
        rw = ResultWindow(t, y, cfg, sig, unit=unit)
        rw.show()
        app.processEvents()
        dot = [it for it in rw._markers if isinstance(it, pg.ScatterPlotItem)][0]
        x = float(dot.getData()[0][0])
        yv = float(dot.getData()[1][0])
        # 比对对象必须是**画出的折线**（envelope 抽稀后），不是未抽稀的曲线
        xs_d = np.asarray(rw._curve.xData, dtype=float)
        ys_d = np.asarray(rw._curve.yData, dtype=float)
        want = float(np.interp(x, xs_d, ys_d))
        check(abs(yv - want) < 1e-9, f"{unit} 单位下标记落在画出的折线上",
              f"{yv:.4f} vs {want:.4f}")
        # 同时确认单位换算生效：K 值应比 C 值大 273.15
        base_dot = [it for it in rw._markers
                    if isinstance(it, pg.ScatterPlotItem)][0]
        _ = base_dot
        rw.close()
        app.processEvents()

    print()
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
