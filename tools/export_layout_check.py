"""导出图布局的全场景检查：单峰/多峰、°C/K、有无模型拟合。

对每种情形渲染真实 _render_png，断言：
  1. 任意两个文字/图例框不重叠；
  2. 文字不越出图幅；
  3. 曲线占纵轴比例 > 40%（防止纵轴被撑大）；
  4. 峰点纵坐标严格等于曲线值（标记落在线上）。
"""
from __future__ import annotations

import csv
import io
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib                                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.figure                                              # noqa: E402
import matplotlib.text                                                # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg            # noqa: E402

from lfa import experiment as ex                                      # noqa: E402
from lfa import result_export as rx                                   # noqa: E402

ZIP = os.path.join(ROOT, "data", "result_realshot.zip")
FAILS: list[str] = []


def load_real():
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        rows = [r for r in csv.reader(
            io.StringIO(z.read(name).decode("utf-8-sig")))
            if r and not r[0].startswith("#")]
    head = rows[0]
    a = np.array(rows[1:], dtype=float)
    return a[:, head.index("t_rel_s")], a[:, head.index("temp_c")]


t, y = load_real()


def synth_multi(n_pulse: int = 3, gap_s: float = 30.0):
    """合成多次独立脉冲：脉冲间隔足够长，前一次的温升已明显衰减。

    间隔为什么取 30 s 而不是 6 s、也不是刚够的 20 s：
      * 6 s：前一次的余温还没落下去，几次脉冲叠加成一条**单调上升**的曲线，
        那种曲线本来就没有峰谷，只能算一个峰——用它测"多峰识别"是无效的。
      * 20 s：谷深恰好等于 _has_valley 的 30% 判据（实测跌 0.302），
        噪声一动就点不过去，属于"卡在阈值上"的用例，不适合当回归基线。
      * 30 s：谷深跌 0.45，判据有余量，测的是真实能力而不是边界。
    """
    import lfa.theory as th
    a, _ = th.alpha_from_tpeak(9.5e-3, 9.32, 0.5, 0.0)
    A = 9.5e-3 ** 2 / (4 * a)
    t_end = 4.0 + gap_s * n_pulse
    tt = np.arange(-0.5, t_end, 1.0 / 6400.0)
    d = np.zeros_like(tt)
    for k in range(n_pulse):
        t0k = 4.0 + gap_s * k
        seg = th.shape(tt - t0k, A, 0.5, 0.0)
        seg[tt < t0k] = 0.0
        d = np.maximum(d, seg)
    d = d / np.max(d)
    rng = np.random.default_rng(1)
    return tt, 26.7 + d + rng.normal(0, 0.10, tt.size)


def check_case(name: str, tt, yy, cfg, unit: str,
               expect_peaks: int | None = None) -> None:
    res = ex.analyze(tt, yy, cfg)
    thr = ex.compute_thermal(cfg, tt, yy)
    keep = ((tt >= res.window[0]) & (tt <= res.window[1])
            if res.window else np.ones(tt.size, bool))
    cap: dict = {}
    orig = matplotlib.figure.Figure.savefig

    def spy(self, *aa, **kw):
        cap["fig"] = self
        return orig(self, *aa, **kw)

    matplotlib.figure.Figure.savefig = spy
    try:
        rx._render_png(tt[keep], yy[keep], res, unit, 0.5, cfg, thermal=thr)
    finally:
        matplotlib.figure.Figure.savefig = orig

    fig = cap["fig"]
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    W, H = (int(v) for v in fig.canvas.get_width_height())
    ax = fig.axes[0]

    items = []
    lg = ax.get_legend()
    leg_texts = set(id(a) for a in lg.get_texts()) if lg is not None else set()
    for art in fig.findobj(matplotlib.text.Text):
        if not art.get_visible() or not art.get_text().strip():
            continue
        # 图例自身的文字必然落在图例框内，不算重叠
        if id(art) in leg_texts:
            continue
        items.append((art.get_text()[:20], art))
    if lg is not None:
        items.append(("legend", lg))

    boxes = {}
    for nm, art in items:
        try:
            bb = art.get_window_extent(ren)
        except Exception:                                         # noqa: BLE001
            continue
        if bb.width > 0 and bb.height > 0:
            boxes[nm] = (bb.x0, bb.y0, bb.x1, bb.y1)

    # 1) 重叠
    names = list(boxes)
    n_ov = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a0, b0 = boxes[names[i]], boxes[names[j]]
            ox = min(a0[2], b0[2]) - max(a0[0], b0[0])
            oy = min(a0[3], b0[3]) - max(a0[1], b0[1])
            if ox > 1 and oy > 1:
                n_ov += 1
                print(f"    重叠 {names[i]!r} × {names[j]!r} {ox:.0f}×{oy:.0f}px")
    # 2) 越界
    n_out = 0
    for nm_o, b in boxes.items():
        if b[0] < -1 or b[1] < -1 or b[2] > W + 1 or b[3] > H + 1:
            n_out += 1
            print(f"    越界 {nm_o!r}: ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f}) 图幅 {W}x{H}")
    # 3) 纵轴利用率
    sm = ex.smooth_series(yy, 0.5)[keep]
    ylim = ax.get_ylim()
    frac = (np.max(sm) - np.min(sm)) / (ylim[1] - ylim[0])
    # 4) 标记是否在线上：必须对照**画出的折线**，而不是分析时存的 p.temp_c
    #    （后者是 level=0.5 的定值；导出用的平滑度由滑条决定，两者不同）。
    off = 0.0
    off_fit = 0.0
    marker_pts = [ln for ln in ax.lines
                  if ln.get_marker() in ("o", "O") and ln.get_linestyle() == "None"]
    line_xy = None
    fit_xy = None
    for ln in ax.lines:
        xd, yd = ln.get_data()
        if len(xd) > 100:
            if ln.get_linestyle() in ("-", "None"):
                if line_xy is None:
                    line_xy = (np.asarray(xd, float), np.asarray(yd, float))
            elif fit_xy is None:
                fit_xy = (np.asarray(xd, float), np.asarray(yd, float))
    for ln in marker_pts:
        hollow = ln.get_markerfacecolor() in ("none", "None")
        ref = fit_xy if hollow else line_xy
        if ref is None:
            continue
        mx, my = ln.get_data()
        for xv, yv in zip(mx, my):
            v = float(np.interp(xv, ref[0], ref[1]))
            d = abs(float(yv) - v)
            if hollow:
                off_fit = max(off_fit, d)
            else:
                off = max(off, d)
    if not marker_pts:
        print("    (未找到标记点，跳过贴线检查)")

    ok = (n_ov == 0 and n_out == 0 and frac > 0.40 and off < 1e-9
          and off_fit < 1e-9)
    if expect_peaks is not None and len(res.peaks) != expect_peaks:
        ok = False
        print(f"    期望 {expect_peaks} 个峰，实际 {len(res.peaks)} 个")
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: 峰 {len(res.peaks)} 个，"
          f"重叠 {n_ov}，越界 {n_out}，曲线占纵轴 {frac * 100:.0f}%，"
          f"标记偏离 {off:.1e} °C，拟合峰偏离 {off_fit:.1e} °C")
    if not ok:
        FAILS.append(name)


print("=" * 78)
print("导出图布局的全场景检查")
print("=" * 78)

base = dict(radius_mm=9.5, thickness_mm=2.0, pulse_width_s=0.5,
            laser_power_w=10.0)
check_case("真机单峰 °C", t, y, ex.ExperimentConfig(material="不锈钢",
                                                pulse_count=1, **base), "C")
check_case("真机单峰 K", t, y, ex.ExperimentConfig(material="不锈钢",
                                               pulse_count=1, **base), "K")
tm, ym = synth_multi(3)
check_case("合成三脉冲 °C", tm, ym, ex.ExperimentConfig(material="铜",
                                                 pulse_count=3, **base), "C",
           expect_peaks=3)
tm5, ym5 = synth_multi(5)
check_case("合成五脉冲 °C", tm5, ym5, ex.ExperimentConfig(material="铝",
                                                 pulse_count=5, **base), "C",
           expect_peaks=5)
# 材料名很长，检验图题不被裁
check_case("长材料名", t, y, ex.ExperimentConfig(
    material="304不锈钢（固溶处理，厚度2.0mm）", pulse_count=1, **base), "C")

print()
print("=" * 78)
print("全部通过" if not FAILS else f"失败：{', '.join(FAILS)}")
print("=" * 78)
sys.exit(1 if FAILS else 0)
