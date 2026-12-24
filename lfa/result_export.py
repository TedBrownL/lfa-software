"""把一次实验打包成 ``result_<编号>.zip``。

包内结构（全部在 zip 根目录下，解压即得一个文件夹）::

    result_20261125_183000/
    ├─ raw_AB.csv          原始 A→B 全段数据（未截取）
    ├─ config.json         实验配置 + 分析摘要
    ├─ curve.png           截取并标注后的温升曲线
    └─ 实验结论.md

多脉冲（重复单脉冲）时由 :func:`export_multi` 打包，**按页面**产出::

    result_20261203_201500/
    ├─ page1_full.png/.csv      全窗口（含回温等待），只标注不计算 α/k
    ├─ page2_pulse1.png/.csv    第 1 炮，单脉冲逻辑
    ├─ page3_pulse2.png/.csv    第 2 炮 …
    ├─ pageN_average.png/.csv   平均单峰
    ├─ pageN+1_overlay.png/.csv 叠加页（平均单峰 + 低透明度单脉冲）
    ├─ config.json              配置 + 多脉冲时序 + 各页分析摘要
    └─ 实验结论.md              概览 / 各炮 / 平均，分节

为什么打包而不是散放一个文件夹：将来「分析」页的「导入」按钮只需要
选一个 zip，不必让用户去找目录；也避免用户误改其中某个文件导致
CSV 与标注对不上。
"""

from __future__ import annotations

import csv
import io
import json
import os
import zipfile

import numpy as np

from . import experiment as ex
from .experiment import AnalysisResult, ExperimentConfig
from .timebase import NS, format_wall_iso


def _csv_bytes(t: np.ndarray, temp_c: np.ndarray,
               cfg: ExperimentConfig) -> bytes:
    """原始 AB 段数据。t 为相对时间零点的秒数。"""
    buf = io.StringIO()
    buf.write("# LFA 实验结果 — 原始数据（A→B 全段，未截取）\n")
    buf.write(f"# 实验开始: {cfg.started_at}  结束: {cfg.ended_at}\n")
    buf.write(f"# 时间零点(墙钟): {format_wall_iso(cfg.zero_wall_ns)}"
              if cfg.zero_wall_ns else "# 时间零点: 未记录")
    buf.write("\n")
    buf.write(f"# 零点含义: 电磁铁通电、激光脉冲开始的时刻（板载时间戳换算）\n")
    if cfg.trigger_uncertainty_ms:
        buf.write(f"# 零点不确定度: ±{cfg.trigger_uncertainty_ms:.2f} ms\n")
    buf.write(f"# 样品: {cfg.material or '未填写'}  "
              f"比热容 {cfg.specific_heat:g} J/(kg·K)  "
              f"密度 {cfg.density:g} kg/m³\n")
    buf.write("# 列: t_rel_s(相对时间零点) temp_c\n")

    w = csv.writer(buf)
    w.writerow(["t_rel_s", "temp_c"])
    for i in range(t.size):
        w.writerow([f"{t[i]:.6f}", f"{float(temp_c[i]):.2f}"])
    return buf.getvalue().encode("utf-8-sig")


def _stack_labels(fig, ax, artists, pad_px: float = 6.0, common_y=None):
    """把一组文字标签按**实测包围盒**分层错开，避免互相压叠。

    返回 ``(n_rows, dy_data)``：用了几行、每行在**当前纵轴尺度**下的
    数据坐标抬升量。调用方要用它把纵轴上限抬高，否则最上一行出图幅。

    ``common_y`` 不为 None 时，先把所有标签的锚点抬到这个**共同的** y：
    峰点标签必须这么用。各峰锚在各自峰高上时，峰高单调递增（多脉冲
    余温累积），"峰高差"会把分层抬升量抵消掉——实测 13 炮照旧压叠
    23 px。统一基线之后，行号才是真正决定高度的东西。

    偏移用 ``xytext`` 的**点**坐标加，不用数据坐标：数据坐标的偏移量
    会随 ylim 变化（而下面正要抬高 ylim 给标签让位），点坐标不会。

    为什么按实测宽度分层：多脉冲时横轴被拉长，相邻峰只隔 8 s，
    而 "$M_10$ (72.676 s, 28.56 °C)" 宽 272 px、8 s 只有 178 px——
    横排必然相撞。

    抬升步长必须用**文字框实测高度**（9 pt 在 200 dpi 下约 26 px），
    早期按 13 px 估会留下一半压叠。
    """
    if common_y is not None:
        for a in artists:
            a.xy = (a.xy[0], float(common_y))
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bbs = [a.get_window_extent(renderer=rend) for a in artists]
    if not bbs:
        return 0, 0.0
    rows = ex.label_rows([(b.x0, b.x1) for b in bbs])
    step_px = max(b.height for b in bbs) + pad_px
    inv = ax.transData.inverted()
    y0 = float(inv.transform((0.0, 0.0))[1])
    dy_data = abs(float(inv.transform((0.0, step_px))[1]) - y0)
    # 1 px 折合多少 pt（dpi 换算），把"层间距"换成 xytext 的点偏移
    step_pt = step_px * 72.0 / fig.dpi
    for a, r in zip(artists, rows):
        if not r:
            continue
        dx, dy = a.xyann if a.xyann is not None else (0.0, 0.0)
        a.xyann = (dx, dy + step_pt * r)
    return max(rows) + 1, dy_data


def _clamp_h(fig, ax, pad_px: float = 4.0):
    """把越出坐标区左右边界的文字水平推回去。

    最边上的段标签会撞边：多脉冲时首段 ``AM₁`` 只有 0.69 s，标签居中
    于 t≈0.34 s，而标签本身宽 100 px，左端就伸到纵轴外（实测 171 px
    vs 轴左 180 px）。纵向已有 :func:`_stack_labels` 处理，横向靠这里。
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(rend)
    for a in ax.texts:
        bb = a.get_window_extent(renderer=rend)
        dx = 0.0
        if bb.x1 > axbb.x1 - pad_px:
            dx = (axbb.x1 - pad_px) - bb.x1
        elif bb.x0 < axbb.x0 + pad_px:
            dx = (axbb.x0 + pad_px) - bb.x0
        if dx:
            ox, oy = a.xyann if a.xyann is not None else (0.0, 0.0)
            a.xyann = (ox + dx * 72.0 / fig.dpi, oy)


def _render_png(t: np.ndarray, temp_c: np.ndarray, res: AnalysisResult,
                unit: str, smooth_level: float,
                cfg: ExperimentConfig | None = None,
                width: int = 2400, height: int = 1350,
                thermal=None, overlay=None,
                main_label: str = "温升曲线") -> bytes:
    """用 matplotlib 离屏渲染标注后的曲线（高清、可直接放进论文）。

    为什么不再用 pyqtgraph 的 ImageExporter：它按场景尺寸出图，实测请求
    1800 px 宽只拿到 1333 px，再被拉伸回目标尺寸——这正是"导出的 png 很糊"
    的根源。matplotlib 可以按 dpi 精确出图，还能方便地排图题、图例、
    边距，符合论文插图习惯。

    图上包含：图标题（正上方）、坐标轴标题与单位、图例、峰点标注、
    区间横线（与界面同一套 :func:`lfa.experiment.band_layout`）。

    ``overlay`` 非 None 时（多脉冲叠加页）把各单脉冲以低透明度画在底层，
    主曲线（平均单峰）照常不透明；``main_label`` 用来改图例里主曲线的名字。
    """
    import io as _io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    from .store import envelope
    from .units import KELVIN_OFFSET, unit_symbol

    y = ex.smooth_series(temp_c, smooth_level)
    y_disp = y + KELVIN_OFFSET if unit == "K" else y
    unit_sym = unit_symbol(unit)

    # 中文字体：Windows 自带微软雅黑，缺失时依次退到黑体/宋体
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    dpi = 200
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    # 边距留足：横轴标题与刻度数字曾经叠在一起，就是因为下边距太小。
    # bottom 还要给图下方那行 α/k 脚注留位置（脚注在 y=0.035 的图坐标上）。
    fig.subplots_adjust(left=0.075, right=0.975, top=0.885, bottom=0.175)
    ax = fig.add_subplot(111)

    # 叠加页：各单脉冲以低透明度画在底层（先画，后画的是主曲线）。
    # 透明度取 0.18、线宽 0.9：既看得见各炮散布，又不干扰主曲线。
    ov_lo = ov_hi = None
    if overlay:
        for k, (ot, oy) in enumerate(overlay):
            oy_disp = ex.smooth_series(oy, smooth_level)
            if unit == "K":
                oy_disp = oy_disp + KELVIN_OFFSET
            ox, oyy = envelope(np.asarray(ot, dtype=float), oy_disp,
                               max(120, width // 2))
            if ox.size < 2:
                continue
            ax.plot(ox, oyy, color="#7a7a7a", alpha=0.18, linewidth=0.9,
                    zorder=1, label="各单脉冲" if k == 0 else None)
            if ov_lo is None:
                ov_lo, ov_hi = float(np.min(oyy)), float(np.max(oyy))
            else:
                ov_lo = min(ov_lo, float(np.min(oyy)))
                ov_hi = max(ov_hi, float(np.max(oyy)))

    xs, ys = envelope(t, y_disp, width * 2)
    ax.plot(xs, ys, color="#c0392b", linewidth=1.6, label=main_label,
            zorder=3)

    # 模型预测曲线（虚线）：形状对不上时，这张图自己就把问题说清楚了。
    # 保留 tt_fit/yy_fit 给下面的"拟合峰"标记用：那个标记必须落在**这条虚线**
    # 上，而不是落在实测曲线上。
    tt_fit = yy_fit = None
    if thermal is not None and thermal.fit.ok:
        from . import theory as _th
        tt_fit = np.linspace(max(float(t[0]), 1e-4), float(t[-1]), 1500)
        yy_fit = (_th.theta(tt_fit, thermal.fit.A, thermal.fit.t0,
                            thermal.fit.amp, thermal.fit.t_rise)
                  + thermal.baseline_c)
        if unit == "K":
            yy_fit = yy_fit + KELVIN_OFFSET
        ax.plot(tt_fit, yy_fit, color="#1f6feb", linewidth=1.4,
                linestyle=(0, (6, 4)), label="二维线源模型拟合")

    # 区间数就是标注条数：界面上画几条，导出的图就画几条。
    # 曾经用 min(len, MAX_BANDS) 硬截到 12 条，13 个脉冲的实验导出后
    # 少画两段标注（CSV 与结论里是全的），图和数据对不上。宁可挤一点，
    # 也不能静默丢信息。
    n_rows = len(res.intervals) if (res.ok and res.intervals) else 0

    lo, hi = float(np.min(ys)), float(np.max(ys))
    if ov_lo is not None and ov_hi is not None:
        lo = min(lo, ov_lo)
        hi = max(hi, ov_hi)
    # 模型曲线也框进纵轴——但必须用它**实际画出来的**范围，不能拿 amp 当高度。
    # amp 是温升幅度（Δθ = amp·shape，峰值约 amp/3~1，视 A 而定），
    # 不是绝对温度。早期把 amp+baseline 当 hi，实测把纵轴从 1.9 °C 撑到
    # 59.9 °C，曲线只占 2% 高度，看起来就是一条直线。
    if yy_fit is not None:
        hi = max(hi, float(np.max(yy_fit)))
        lo = min(lo, float(np.min(yy_fit)))
    ylo, yhi, rows = ex.band_layout(lo, hi, n_rows)

    if res.ok:
        px, py = [], []
        # 从**画出的折线**（envelope 抽稀后）插值：标记点必须落在屏幕/图上
        # 那条线上，而不是落在未抽稀的平滑曲线上——两者在峰顶附近可差
        # 0.6% 纵轴跨度（实测 3 脉冲、平滑度 1.0 时 8.6e-3 °C）。
        for p in res.peaks:
            px.append(p.t)
            py.append(float(np.interp(p.t, xs, ys)))
        if px:
            ax.plot(px, py, linestyle="none", marker="o", markersize=8,
                    markerfacecolor="#1f6feb", markeredgecolor="white",
                    markeredgewidth=1.2, label="温度峰点", zorder=5)
            # 标注分层避让。旧办法按序号奇偶抬两档，多脉冲下峰高单调递增
            # （余温累积），峰高差恰好抵消抬升量——实测 13 炮时 M₂/M₃ 的
            # 文字框纵向压了 24 px、M₁₁/M₁₃ 压了 14 px，等于没分开。
            #
            # 现在按**实际文字宽度**分层：同层水平不相交即可并排。
            # 宽度必须真的量出来：中部各峰间距约 8 s ≈ 590 px，而
            # "$M_10$ (72.676 s, 28.56 °C)" 实测宽 272 px，靠字符数粗估
            # 会明显偏小，量出来才知道能不能并排。
            span_y = max(hi - lo, 1e-9)
            # 横轴必须先定下来再量文字位置：量包围盒用的是**当前**坐标变换，
            # 此时 xlim 还是默认值（0~1），量出来的 x 全挤在一起，
            # 分层就会把本该并排的标签叠起来（实测反而多出 5 对压叠）。
            xlo = min(0.0, float(t[0])) - 0.01 * max(
                float(t[-1]) - min(0.0, float(t[0])), 1e-3)
            xhi = float(t[-1]) * 1.01
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            xy_l = []                  # 每个峰的文字锚点：锚在点的哪一侧
            for x, yy in zip(px, py):
                near_right = (x - xlo) / max(xhi - xlo, 1e-9) > 0.82
                xy_l.append(near_right)
            probes = []
            for i, (x, yy) in enumerate(zip(px, py), 1):
                txt = f"$M_{i}$ ({x:.3f} s, {yy:.2f} {unit_sym})"
                # 靠近右边界时把文字翻到点的左侧：否则最后一个峰的标注
                # 会顶出图幅（实测 M₃ 的框右端到 2410 px，图宽 2400）。
                near_right = xy_l[i - 1]
                probes.append(ax.annotate(
                    txt, xy=(x, yy), xytext=(-8, 4) if near_right
                    else (6, 4), textcoords="offset points",
                    ha="right" if near_right else "left",
                    fontsize=9, color="#1f6feb"))
            n_pk_rows, pk_dy = _stack_labels(fig, ax, probes, common_y=hi)
            peak_top = hi + pk_dy * n_pk_rows

        # 拟合曲线的峰：空心标记，只作对照，不参与区间与截取。
        # M 是实测曲线的峰，模型峰与之常不重合（实测最多差 3.7 s），两者
        # 并列画出来，读者能直接判断模型是否复现了这条曲线。
        #
        # 纵坐标取**拟合虚线自身**在该时刻的值，而不是实测曲线上的值：
        # 这个点表达的是"模型认为峰在哪里、有多高"，取别处的值就成了一个
        # 既不属于模型、也不属于实测的混合点。
        if tt_fit is not None:
            fm = float(thermal.fit.t_peak_model)
            if float(tt_fit[0]) <= fm <= float(tt_fit[-1]):
                fy = float(np.interp(fm, tt_fit, yy_fit))
                ax.plot([fm], [fy], linestyle="none", marker="o", markersize=10,
                        markerfacecolor="none", markeredgecolor="#1f6feb",
                        markeredgewidth=1.6, zorder=6,
                        label="模型峰（拟合）")
                ax.annotate(f"拟合峰 ({fm:.3f} s, {fy:.2f} {unit_sym})",
                            xy=(fm, fy), xytext=(6, -12),
                            textcoords="offset points", ha="left",
                            fontsize=9, color="#1f6feb")

        # 区间横线：与界面完全同一套排布（全部同高，分段 + 共享端头）
        if rows:
            y_line = rows[0]                 # 所有横线同高
            span = max(hi - lo, 1e-9)
            tick_h = span * 0.030
            # 虚线向下延伸只到"峰顶之上"为止，不能伸进曲线区。
            # 实测原来伸到 y_line − 0.10·span（≈ 峰顶高度），正好横穿峰点
            # 与曲线，看起来像标注线"插进"了数据里。
            ext_bottom = y_line - tick_h * 2.0

            for iv in res.intervals:
                ax.plot([iv.t0, iv.t1], [y_line, y_line],
                        color="#333333", linewidth=1.3, zorder=4)

            bounds = sorted({float(iv.t0) for iv in res.intervals}
                            | {float(iv.t1) for iv in res.intervals})
            for xx in bounds:
                ax.plot([xx, xx], [y_line - tick_h, y_line + tick_h],
                        color="#333333", linewidth=1.3, zorder=4)
                # 向下的虚线延伸：让人看出这条横线管的是哪段时间
                ax.plot([xx, xx], [ext_bottom, y_line - tick_h],
                        color="#999999", linewidth=0.8,
                        linestyle=(0, (4, 3)), zorder=3)

            # 段标签：先按"标签宽度 ≤ 段宽"决定是否换行，避免文字压到相邻段。
            # M₁B′ 这类尾段往往只有 2 s 宽，一行 "M₁B′  2.1977 s" 的图宽
            # 会超过段宽，和 AM₁ 的标签撞在一起。
            #
            # 但换行并不总够：多脉冲时 AM₁ 只有 0.69 s（≈4 px），任何横排
            # 文字都比它宽（实测 9×67 px 的压叠）。所以最后统一按**实测
            # 宽度**分层——短段标签借用相邻段标签两侧的空白，换一层写。
            band_txts = []
            for iv in res.intervals:
                mid = (iv.t0 + iv.t1) / 2.0
                seg_w = abs(iv.t1 - iv.t0)
                label = f"{_label_tex(iv.label)}  {iv.duration:.4f} s"
                # 粗估：一个字符约 0.6 em，9 pt 在 200 dpi 下约 25 px
                est_px = len(label) * 13
                ax_w_px = ax.get_window_extent().width
                seg_px = ax_w_px * seg_w / (float(t[-1]) * 1.02 - min(0.0, float(t[0])))
                if est_px > seg_px * 0.95:
                    label = f"{_label_tex(iv.label)}\n{iv.duration:.4f} s"
                band_txts.append(ax.annotate(
                    label, xy=(mid, y_line + tick_h * 1.5),
                    xytext=(0, 0), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9,
                    color="#222222", linespacing=1.25))

            n_bd_rows, bd_dy = _stack_labels(fig, ax, band_txts)
            # 多出来的标签行要占地方：纵轴上限相应抬高，否则最上一行出图幅。
            if n_bd_rows > 1:
                yhi = max(yhi, peak_top) + bd_dy * (n_bd_rows - 1)

    ax.set_xlim(min(0.0, float(t[0])) - 0.01 * max(float(t[-1]) - min(0.0, float(t[0])), 1e-3),
                float(t[-1]) * 1.01)
    ax.set_ylim(ylo, yhi)

    # 标签层数多了以后，纵轴留白按"行数 × 行距"估会差出半个文字高
    # （实测 13 炮的 M₁M₂ 标签顶出坐标区 8 px）。这里量一次实际包围盒，
    # 把纵轴上限按**真实溢出像素**补上，最多迭代几次——比估算可靠。
    def _fit_labels():
        nonlocal yhi
        items = [a for a in ax.texts]
        for _ in range(4):
            fig.canvas.draw()
            rend = fig.canvas.get_renderer()
            top = max((a.get_window_extent(renderer=rend).y1 for a in items),
                      default=0.0)
            ax_top = ax.get_window_extent(rend).y1
            over = top - (ax_top - 2.0)
            if over <= 0:
                return
            inv = ax.transData.inverted()
            y_a = float(inv.transform((0.0, 0.0))[1])
            y_b = float(inv.transform((0.0, over))[1])
            yhi += abs(y_b - y_a)
            ax.set_ylim(ylo, yhi)

    _fit_labels()
    _clamp_h(fig, ax)
    ax.set_xlabel("时间 / s（0 = 激光脉冲）", fontsize=12)
    ax.set_ylabel(f"温度 / {unit_sym}", fontsize=12)
    ax.tick_params(labelsize=10)
    # 刻度不要用 1e-3 这种科学计数法，直接给小数
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    # 刻度只落在数据范围内：默认的 MaxNLocator 会在轴端外多给一个刻度，
    # 实测画出 "-2" 与 "12"，两个数字都跑到图幅外（左侧 -49 px）。
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10],
                                          prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10],
                                          prune="both"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(False)

    # 图标题放正上方（论文插图的标准位置）
    title = "温升曲线 — LFA 变温导热系数测量"
    if cfg is not None and cfg.material:
        title += f"（{cfg.material}）"
    fig.suptitle(title, fontsize=14, y=0.965)

    # 图例放在坐标区**上方**、与图题之间：loc="lower right" 会压住曲线
    # （实测衰减段有 639 个采样点落在图例框内）。上方右侧既不遮曲线，
    # 也不与横线标注（在坐标区顶部）相撞。
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="lower right",
                  bbox_to_anchor=(1.0, 1.005), ncol=len(handles),
                  fontsize=9, frameon=False, borderaxespad=0.2)

    # 热物性结果放在图**下方**的脚注区。
    # 原来贴在坐标区左上角（0.015, 0.975），实测与纵轴顶端的刻度标签、
    # 以及"峰顶平台"横线的标注挤在一起。放图外既不遮挡任何要素，
    # 也不占用纵轴空间——纵轴可以专心把曲线撑满。
    if thermal is not None:
        if thermal.ok:
            # α 弃用时不能写 "α = 0.000"：那会被当成测量值引用。
            a_txt = ((f"$\\alpha$ = {thermal.alpha_mm2_s:.3f} ± "
                      f"{thermal.alpha_err * 1e6:.3f} mm$^2$/s")
                     if thermal.alpha_ok else "$\\alpha$ 不可用")
            k_txt = (f"$k$ = {thermal.k_w_mk:.2f} ± {thermal.k_err:.2f} W/(m·K)"
                     if thermal.alpha_ok else "$k$ 不可用")
            txt = (f"{a_txt}     {k_txt}"
                   f"     $\\Delta\\theta_{{peak}}$ = {thermal.dtheta_peak:.3f} °C"
                   f" @ {thermal.t_peak_s:.3f} s")
            if not thermal.trusted:
                txt += "     （模型与曲线存在系统性偏差，见结论）"
            fig.text(0.5, 0.042, txt, ha="center", va="center", fontsize=10.5,
                     color="#1f3b73",
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="#f2f6ff",
                               edgecolor="#b9c9e8", linewidth=0.8))
        else:
            fig.text(0.5, 0.042, "热物性未能计算", ha="center", va="center",
                     fontsize=10, color="#c0392b")

    buf = _io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def export_result(zip_path: str, cfg: ExperimentConfig, res: AnalysisResult,
                  t_all: np.ndarray, temp_all: np.ndarray, unit: str,
                  device_note: str = "", smooth_level: float = 0.0,
                  thermal=None) -> str:
    """写 zip，返回实际写入的文件路径。

    ``thermal`` 为 :class:`lfa.theory.ThermalResult`；为 None 时由本函数
    按 ``cfg`` 自行计算（结果窗口与测试脚本都不必事先算一遍）。
    """
    zip_path = os.path.abspath(zip_path)
    folder = os.path.splitext(os.path.basename(zip_path))[0]

    if thermal is None:
        # 传 res 的峰进去：导出的 PNG 与 json/md 里的 α 必须与图上标的 M
        # 用同一个峰时刻，否则"图上峰在这里、α 按那里算"，读者无从核对。
        peak = None
        if res.ok and res.peaks:
            # 温升 = 绝对温度 − 基线（峰温升，不是峰温度）
            peak = (float(res.peaks[0].t),
                    float(res.peaks[0].temp_c) - float(res.baseline_c))
        thermal = ex.compute_thermal(cfg, t_all, temp_all, peak,
                                     window=res.window)

    # 只把展示窗口内的数据画进图里；CSV 保留 A→B 全段
    if res.window is not None:
        keep = (t_all >= res.window[0]) & (t_all <= res.window[1])
    else:
        keep = np.ones(t_all.size, dtype=bool)
    t_show, y_show = t_all[keep], temp_all[keep]
    if t_show.size < 2:
        t_show, y_show = t_all, temp_all

    png = _render_png(t_show, y_show, res, unit, smooth_level, cfg,
                      thermal=thermal)
    csv_bytes = _csv_bytes(t_all, temp_all, cfg)
    json_text = ex.config_to_json(cfg, res, unit, thermal)
    md_text = ex.build_conclusion(cfg, res, unit, thermal)
    if device_note:
        md_text += f"\n---\n\n采集设备：{device_note}\n"

    os.makedirs(os.path.dirname(zip_path) or ".", exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{folder}/raw_AB.csv", csv_bytes)
        z.writestr(f"{folder}/config.json", json_text.encode("utf-8"))
        z.writestr(f"{folder}/curve.png", png)
        z.writestr(f"{folder}/实验结论.md", md_text.encode("utf-8"))
    return zip_path


def export_multi(zip_path: str, cfg: ExperimentConfig, pulses: list,
                 avg, full, t_all: np.ndarray, temp_all: np.ndarray,
                 unit: str, device_note: str = "",
                 smooth_level: float = 0.0, baseline_c: float = 0.0) -> str:
    """多脉冲（重复单脉冲）的打包：按页面产出 png / csv，一份总配置与总述。

    包内结构（zip 根目录下，解压即得一个文件夹）::

        page1_full.png        全窗口（含回温等待），只标注不计算 α/k
        page1_full.csv        全段原始数据
        page2_pulse1.png      第 1 炮，单脉冲逻辑截取 + 标注 + 拟合
        page2_pulse1.csv      第 1 炮窗口内数据（时间以本炮零点为 0）
        page3_pulse2.png      …
        pageN_average.png     平均单峰（右端取各炮窗口右端最大值，再按自身峰重截 4:1）
        pageN_average.csv     平均单峰数据（窗口内）
        pageN+1_overlay.png   叠加页：平均单峰（不透明）+ 全部单脉冲（低透明度）
        pageN+1_overlay.csv   与平均单峰相同的窗口内数据（叠加页的横轴数据）
        config.json           实验配置 + 各页分析摘要 + 多脉冲时序
        实验结论.md           全窗口概览 / 各单脉冲 / 平均，分节
    """
    from . import multipulse as mp_mod

    zip_path = os.path.abspath(zip_path)
    folder = os.path.splitext(os.path.basename(zip_path))[0]

    entries: list[tuple[str, bytes]] = []

    def add_png(name: str, t, y, res, thermal, title_extra: str = ""):
        cfg_show = cfg
        if title_extra:
            from dataclasses import replace as _replace
            cfg_show = _replace(cfg, material=(cfg.material or "") + title_extra)
        png = _render_png(t, y, res, unit, smooth_level, cfg_show,
                          thermal=thermal)
        entries.append((name, png))

    # ---- 页 1：全窗口 ----
    if full.window is not None:
        lo, hi = full.window
        keep = (t_all >= lo) & (t_all <= hi)
        t_full, y_full = t_all[keep], temp_all[keep]
        if t_full.size < 2:
            t_full, y_full = t_all, temp_all
    else:
        t_full, y_full = t_all, temp_all
    add_png("page1_full.png", t_full, y_full, full, None, "（全窗口）")
    entries.append(("page1_full.csv", _csv_bytes_multi(
        t_all, temp_all, cfg, "全窗口 A→B 全段（未截取）")))

    # ---- 页 2..n+1：各单脉冲 ----
    # 每炮的 p.t/p.temp 是**整段片段**（含脉冲前基线与回温尾巴）。图和 CSV
    # 都只该给 res.window 内的数据，否则导出图上时间轴远长于 4:1 窗口，
    # 与结论里的 AM₁:M₁B′ 对不上。
    for i, p in enumerate(pulses, 1):
        pt, ptemp = ex.clip_window(p.t, p.temp, p.res)
        add_png(f"page{i + 1}_pulse{i}.png", pt, ptemp, p.res, p.thermal,
                f"（脉冲 {i}）")
        entries.append((f"page{i + 1}_pulse{i}.csv", _csv_bytes_multi(
            pt, ptemp, cfg,
            f"脉冲 {i}，窗口内数据（时间以本炮零点为 0）")))

    # ---- 倒数第二页：平均单峰 ----
    n_pages = 2 + len(pulses)
    if avg is not None:
        at, atemp = ex.clip_window(avg.t, avg.temp, avg.res)
        add_png(f"page{n_pages}_average.png", at, atemp, avg.res,
                avg.thermal, "（平均单峰）")
        entries.append((f"page{n_pages}_average.csv", _csv_bytes_multi(
            at, atemp, cfg,
            f"平均单峰：{len(pulses)} 炮按各自零点对齐后逐点平均")))

    # ---- 最后一页：叠加（平均单峰 + 全部单脉冲，低透明度） ----
    if avg is not None:
        n_ov = n_pages + 1
        lo_o, hi_o = float(at[0]), float(at[-1]) if at.size else 0.0
        over = []
        for p in pulses:
            m = (p.t >= lo_o) & (p.t <= hi_o)
            if int(m.sum()) > 1:
                over.append((p.t[m], p.temp[m]))
        cfg_ov = cfg
        from dataclasses import replace as _replace_ov
        cfg_ov = _replace_ov(
            cfg, material=(cfg.material or "") + "（叠加）")
        png_ov = _render_png(at, atemp, avg.res, unit, smooth_level, cfg_ov,
                             thermal=avg.thermal, overlay=over,
                             main_label="平均单峰")
        entries.append((f"page{n_ov}_overlay.png", png_ov))
        entries.append((f"page{n_ov}_overlay.csv", _csv_bytes_multi(
            at, atemp, cfg,
            f"叠加：平均单峰 + {len(pulses)} 条单脉冲（低透明度叠画）")))

    json_text = _config_to_json_multi(cfg, full, pulses, avg, unit, baseline_c)
    md_text = _conclusion_multi(cfg, full, pulses, avg, unit, baseline_c)
    if device_note:
        md_text += f"\n---\n\n采集设备：{device_note}\n"

    os.makedirs(os.path.dirname(zip_path) or ".", exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, blob in entries:
            z.writestr(f"{folder}/{name}", blob)
        z.writestr(f"{folder}/config.json", json_text.encode("utf-8"))
        z.writestr(f"{folder}/实验结论.md", md_text.encode("utf-8"))
    return zip_path


def _csv_bytes_multi(t: np.ndarray, temp_c: np.ndarray,
                     cfg: ExperimentConfig, note: str) -> bytes:
    """多脉冲各页的 CSV。与单脉冲 CSV 同列，只是说明段不同。"""
    buf = io.StringIO()
    buf.write(f"# LFA 多脉冲结果 — {note}\n")
    buf.write(f"# 实验开始: {cfg.started_at}  结束: {cfg.ended_at}\n")
    if cfg.zero_wall_ns:
        buf.write(f"# 时间零点(墙钟): {format_wall_iso(cfg.zero_wall_ns)}\n")
    buf.write(f"# 样品: {cfg.material or '未填写'}  "
              f"比热容 {cfg.specific_heat:g} J/(kg·K)  "
              f"密度 {cfg.density:g} kg/m³\n")
    buf.write("# 列: t_rel_s(相对本页零点) temp_c\n")
    w = csv.writer(buf)
    w.writerow(["t_rel_s", "temp_c"])
    for i in range(t.size):
        w.writerow([f"{t[i]:.6f}", f"{float(temp_c[i]):.2f}"])
    return buf.getvalue().encode("utf-8-sig")


def _analysis_dict(res: AnalysisResult) -> dict:
    return {
        "ok": res.ok,
        "reason": res.reason,
        "delta_t_c": res.delta_t,
        "t_b": res.t_b,
        "window": list(res.window) if res.window else None,
        "window_clamped": res.window_clamped,
        "missing_pulses": res.missing_pulses,
        "peaks": [{"t": p.t, "temp_c": p.temp_c} for p in res.peaks],
        "intervals": [
            {"label": iv.label, "t0": iv.t0, "t1": iv.t1,
             "duration": iv.duration}
            for iv in res.intervals
        ],
    }


def _thermal_dict(thermal) -> dict | None:
    if thermal is None:
        return None
    if not thermal.ok:
        return {"model": "2d-line-source-finite-pulse",
                "ok": False, "reason": thermal.reason}
    return {
        "model": "2d-line-source-finite-pulse",
        "ok": True,
        "alpha_mm2_s": thermal.alpha_mm2_s,
        "alpha_err_mm2_s": thermal.alpha_err * 1e6,
        "alpha_ok": thermal.alpha_ok,
        "k_w_mk": thermal.k_w_mk,
        "k_err_w_mk": thermal.k_err,
        "dtheta_peak_c": thermal.dtheta_peak,
        "t_peak_s": thermal.t_peak_s,
        "t_rise_s": thermal.t_rise_s,
        "noise_c": thermal.noise_c,
        "snr": thermal.snr,
        "plateau_s": list(thermal.t_plateau),
        "baseline_c": thermal.baseline_c,
        "trusted": thermal.trusted,
        "fit": {
            "ok": thermal.fit.ok,
            "good": thermal.fit.good,
            "alpha_mm2_s": thermal.fit.alpha * 1e6,
            "rmse_c": thermal.fit.rmse,
            "rel_rmse": thermal.fit.rel_rmse,
            "t_peak_model_s": thermal.fit.t_peak_model,
            "t_peak_data_s": thermal.fit.t_peak_data,
        },
        "notes": list(thermal.notes),
    }


def _config_to_json_multi(cfg: ExperimentConfig, full, pulses: list, avg,
                          unit: str, baseline_c: float) -> str:
    payload = {
        "format": "lfa-result-multi/1",
        "config": cfg.to_dict(),
        "display": {"temp_unit": unit},
        "multipulse": {
            "baseline_c": baseline_c,
            "n_pulses": len(pulses),
            "zeros_rel_s": [float(z) for z in (cfg.pulse_zeros_rel_s or [])],
            "waits_s": [float(w) for w in (cfg.pulse_waits_s or [])],
        },
        "pages": {
            "full": {"analysis": _analysis_dict(full), "thermal": None},
            "pulses": [
                {"index": p.index, "zero_s": p.zero_s,
                 "wait_s": p.wait_s,
                 "analysis": _analysis_dict(p.res),
                 "thermal": _thermal_dict(p.thermal)}
                for p in pulses
            ],
            "average": (None if avg is None else
                        {"analysis": _analysis_dict(avg.res),
                         "thermal": _thermal_dict(avg.thermal)}),
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _conclusion_multi(cfg: ExperimentConfig, full, pulses: list, avg,
                      unit: str, baseline_c: float) -> str:
    """多脉冲结论：概览 + 每炮 + 平均，分节写清。"""
    usym = "K" if unit == "K" else "°C"
    t_off = 273.15 if unit == "K" else 0.0
    n = len(pulses)
    out = [
        "# LFA 变温导热系数测量 — 多脉冲结果",
        "",
        f"本次实验以**重复单脉冲**的方式打了 {n} 炮：相邻两炮按固定间隔"
        f"{cfg.pulse_gap_s:g} s 执行。各炮按各自的时间零点独立分析。",
        "",
        "## 实验配置",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
        f"| 样品材料 | {cfg.material or '（未填写）'} |",
        f"| 比热容 c_p | {cfg.specific_heat:g} J/(kg·K) |",
        f"| 密度 ρ | {cfg.density:g} kg/m³ |",
        f"| 测温半径 r | {cfg.radius_mm:g} mm |",
        f"| 样品厚度 | {cfg.thickness_mm:g} mm（仅记录） |",
        f"| 表面吸收率 | {cfg.absorptivity:g}（仅记录） |",
        f"| 激光功率 | {cfg.laser_power_w:g} W（仅记录） |",
        f"| 激光脉宽 | {cfg.pulse_width_s:g} s |",
        f"| 脉冲数 | {n} |",
        f"| 脉冲间隔 | {cfg.pulse_gap_s:g} s（固定） |",
        f"| 冷态基线 | {baseline_c + t_off:.3f} {usym} |",
        f"| 开始 | {cfg.started_at or '—'} |",
        f"| 结束 | {cfg.ended_at or '—'} |",
        "",
        "## 各炮时序",
        "",
        "| 炮 | 零点（相对第 1 炮） | 与上一炮间隔 |",
        "| --- | --- | --- |",
    ]
    for p in pulses:
        out.append(f"| {p.index} | {p.zero_s:.3f} s | {p.wait_s:.2f} s |")

    out += ["", "## 全窗口概览", ""]
    if full.ok:
        out.append(f"- 识别到 {len(full.peaks)} 个温度峰，"
                   f"最大温升 {full.delta_t:.2f} °C")
        if full.missing_pulses:
            out.append(f"- ⚠ 配置 {n} 炮，只识别到 {len(full.peaks)} 个峰"
                       f"（缺 {full.missing_pulses} 炮）")
    else:
        out.append(f"- ⚠ {full.reason}")
    out.append("- 全窗口含回温等待段，**不计算 α/k**（二维线源模型只描述"
               "一次脉冲的响应）。")

    out += ["", "## 各炮结果", ""]
    for p in pulses:
        out += [f"### 脉冲 {p.index}", ""]
        out += _single_summary(p.res, p.thermal, usym)
        out += [""]

    if avg is not None:
        out += ["## 平均单峰", "",
                f"{n} 炮按**各自零点**对齐后逐点平均。按零点对齐而不是按峰"
                f"对齐：峰时刻本身就是要测的量，把峰平移到一起会人为抹掉"
                f"峰时刻的散布，反解出的 α 也就不再有物理含义。",
                "",
                "平均曲线的右端取各炮 4:1 窗口右端的最大值，逐点平均时按每条"
                "曲线自己的窗口计入（分母随有效炮数变化）；平均曲线形成后重新"
                "定位峰值，再按 4:1 截取展示窗口。",
                ""]
        out += _single_summary(avg.res, avg.thermal, usym)
        out += [""]
        out += ["**各炮 α 的散布**（用于判断重复性）", ""]
        alphas = [(p.index, p.thermal.alpha_mm2_s)
                  for p in pulses
                  if p.thermal is not None and getattr(p.thermal, "alpha_ok",
                                                       False)]
        if len(alphas) >= 2:
            v = [a for _, a in alphas]
            mean = sum(v) / len(v)
            spread = (max(v) - min(v)) / mean if mean else 0.0
            out.append("| 炮 | α (mm²/s) | 相对平均 |")
            out.append("| --- | --- | --- |")
            for idx, a in alphas:
                out.append(f"| {idx} | {a:.3f} | {(a / mean - 1) * 100:+.1f}% |")
            out.append("")
            out.append(f"极差 / 平均 = {spread * 100:.1f}%。"
                       f"这个数反映重复性：它比单次的 α 误差更能说明"
                       f"「这套装置能不能稳定复现」。")
        else:
            out.append("可用于比较的 α 不足两炮。")

    out += ["", "## 说明", "",
            "- α 由峰时刻反解，k = α·ρ·c_p 与 α 绑定；"
            "激光功率、吸收率、厚度只作记录。",
            "- 全窗口页只作展示，不给出数值结论。",
            ""]
    return "\n".join(out)


def _single_summary(res: AnalysisResult, thermal, usym: str) -> list[str]:
    """一炮的简要结论（各炮与平均页共用）。"""
    out: list[str] = []
    if not res.ok:
        return [f"- ⚠ 该炮未能分析：{res.reason}"]
    out.append(f"- 温升 {res.delta_t:.2f} °C，"
               f"峰 {len(res.peaks)} 个，B = {res.t_b:.3f} s")
    if res.window is not None:
        lo, hi = res.window
        tail = "" if not res.window_clamped else "（⚠ B′ 被截到 B，非 4:1）"
        out.append(f"- 展示窗口 {lo:.3f} – {hi:.3f} s{tail}")
    if thermal is None:
        out.append("- 未计算 α/k")
        return out
    if not thermal.ok:
        out.append(f"- ⚠ α/k 未能计算：{thermal.reason}")
        return out
    if thermal.alpha_ok:
        out.append(f"- α = {thermal.alpha_mm2_s:.3f} ± "
                   f"{thermal.alpha_err * 1e6:.3f} mm²/s")
        out.append(f"- k = {thermal.k_w_mk:.2f} ± {thermal.k_err:.2f} "
                   f"W/(m·K)（= α·ρ·c_p）")
    else:
        out.append("- α 不可用（峰时刻贴近脉宽，反解发散），k 随之不可用")
    if thermal.fit.ok:
        out.append(f"- 曲线拟合（4:1 窗口内）：α = {thermal.fit.alpha * 1e6:.3f} mm²/s，"
                   f"残差 {thermal.fit.rel_rmse * 100:.1f}%，"
                   f"{'可信' if thermal.trusted else '仅作量级参考'}")
    return out


def _label_tex(label: str) -> str:
    """把 ``AM₁`` / ``M₁M₂`` 这类标签转成 matplotlib 数学式。

    微软雅黑没有下标字形（₁₂），直接画会变成方块。matplotlib 的数学字体
    能正确排下标，代价是要用 ``$...$`` 包起来并把下标写成 ``_n``。

    ``AM₁`` → ``$A M_1$``；``M₁B′`` → ``$M_1 B'$``；``M₁M₂`` → ``$M_1 M_2$``

    **连续的下标数字必须合并成一个整体**（``M₉M₁₀`` → ``M_9 M_{10}``）。
    早期逐字符转换，两位数下标会写成 ``M_9M_1_0``，matplotlib 报
    ``Double subscript`` —— 9 炮以上的导出直接崩掉（实测 13 炮必现）。
    """
    sup = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    digits = set("₀₁₂₃₄₅₆₇₈₉")
    out: list[str] = []
    i = 0
    n = len(label)
    while i < n:
        ch = label[i]
        if ch in digits:
            # 把连续的下标数字一次性收齐
            j = i
            while j < n and label[j] in digits:
                j += 1
            num = label[i:j].translate(sup)
            out.append(f"_{{{num}}}" if len(num) > 1 else f"_{num}")
            i = j
            continue
        if ch == "′":                        # 撇号用数学式里的 prime
            out.append("'")
        elif ch == "A":
            out.append("A ")
        else:
            out.append(ch)
        i += 1
    return "$" + "".join(out).rstrip() + "$"


def load_result(zip_path: str) -> dict:
    """读取 zip（供将来「分析」页使用）。返回 {'config','analysis','csv','md'}。"""
    import json

    out: dict = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for n in names:
            base = os.path.basename(n)
            if base == "config.json":
                out["config"] = json.loads(z.read(n).decode("utf-8"))
            elif base == "raw_AB.csv":
                out["csv"] = z.read(n)
            elif base.endswith(".md"):
                out["md"] = z.read(n).decode("utf-8")
            elif base == "curve.png":
                out["png"] = z.read(n)
    return out


__all__ = ["export_result", "load_result", "NS"]
