"""把一次实验打包成 ``result_<编号>.zip``。

包内结构（全部在 zip 根目录下，解压即得一个文件夹）::

    result_20261125_183000/
    ├─ raw_AB.csv          原始 A→B 全段数据（未截取）
    ├─ config.json         实验配置 + 分析摘要
    ├─ curve.png           截取并标注后的温升曲线
    └─ 实验结论.md

为什么打包而不是散放一个文件夹：将来「分析」页的「导入」按钮只需要
选一个 zip，不必让用户去找目录；也避免用户误改其中某个文件导致
CSV 与标注对不上。
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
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


def _render_png(t: np.ndarray, temp_c: np.ndarray, res: AnalysisResult,
                unit: str, smooth_level: float,
                cfg: ExperimentConfig | None = None,
                width: int = 2400, height: int = 1350,
                thermal=None) -> bytes:
    """用 matplotlib 离屏渲染标注后的曲线（高清、可直接放进论文）。

    为什么不再用 pyqtgraph 的 ImageExporter：它按场景尺寸出图，实测请求
    1800 px 宽只拿到 1333 px，再被拉伸回目标尺寸——这正是"导出的 png 很糊"
    的根源。matplotlib 可以按 dpi 精确出图，还能方便地排图题、图例、
    边距，符合论文插图习惯。

    图上包含：图标题（正上方）、坐标轴标题与单位、图例、峰点标注、
    区间横线（与界面同一套 :func:`lfa.experiment.band_layout`）。
    """
    import io as _io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    from .store import envelope

    y = ex.smooth_series(temp_c, smooth_level)
    y_disp = y + 273.15 if unit == "K" else y
    unit_sym = "K" if unit == "K" else "°C"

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

    xs, ys = envelope(t, y_disp, width * 2)
    ax.plot(xs, ys, color="#c0392b", linewidth=1.6, label="温升曲线")

    # 模型预测曲线（虚线）：形状对不上时，这张图自己就把问题说清楚了。
    if thermal is not None and thermal.fit.ok:
        from . import theory as _th
        tt = np.linspace(max(float(t[0]), 1e-4), float(t[-1]), 1500)
        yy = (_th.theta(tt, thermal.fit.A, thermal.fit.t0, thermal.fit.amp,
                        thermal.fit.t_rise)
              + thermal.baseline_c)
        if unit == "K":
            yy = yy + 273.15
        ax.plot(tt, yy, color="#1f6feb", linewidth=1.4,
                linestyle=(0, (6, 4)), label="二维线源模型拟合")

    n_rows = 0
    if res.ok and res.intervals:
        n_rows = min(len(res.intervals), ex.MAX_BANDS)

    lo, hi = float(np.min(ys)), float(np.max(ys))
    # 模型曲线也框进纵轴——但必须用它**实际画出来的**范围，不能拿 amp 当高度。
    # amp 是温升幅度（Δθ = amp·shape，峰值约 amp/3~1，视 A 而定），
    # 不是绝对温度。早期把 amp+baseline 当 hi，实测把纵轴从 1.9 °C 撑到
    # 59.9 °C，曲线只占 2% 高度，看起来就是一条直线。
    if thermal is not None and thermal.fit.ok:
        from . import theory as _th_fit
        tt_fit = np.linspace(max(float(t[0]), 1e-4), float(t[-1]), 1500)
        yy_fit = (_th_fit.theta(tt_fit, thermal.fit.A, thermal.fit.t0,
                                thermal.fit.amp, thermal.fit.t_rise)
                  + thermal.baseline_c)
        if unit == "K":
            yy_fit = yy_fit + 273.15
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
            # 标注高度错开：相邻两个峰的峰顶高度往往只差几 mK，文字框会互相
            # 叠上（实测 M₄ 与 M₅ 的框重叠 161×26 px）。按序号奇偶把文字
            # 抬到两档不同的高度，横向再近也不会碰到。
            span_y = max(hi - lo, 1e-9)
            for i, (x, yy) in enumerate(zip(px, py), 1):
                # 用 mathtext 写下标：微软雅黑没有 ₁₂ 这些字形，
                # 直接写会渲染成方块。$M_1$ 由 matplotlib 的数学字体排。
                txt = f"$M_{i}$ ({x:.3f} s, {yy:.2f} {unit_sym})"
                # 靠近右边界时把文字翻到点的左侧：否则最后一个峰的标注
                # 会顶出图幅（实测 M₃ 的框右端到 2410 px，图宽 2400）。
                x0, x1 = ax.get_xlim()
                near_right = (x - x0) / max(x1 - x0, 1e-9) > 0.82
                # 奇偶两档：偶数号抬高一档（数据坐标里的固定高度差）。
                #
                # 两档的间距必须大于**一个文字行高**，否则贴着看仍然重叠：
                # 实测 5 脉冲时 M₅ 靠近右边界、文字翻到左侧（宽 283 px），
                # 与 M₄ 的框横向交叠 161 px，而原来的 0.043 跨度 ≈ 41 px
                # 只比 27 px 的行高多出十几像素，噪声一来就压上 2 px。
                # 抬到 0.075 跨度后净空约 33 px。
                lift = span_y * (0.075 if i % 2 == 0 else 0.012)
                ax.annotate(
                    txt, xy=(x, yy + lift),
                    xytext=(-8, 4) if near_right else (6, 4),
                    textcoords="offset points",
                    ha="right" if near_right else "left",
                    fontsize=9, color="#1f6feb")

        # 拟合曲线的峰：空心标记，只作对照，不参与区间与截取。
        # M 是实测曲线的峰，模型峰与之常不重合（实测最多差 3.7 s），两者
        # 并列画出来，读者能直接判断模型是否复现了这条曲线。
        if thermal is not None and thermal.fit.ok:
            fm = float(thermal.fit.t_peak_model)
            if float(t[0]) <= fm <= float(t[-1]):
                fy = float(np.interp(fm, xs, ys))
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

            for iv in res.intervals[:len(rows)]:
                ax.plot([iv.t0, iv.t1], [y_line, y_line],
                        color="#333333", linewidth=1.3, zorder=4)

            bounds = sorted({float(iv.t0) for iv in res.intervals[:len(rows)]}
                            | {float(iv.t1) for iv in res.intervals[:len(rows)]})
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
            for iv in res.intervals[:len(rows)]:
                mid = (iv.t0 + iv.t1) / 2.0
                seg_w = abs(iv.t1 - iv.t0)
                label = f"{_label_tex(iv.label)}  {iv.duration:.4f} s"
                # 粗估：一个字符约 0.6 em，9 pt 在 200 dpi 下约 25 px
                est_px = len(label) * 13
                ax_w_px = ax.get_window_extent().width
                seg_px = ax_w_px * seg_w / (float(t[-1]) * 1.02 - min(0.0, float(t[0])))
                if est_px > seg_px * 0.95:
                    label = f"{_label_tex(iv.label)}\n{iv.duration:.4f} s"
                ax.text(mid, y_line + tick_h * 1.5, label,
                        ha="center", va="bottom", fontsize=9,
                        color="#222222", linespacing=1.25)

    ax.set_xlim(min(0.0, float(t[0])) - 0.01 * max(float(t[-1]) - min(0.0, float(t[0])), 1e-3),
                float(t[-1]) * 1.01)
    ax.set_ylim(ylo, yhi)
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
            txt = (f"{a_txt}     "
                   f"$k$ = {thermal.k_w_mk:.2f} ± {thermal.k_err:.2f} W/(m·K)"
                   f"{'' if thermal.alpha_ok else '（量级参考）'}"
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
        thermal = ex.compute_thermal(cfg, t_all, temp_all)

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


def _sub(i: int) -> str:
    return str(i).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def _label_tex(label: str) -> str:
    """把 ``AM₁`` / ``M₁M₂`` 这类标签转成 matplotlib 数学式。

    微软雅黑没有下标字形（₁₂），直接画会变成方块。matplotlib 的数学字体
    能正确排下标，代价是要用 ``$...$`` 包起来并把下标写成 ``_n``。

    ``AM₁`` → ``$A M_1$``；``M₁B′`` → ``$M_1 B'$``；``M₁M₂`` → ``$M_1 M_2$``
    """
    sup = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    out = []
    i = 0
    while i < len(label):
        ch = label[i]
        if ch in "₀₁₂₃₄₅₆₇₈₉":
            out.append("_" + ch.translate(sup))
        elif ch == "′":                      # 撇号用数学式里的 prime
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
