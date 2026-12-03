"""用代码生成中期汇报用的实验装置设计图（三联图）。

为什么用画而不是拍照：中期汇报需要"元件齐全、逻辑清楚"的示意，照片里
线缆会互相遮挡，且此刻设备不在手边。

三张图各自回答一个问题：

* ``fig1_system.png``   系统由哪些部件构成、它们之间是什么关系（光路 / 控制 / 数据）
* ``fig2_timeline.png`` 时间零点为什么可信：从"按键"到"出光"之间发生了什么，
                        以及为什么零点取板载 ``micros()`` 而不是电脑发命令的时刻
* ``fig3_geometry.png`` 测温几何与所得曲线：光斑、测温半径 r、样品厚度 d 如何
                        进入二维线源模型

排版不靠肉眼：画完后用渲染器取每个文字框的实际边界，检查互不重叠、也不越界，
不满足就直接报错（见 :func:`verify_no_overlap`）。

用法：
    QT_QPA_PLATFORM=offscreen python docs/figures/make_figures.py
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
from matplotlib.patches import (Circle, FancyArrowPatch,           # noqa: E402
                                FancyBboxPatch, Rectangle, Wedge)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.dirname(os.path.abspath(__file__))

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 配色：光路红、控制蓝、数据绿、机械灰
C_LASER = "#c0392b"
C_CTRL = "#1f6feb"
C_DATA = "#1a7f37"
C_MECH = "#6b7280"
C_FILL = "#f8fafc"

# (方框 patch, 框内文字列表, 名称)：用于检查文字是否溢出框外
BOX_PAIRS: list[tuple] = []


def box(ax, x, y, w, h, title, sub="", edge=C_CTRL, fill=C_FILL, fs=10.5, lw=1.4):
    """画一个圆角方框 + 标题（+ 可选副标题），返回文字对象列表。"""
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
        linewidth=lw, edgecolor=edge, facecolor=fill, zorder=2)
    ax.add_patch(patch)
    cx, cy = x + w / 2, y + h / 2
    if sub:
        t1 = ax.text(cx, cy + h * 0.16, title, ha="center", va="center",
                     fontsize=fs, color="#111827", zorder=3, weight="600")
        t2 = ax.text(cx, cy - h * 0.20, sub, ha="center", va="center",
                     fontsize=fs - 1.6, color="#4b5563", zorder=3)
        out = [t1, t2]
    else:
        out = [ax.text(cx, cy, title, ha="center", va="center", fontsize=fs,
                       color="#111827", zorder=3, weight="600")]
    BOX_PAIRS.append((patch, out, f"{title}/{sub}" if sub else title))
    return out


def arrow(ax, p0, p1, color=C_MECH, lw=1.5, style="-|>", ls="-", rad=0.0,
          label="", lfs=8.6, loff=(0, 0), lcolor=None):
    """带箭头的连线；label 画在两点中点（可偏移）。"""
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=13, linewidth=lw,
        color=color, linestyle=ls, shrinkA=2, shrinkB=2, zorder=1,
        connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (p0[0] + p1[0]) / 2 + loff[0], (p0[1] + p1[1]) / 2 + loff[1]
        return ax.text(mx, my, label, ha="center", va="center", fontsize=lfs,
                       color=lcolor or color, zorder=4,
                       bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                 ec="none", alpha=0.92))
    return None


# --------------------------------------------------------------------------
# 图 1：系统组成
# --------------------------------------------------------------------------

def fig1():
    fig, ax = plt.subplots(figsize=(11.0, 6.22))
    ax.set_xlim(0, 152)
    ax.set_ylim(0, 88)
    ax.axis("off")
    texts = []

    # ---- 光路行（上）----
    texts += box(ax, 4, 68, 34, 15, "1064 nm 连续激光器", "MIL-V-1064  CW",
                 edge=C_LASER, fs=11)
    # 光束
    ax.add_patch(FancyArrowPatch((38, 75.5), (116, 75.5),
                                 arrowstyle="-|>", mutation_scale=15,
                                 linewidth=2.6, color=C_LASER, zorder=1))
    texts.append(ax.text(74, 78.6, "激光束", ha="center", va="bottom",
                         fontsize=9.5, color=C_LASER))

    # 挡片
    ax.add_patch(Rectangle((61.4, 68.5), 1.8, 14, facecolor="#374151",
                           edgecolor="#111827", zorder=3))
    texts.append(ax.text(62.3, 84.2, "挡片", ha="center", va="bottom",
                         fontsize=9.5, color="#111827"))

    # 样品 + 样品架
    ax.add_patch(Rectangle((116.5, 67), 2.6, 17, facecolor="#dbeafe",
                           edgecolor="#1e40af", linewidth=1.6, zorder=3))
    texts.append(ax.text(117.8, 85.4, "样品", ha="center", va="bottom",
                         fontsize=9.5, color="#1e40af"))
    ax.add_patch(Rectangle((111, 63), 13.5, 23, facecolor="none",
                           edgecolor="#9ca3af", linestyle=(0, (5, 3)),
                           linewidth=1.3, zorder=2))
    ax.add_patch(Circle((117.8, 75.5), 1.15, facecolor=C_LASER,
                        edgecolor="none", alpha=0.85, zorder=4))
    texts.append(ax.text(117.8, 60.2, "圆形样品架（样品厚 d）",
                         ha="center", va="top", fontsize=9, color="#6b7280"))

    # 测温仪 + 视线
    texts += box(ax, 128, 30, 21, 14, "红外测温仪", "Optris CT4ML",
                 edge=C_DATA, fs=11)
    ax.add_patch(FancyArrowPatch((132, 44.5), (119.2, 70.0),
                                 arrowstyle="<|-|>", mutation_scale=11,
                                 linewidth=1.2, color=C_DATA,
                                 linestyle=(0, (4, 3)), zorder=1))
    texts.append(ax.text(128.6, 52.5, "视场落点\n半径 r", ha="center",
                         va="center", fontsize=9, color=C_DATA))

    # ---- 执行行（中）----
    texts += box(ax, 44, 47, 16, 12, "推拉电磁铁", "行程 → 挡片",
                 edge=C_MECH, fs=10.5)
    arrow(ax, (52, 59.4), (57.5, 66.5), color=C_MECH, label="推/拉",
          loff=(-5.0, 0.4))

    texts += box(ax, 22, 47, 16, 12, "继电器模块", "COM / NO",
                 edge=C_CTRL, fs=10.5)
    arrow(ax, (38.4, 53), (43.4, 53), color=C_CTRL, label="通断",
          loff=(0, 2.2))

    # ---- 控制行（下）----
    texts += box(ax, 19.5, 27, 20.5, 12, "Arduino UNO R3", "固件 v1.0",
                 edge=C_CTRL, fs=9.6)
    arrow(ax, (30, 39.4), (30, 46.4), color=C_CTRL, label="D7",
          loff=(3.6, 0))

    texts += box(ax, 22, 6, 16, 12, "上位机 PC", "LFA 测量软件",
                 edge=C_CTRL, fs=10.5)
    arrow(ax, (28.4, 18.4), (28.4, 26.4), color=C_CTRL,
          label="USB 串口", loff=(9.4, 0))

    # PC → 测温仪（数据）
    ax.plot([40.6, 138.5], [12, 12], color=C_DATA, linewidth=1.5,
            linestyle="-", zorder=1)
    ax.plot([138.5, 138.5], [12, 29.4], color=C_DATA, linewidth=1.5, zorder=1)
    arrow(ax, (138.5, 20.5), (138.5, 29.4), color=C_DATA)
    texts.append(ax.text(88, 9.2, "USB 虚拟串口：温度数据流（约 6.5 kHz）",
                         ha="center", va="center", fontsize=9.5, color=C_DATA,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                   ec="none")))

    # ---- 图例 / 说明 ----
    lg = [(C_LASER, "光路"), (C_CTRL, "控制"), (C_DATA, "数据"), (C_MECH, "机械")]
    for i, (c, name) in enumerate(lg):
        x = 88 + i * 14
        ax.plot([x, x + 5], [48.5, 48.5], color=c, linewidth=2.4)
        texts.append(ax.text(x + 6, 48.5, name, ha="left", va="center",
                             fontsize=9.5, color=c))

    texts.append(ax.text(44, 42.5,
                         "控制链：PC → USB → UNO(D7) → 继电器 → 电磁铁 → 挡片\n"
                         "零点取 UNO 记录的通电瞬间（板载 micros），不含 USB 延迟",
                         ha="left", va="top", fontsize=9, color="#374151",
                         linespacing=1.7))

    ax.set_title("", pad=2)
    return fig, texts


# --------------------------------------------------------------------------
# 图 2：时间零点链
# --------------------------------------------------------------------------

def fig2():
    fig = plt.figure(figsize=(11.0, 5.93))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.42,
                          left=0.06, right=0.975, top=0.88, bottom=0.10)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")
    texts = []

    # 延迟链（上方一行方块）
    chain = [
        ("按下「开始实验」", 2),
        ("PC 发 PULL 命令", 21),
        ("USB 传输 ~5 ms", 40),
        ("固件置 D7 高电平", 59),
        ("继电器吸合", 77),
    ]
    for i, (name, x) in enumerate(chain):
        w = 17 if i in (0, 2, 3) else 17
        texts += box(ax, x, 21, w, 9, name, "", edge=C_CTRL, fs=9.6, lw=1.2)
        if i < len(chain) - 1:
            nx = chain[i + 1][1]
            arrow(ax, (x + w + 0.5, 25.5), (nx - 0.5, 25.5), color=C_CTRL, lw=1.2)
    texts += box(ax, 77, 8, 17, 9, "挡片移开", "光到达样品", edge=C_MECH, fs=9.6,
                 lw=1.2)
    arrow(ax, (85.5, 20.5), (85.5, 17.5), color=C_MECH, lw=1.2)

    # 零点标记
    ax.plot([62, 62], [4, 31], color=C_LASER, linewidth=1.8,
            linestyle=(0, (4, 3)), zorder=1)
    texts.append(ax.text(62, 2.2, "时间零点 t = 0\n（板载 micros 时刻）",
                         ha="center", va="bottom", fontsize=9.6, color=C_LASER,
                         linespacing=1.5))

    texts.append(ax.text(2, 2.0,
                         "零点不取「发命令的时刻」：USB 传输 +\n"
                         "固件轮询约 5 ms，占 100 ms 脉冲的 5%，\n"
                         "且无法事后察觉。改用板载时间戳后\n"
                         "只残余上下行不对称的 ±0.05 ms。",
                         ha="left", va="bottom", fontsize=8.6, color="#374151",
                         linespacing=1.5))

    ax.set_title("", pad=2)

    # 下方：温度曲线与时间轴
    bx.set_xlim(-0.35, 2.6)
    bx.set_ylim(-0.15, 1.22)

    fs = 4000.0
    t = np.arange(int(3.0 * fs)) / fs - 0.35
    from lfa import theory as th

    a, _ = th.alpha_from_tpeak(0.010, 0.62, 0.1, 0.0)
    A = 0.010 ** 2 / (4 * a)
    d = th.shape(t, A, 0.1, 0.006)
    d = d / np.max(d)
    bx.plot(t, d, color=C_LASER, linewidth=2.0, zorder=3)
    bx.axhline(0, color="#d1d5db", linewidth=0.9, zorder=1)

    # 区域填充：基线 / 脉冲 / 峰
    bx.axvspan(-0.35, 0.0, color="#dbeafe", alpha=0.55, zorder=0)
    bx.axvspan(0.0, 0.1, color="#fee2e2", alpha=0.75, zorder=0)
    bx.text(-0.175, 1.15, "预热基线\n600 ms", ha="center", va="center",
            fontsize=8.8, color="#1e40af", linespacing=1.4)
    bx.annotate("脉宽 0.1 s", xy=(0.05, 1.02), xytext=(0.36, 1.14),
                fontsize=8.8, color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9))

    # 零点竖线
    bx.axvline(0, color=C_CTRL, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
    bx.annotate("t = 0（出光）", xy=(0, 0.02), xytext=(0.16, 0.16),
                fontsize=9.4, color=C_CTRL,
                arrowprops=dict(arrowstyle="->", color=C_CTRL, lw=1.2))

    # 峰标记
    ip = int(np.argmax(d))
    tp, dp = t[ip], d[ip]
    bx.plot([tp], [dp], marker="o", markersize=8, markerfacecolor="#1f6feb",
            markeredgecolor="white", markeredgewidth=1.2, zorder=5)
    bx.annotate(f"峰 M（t = {tp:.2f} s）", xy=(tp, dp), xytext=(tp + 0.22, dp + 0.10),
                fontsize=9.6, color="#1f6feb",
                arrowprops=dict(arrowstyle="->", color="#1f6feb", lw=1.1))
    bx.annotate("", xy=(tp, dp - 0.06), xytext=(0, dp - 0.06),
                arrowprops=dict(arrowstyle="<|-|>", color="#6b7280", lw=1.1))
    bx.text(tp / 2, dp - 0.115, f"AM = {tp:.2f} s", ha="center", va="top",
            fontsize=9, color="#6b7280")

    bx.set_xlabel("相对时间零点 / s", fontsize=11)
    bx.set_ylabel("归一化温升 Δθ / Δθ$_{max}$", fontsize=11)
    bx.set_title("同一份数据：零点前是本底基线，零点后是脉冲加热与冷却", fontsize=11.5,
                 pad=8)
    bx.grid(False)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.tick_params(labelsize=9.5)
    return fig, texts + list(bx.texts)


# --------------------------------------------------------------------------
# 图 3：测温几何与所得曲线
# --------------------------------------------------------------------------

def fig3():
    fig = plt.figure(figsize=(11.0, 5.36))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.22,
                          left=0.05, right=0.975, top=0.86, bottom=0.11)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])
    texts = []

    # ---- 左：俯视几何 ----
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.35, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(Circle((0, 0), 1.28, facecolor="#eef2f7",
                        edgecolor="#94a3b8", linewidth=1.6))
    ax.text(0, -1.16, "样品（圆形，直径约 25 mm）", ha="center", va="center",
            fontsize=9.2, color="#475569")
    texts.append(ax.texts[-1])

    # 光斑
    ax.add_patch(Circle((0, 0), 0.155, facecolor=C_LASER, alpha=0.85,
                        edgecolor="#7f1d1d", linewidth=1.0, zorder=3))
    texts.append(ax.text(0.0, 0.24, "激光光斑", ha="center", va="bottom",
                         fontsize=9.2, color=C_LASER))

    # 测温点
    ax.add_patch(Circle((0.92, 0), 0.085, facecolor=C_DATA, edgecolor="white",
                        linewidth=1.1, zorder=4))
    texts.append(ax.text(0.92, -0.19, "测温点", ha="center", va="top",
                         fontsize=9.2, color=C_DATA))

    # r 标注
    ax.annotate("", xy=(0.0, 0.0), xytext=(0.92, 0.0),
                arrowprops=dict(arrowstyle="<|-|>", color="#111827", lw=1.4,
                                shrinkA=8, shrinkB=10))
    texts.append(ax.text(0.46, 0.085, "r", ha="center", va="bottom",
                         fontsize=13, color="#111827", style="italic"))

    # 厚度小图（右下角内嵌）
    ix, iy, iw, ih = 0.52, 0.30, 0.44, 0.26
    ax.add_patch(Rectangle((ix, iy), iw, ih, transform=ax.transAxes,
                           facecolor="white", edgecolor="#cbd5e1",
                           linewidth=1.0, zorder=6))
    ax.text(ix + 0.015, iy + ih - 0.035, "侧视：样品厚度 d", transform=ax.transAxes,
            fontsize=8.8, color="#475569", va="top", zorder=7)
    ax.plot([ix + 0.06, ix + 0.34], [iy + 0.10, iy + 0.10], transform=ax.transAxes,
            color="#1e40af", linewidth=3.0, zorder=7)
    ax.annotate("", xy=(ix + 0.30, iy + 0.10), xytext=(ix + 0.40, iy + 0.10),
                xycoords=ax.transAxes, textcoords=ax.transAxes,
                arrowprops=dict(arrowstyle="-|>", color=C_LASER, lw=1.4), zorder=7)
    ax.text(ix + 0.375, iy + 0.155, "激光", transform=ax.transAxes, fontsize=8.2,
            color=C_LASER, ha="center", va="bottom", zorder=7)
    ax.text(ix + 0.20, iy + 0.035, "d = 0.5 mm", transform=ax.transAxes,
            fontsize=8.2, color="#1e40af", ha="center", va="bottom", zorder=7)

    ax.set_title("俯视：光斑与测温点的几何关系", fontsize=11.5, pad=8)
    texts.append(ax.text(-1.52, 1.50,
                         "模型假设：无限大平面 + 中心点源，\n"
                         "α 只依赖峰时刻 t$_{peak}$、脉宽 t$_0$ 与半径 r",
                         ha="left", va="top", fontsize=8.8, color="#374151",
                         linespacing=1.6))

    # ---- 右：模型曲线与 4:1 截取 ----
    from lfa import experiment as ex
    from lfa import theory as th

    t = np.arange(0, 6.0, 1 / 4000.0)
    a, _ = th.alpha_from_tpeak(0.010, 0.62, 0.1, 0.006)
    A = 0.010 ** 2 / (4 * a)
    d = th.shape(t, A, 0.1, 0.006)
    d = d / np.max(d) * 1.7
    bx.plot(t, d, color=C_LASER, linewidth=2.2, zorder=3, label="温升曲线 Δθ(t)")

    ip = int(np.argmax(d))
    tp, dp = t[ip], d[ip]
    tail = tp / 4.0
    bx.plot([tp], [dp], marker="o", markersize=9, markerfacecolor="#1f6feb",
            markeredgecolor="white", markeredgewidth=1.3, zorder=5,
            label="峰 M")
    bx.annotate(f"峰 M：t$_{{peak}}$ = {tp:.2f} s",
                xy=(tp, dp), xytext=(tp + 0.55, dp + 0.22), fontsize=9.6,
                color="#1f6feb",
                arrowprops=dict(arrowstyle="->", color="#1f6feb", lw=1.1))

    # 标注横线（与软件同一套：A→M、M→B′ 等高）
    yl = 1.98
    bx.plot([0, tp], [yl, yl], color="#333333", linewidth=1.4, zorder=4)
    bx.plot([tp, tp + tail], [yl, yl], color="#333333", linewidth=1.4, zorder=4)
    for xx in (0, tp, tp + tail):
        bx.plot([xx, xx], [yl - 0.05, yl + 0.05], color="#333333", linewidth=1.4,
                zorder=4)
        bx.plot([xx, xx], [dp + 0.12, yl - 0.05], color="#9ca3af", linewidth=0.9,
                linestyle=(0, (4, 3)), zorder=2)
    bx.text(tp / 2, yl + 0.075, f"A→M  {tp:.2f} s", ha="center", va="bottom",
            fontsize=9.4, color="#222222")
    bx.text(tp + tail / 2, yl + 0.075, f"M→B′  {tail:.2f} s", ha="center",
            va="bottom", fontsize=9.4, color="#222222")

    bx.axhline(dp, color="#9ca3af", linewidth=0.8, linestyle=":", zorder=1)
    bx.set_xlim(-0.06, 2.05)
    bx.set_ylim(-0.12, 2.30)
    bx.set_xlabel("相对时间零点 / s", fontsize=11)
    bx.set_ylabel("温升 Δθ / °C", fontsize=11)
    bx.set_title("同一次脉冲的温升曲线：截取窗口 AM : MB′ = 4 : 1", fontsize=11.5,
                 pad=8)
    bx.grid(False)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.tick_params(labelsize=9.5)
    bx.legend(loc="upper right", fontsize=9.2, frameon=False)

    return fig, texts + list(bx.texts)


# --------------------------------------------------------------------------
# 排版自检：文字框不得重叠、不得越界
# --------------------------------------------------------------------------

def verify_no_overlap(fig, texts, name: str, pad: float = 1.2) -> list[str]:
    """检查文字框两两不重叠、不越界，且方框内的文字不溢出框。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    boxes = []
    for tx in texts:
        if tx is None:
            continue
        try:
            bb = tx.get_window_extent(renderer=r)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((tx.get_text().replace("\n", "⏎")[:26], bb))

    problems = []
    for label, bb in boxes:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            problems.append(f"越界: {label!r} "
                            f"({bb.x0:.0f},{bb.y0:.0f})-({bb.x1:.0f},{bb.y1:.0f})")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (la, a), (lb, b) = boxes[i], boxes[j]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0) - pad
            oy = min(a.y1, b.y1) - max(a.y0, b.y0) - pad
            if ox > 0 and oy > 0:
                problems.append(f"重叠: {la!r} × {lb!r} "
                                f"({ox:.0f}×{oy:.0f} px)")

    # 方框内的文字必须完整落在框里，不能被边框切掉
    for patch, txs, tag in BOX_PAIRS:
        pb = patch.get_window_extent(renderer=r)
        for tx in txs:
            tb = tx.get_window_extent(renderer=r)
            over = max(pb.x0 - tb.x0, tb.x1 - pb.x1,
                       pb.y0 - tb.y0, tb.y1 - pb.y1)
            if over > -0.5:
                problems.append(f"溢出方框: {tag!r} 文字 {tx.get_text()!r} "
                                f"超出 {-over:.1f} px")

    print(f"  [{name}] 文字框 {len(boxes)} 个，问题 {len(problems)} 处")
    for p in problems:
        print("     " + p)
    return problems


def main() -> int:
    jobs = [
        ("fig1_system", fig1, "图 1 系统组成"),
        ("fig2_timeline", fig2, "图 2 时间零点"),
        ("fig3_geometry", fig3, "图 3 测温几何"),
    ]
    bad = 0
    for fname, fn, label in jobs:
        BOX_PAIRS.clear()
        fig, texts = fn()
        problems = verify_no_overlap(fig, texts, label)
        if problems:
            bad += 1
        path = os.path.join(OUT, fname + ".png")
        fig.savefig(path, dpi=200, facecolor="white",
                    bbox_inches="tight", pad_inches=0.22)
        plt.close(fig)
        print(f"  已写出 {path}")
    print()
    print("FAIL 排版有问题" if bad else "PASS 三张图均无重叠/越界")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
