"""实验结果窗口：截取后的温升曲线 + 峰点/区间标注 + 平滑 + 导出。

与主界面的关系
--------------
* 主界面负责"采"，本窗口负责"看这一次实验的结果"。
* 曲线横轴用**相对时间零点的秒数**：0 就是电磁铁通电、激光脉冲真正开始的
  那一刻（由单片机在动作瞬间记录的 ``micros()`` 换算到电脑时钟）。
  零点**之前**还有一段开火前预采集的基线（负时间），它保留在图上——
  这是判断"升温了多少、峰是不是真的"的本底参照。
* 平滑只作用在显示上。峰值识别在原始数据上做（见 :mod:`lfa.experiment`），
  所以拖动滑条时标注位置不会跳。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QVBoxLayout, QWidget,
)

from . import experiment as ex
from . import multipulse as mp_mod
from . import theory
from .experiment import AnalysisResult, ExperimentConfig
from .store import envelope
from .units import axis_label as unit_label
from .units import subscript as _sub
from .units import to_display as c_to_unit

#: 默认平滑度。0 太毛糙、1 会把升温沿抹平，0.5 在"看得清趋势"与
#: "不歪曲形状"之间比较平衡，也符合导出的 PNG 的要求。
DEFAULT_SMOOTH = 0.5

#: 是否给「算出来了但吻合度不够」的结果着**黄色**。
#:
#: 现在关着，因为当前真实数据的残差普遍在 6~16%，绿色（残差 ≤5% 且峰时刻
#: 偏差 ≤10%）几乎不可能出现，满屏黄色会让人分不清"算错了"和"算出来了
#: 但不够准"。关掉后这类结果按默认配色显示，α/k 与全部诊断文字照旧给出——
#: 只是不再整块变黄。红色（算不出来）与绿色（可信）不受这个开关影响。
#:
#: 等实验优化到多数结果能进绿区，把它改回 True 即可恢复黄色提醒。
SHOW_YELLOW_WARN = False


def _peak_arg(res) -> tuple[float, float] | None:
    """把分析出的峰转成 ``compute_thermal`` 的 ``peak=(t_peak, 温升)``。

    **温度必须给温升幅度，不能给绝对温度**：``p.temp_c`` 是平滑曲线上的
    绝对温度（约 26 °C），而 ``analyze_thermal`` 要的是减去基线后的抬升
    （约 0.2 °C）。给绝对温度会让信噪比闸门算出 255 倍、把本该拒绝的
    噪声直接放行（实测 result_20261201_230021 就这样从"红色拒绝"变成
    "α=3.1 mm²/s"）。
    """
    if res is None or not res.ok or not res.peaks:
        return None
    p = res.peaks[0]
    return float(p.t), float(p.temp_c) - float(res.baseline_c)


@dataclass
class PageView:
    """结果窗口的一页：一段数据 + 它的分析结果 + 热物性（可为 None）。

    多脉冲时页面为「全窗口 / 脉冲 1 … 脉冲 n / 平均单峰」。
    单脉冲时只有一页，页面切换控件隐藏，行为与旧版完全一致。
    """

    title: str
    t: object
    temp: object
    res: AnalysisResult
    thermal: object = None
    #: 全窗口页不计算 α/k（含回温段，二维线源模型不适用）
    full_view: bool = False
    #: 平均页
    is_avg: bool = False
    #: 叠加页：主曲线为平均单峰（res/thermal 同平均页），另外叠加全部单脉冲
    is_overlay: bool = False
    #: 叠加页上的全部单脉冲（[(t, temp), ...]，已按各自零点对齐、截到公共展示窗口）
    overlay: list = None
    #: 该页对应的脉冲序号（1 起）；全窗口与平均页为 0
    pulse_index: int = 0


class ResultWindow(QMainWindow):
    """单次实验的结果查看窗口。关闭前主界面不允许再次开始实验。"""

    def __init__(self, t: np.ndarray, temp_c: np.ndarray,
                 cfg: ExperimentConfig, res: AnalysisResult,
                 unit: str = "C", device_note: str = "",
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("实验结果")
        self.resize(1440, 860)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        self.t_all = np.asarray(t, dtype=np.float64)
        self.temp_all = np.asarray(temp_c, dtype=np.float64)
        self.cfg = cfg
        self.unit = unit
        self.device_note = device_note
        self.multi: mp_mod.MultiResult | None = None
        self.pages: list[PageView] = []

        self._build_pages(res)
        # 当前页的数据（page 0）；_apply_page 会再设一次，这里先给个有效初值
        p0 = self.pages[0]
        self.t = np.asarray(p0.t, dtype=np.float64)
        self.temp = np.asarray(p0.temp, dtype=np.float64)
        self.res = p0.res
        self.thermal = p0.thermal
        self._smooth_disp = np.asarray(c_to_unit(self.temp, self.unit),
                                       dtype=float)

        self._build_ui()
        self._apply_page(0)

    # ---------------- 分页 ----------------
    def _build_pages(self, res: AnalysisResult) -> None:
        """把一次实验整理成若干可切换的页面。

        单脉冲：只有一页，套用旧逻辑（截取 + 单脉冲分析 + 热物性）。
        多脉冲：全窗口 1 页 + 每个单脉冲 1 页 + 平均单峰 1 页。
        全窗口页**不计算** α/k——它含回温段，二维线源模型只描述一次脉冲。
        """
        n = max(1, int(self.cfg.pulse_count))
        if n <= 1:
            win = self._window_of(res)
            self.pages = [PageView(
                title="单脉冲",
                t=win[0], temp=win[1], res=res,
                thermal=self._compute_thermal(res), pulse_index=1)]
            return

        built = mp_mod.build(self.cfg, self.t_all, self.temp_all,
                             thermal_fn=ex.compute_thermal)
        self.multi = built
        if not built.ok or built.n < 2 or built.avg is None:
            # 拆分失败：退回单页全窗口展示，异常原因如实写在左栏
            win = self._window_of(res)
            self.pages = [PageView(
                title="全窗口（未能拆分）", t=win[0], temp=win[1], res=res,
                thermal=None, full_view=True)]
            return

        full = built.full if built.full is not None else res
        fwin = self._window_of(full)
        pages = [PageView(
            title="全窗口", t=fwin[0], temp=fwin[1], res=full,
            thermal=None, full_view=True)]

        for p in built.pulses:
            pt, ptemp = ex.clip_window(p.t, p.temp, p.res)
            pages.append(PageView(
                title=p.label, t=pt, temp=ptemp, res=p.res,
                thermal=p.thermal, pulse_index=p.index))
        if built.avg is not None:
            at, atemp = ex.clip_window(built.avg.t, built.avg.temp,
                                       built.avg.res)
            pages.append(PageView(
                title=f"平均单峰（{built.n} 次）",
                t=at, temp=atemp, res=built.avg.res,
                thermal=built.avg.thermal, is_avg=True))
            # 叠加页：平均单峰为不透明主曲线，各单脉冲以低透明度叠画在后层。
            # 单脉冲按各自零点对齐后，只取与平均页展示窗口重叠的部分。
            over = []
            lo, hi = (float(at[0]), float(at[-1])) if at.size else (0.0, 0.0)
            for p in built.pulses:
                pt, ptemp = p.t, p.temp
                m = (pt >= lo) & (pt <= hi)
                if int(m.sum()) > 1:
                    over.append((pt[m], ptemp[m]))
            pages.append(PageView(
                title=f"叠加（{built.n} 次）",
                t=at, temp=atemp, res=built.avg.res,
                thermal=built.avg.thermal, is_avg=True, is_overlay=True,
                overlay=over))
        self.pages = pages

    def _window_of(self, res: AnalysisResult):
        """按分析结果的展示窗口切一刀；无窗口时返回全段。"""
        if res.window is not None:
            lo, hi = res.window
            keep = (self.t_all >= lo) & (self.t_all <= hi)
            if int(keep.sum()) > 2:
                return self.t_all[keep], self.temp_all[keep]
        return self.t_all, self.temp_all

    def _apply_page(self, idx: int) -> None:
        """切到第 ``idx`` 页：换数据、换左栏、重画。"""
        if not self.pages:
            return
        idx = max(0, min(int(idx), len(self.pages) - 1))
        self.page_idx = idx
        page = self.pages[idx]
        self.t = np.asarray(page.t, dtype=np.float64)
        self.temp = np.asarray(page.temp, dtype=np.float64)
        self.res = page.res
        self.thermal = page.thermal
        self._smooth_disp = np.asarray(c_to_unit(self.temp, self.unit),
                                       dtype=float)
        if hasattr(self, "cb_page"):
            self.cb_page.blockSignals(True)
            self.cb_page.setCurrentIndex(idx)
            self.cb_page.blockSignals(False)
        self._redraw()

    def _on_page_changed(self, idx: int) -> None:
        if idx != getattr(self, "page_idx", 0):
            self._apply_page(idx)

    def _compute_thermal(self, res: AnalysisResult | None = None
                         ) -> theory.ThermalResult:
        """调用二维线源模型。任何异常都不许把窗口打死。

        传入 ``res`` 时用它识别出的峰作为峰时刻——这样左栏的 α 与图上标的
        M 点是同一个峰。不传则模型自己定位（会与 M 差到秒量级）。
        """
        # 拟合只用 4:1 展示窗口内的数据：整段里峰后的回温尾段有基线漂移，
        # 模型描述不了，会把拟合 α 与残差带偏（见 theory.fit_curve）。
        win = res.window if res is not None else None
        return ex.compute_thermal(self.cfg, self.t_all, self.temp_all,
                                  _peak_arg(res), window=win)

    # ---------------- UI ----------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        panel = QWidget()
        panel.setMinimumWidth(250)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 0)

        # 页面切换（多脉冲才显示）
        if len(self.pages) > 1:
            gb_page = QGroupBox("结果页面")
            f_page = QFormLayout(gb_page)
            self.cb_page = QComboBox()
            for p in self.pages:
                self.cb_page.addItem(p.title)
            self.cb_page.setToolTip(
                "多脉冲 = 重复单脉冲。\n"
                "全窗口：整段曲线（含回温等待），只展示不计算 α/k；\n"
                "脉冲 n：第 n 炮按单脉冲逻辑截取并计算；\n"
                "平均单峰：各炮按零点对齐后逐点平均，统一窗口取各炮右端最大值，"
                "再按平均曲线自身的峰截取；\n"
                "叠加：平均单峰为不透明主曲线，全部单脉冲以低透明度叠在底层。")
            f_page.addRow(self.cb_page)
            pl.addWidget(gb_page)
            self.cb_page.currentIndexChanged.connect(self._on_page_changed)

        # 实验信息
        gb_info = QGroupBox("实验配置")
        f_info = QFormLayout(gb_info)
        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        f_info.addRow(self.lbl_info)
        pl.addWidget(gb_info)

        # 结果判定
        gb_res = QGroupBox("温升特征")
        f_res = QFormLayout(gb_res)
        self.lbl_result = QLabel()
        self.lbl_result.setWordWrap(True)
        f_res.addRow(self.lbl_result)
        pl.addWidget(gb_res)

        # 热物性：由本窗口自己算（不依赖主界面），这样单独打开一个
        # result zip 也能得到同样的结论。
        gb_therm = QGroupBox("热物性（二维线源模型）")
        f_th = QFormLayout(gb_therm)
        self.lbl_thermal = QLabel("计算中 …")
        self.lbl_thermal.setWordWrap(True)
        self.lbl_thermal.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        f_th.addRow(self.lbl_thermal)
        self.chk_fit = QCheckBox("叠加模型曲线")
        self.chk_fit.setChecked(True)
        f_th.addRow(self.chk_fit)
        pl.addWidget(gb_therm)

        # 显示
        gb_view = QGroupBox("显示")
        f_view = QFormLayout(gb_view)

        self.sl_smooth = QSlider(Qt.Orientation.Horizontal)
        self.sl_smooth.setRange(0, 100)
        self.sl_smooth.setValue(int(round(DEFAULT_SMOOTH * 100)))
        self.sl_smooth.setToolTip(
            "0 = 原始数据（毛刺多）；1 = 最大平滑（TensorBoard 式）。\n"
            "只影响曲线显示，峰点与区间标注固定在原始数据上，不随平滑变化。")
        self.lbl_smooth = QLabel(f"{DEFAULT_SMOOTH:.2f}")
        row_s = QHBoxLayout()
        row_s.addWidget(self.sl_smooth, 1)
        row_s.addWidget(self.lbl_smooth)
        f_view.addRow("平滑度", _wrap(row_s))

        self.btn_follow = QPushButton("全览 / 跟随")
        f_view.addRow(self.btn_follow)
        pl.addWidget(gb_view)

        # 导出
        gb_exp = QGroupBox("导出")
        f_exp = QFormLayout(gb_exp)
        self.btn_export = QPushButton("导出数据（zip）")
        f_exp.addRow(self.btn_export)
        self.lbl_export = QLabel("")
        self.lbl_export.setWordWrap(True)
        f_exp.addRow(self.lbl_export)
        pl.addWidget(gb_exp)

        pl.addStretch(1)

        self.btn_close = QPushButton("关闭")
        pl.addWidget(self.btn_close)

        # 左栏内容较多（配置、热物性诊断、导出提示），窗口较矮时会被截断，
        # 所以放进滚动区，允许上下滑动查看完整文字。
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)
        scroll.setWidget(panel)
        root.addWidget(scroll)

        # 曲线
        pg.setConfigOptions(antialias=False, background="w", foreground="k")
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=False, y=False)
        self.plot.setLabel("left", unit_label(self.unit))
        self.plot.setLabel("bottom", "时间 / s（0 = 激光脉冲）")
        self.plot.getPlotItem().setDownsampling(auto=False)
        self._curve = self.plot.plot(pen=pg.mkPen("#c0392b", width=1.4))
        # 叠加页的底层单脉冲曲线（低透明度）：放在主曲线之下，不遮挡平均线。
        self._overlay_curves: list = []
        # 模型预测曲线：叠加在同一张图上，形状对不上时一眼就能看出来。
        self._fit_curve = self.plot.plot(
            pen=pg.mkPen("#1f6feb", width=1.2, style=Qt.PenStyle.DashLine))
        self._markers: list = []
        self._bands: list = []
        #: 峰点文字（TextItem, x, 原始峰高）。分层避让要重排它们，
        #: 所以单独记下来；重置时清空。
        self._peak_txts: list = []
        #: 区间标签（TextItem, 中心 x, 基准 y），同样要分层避让。
        self._band_txts: list = []
        #: 拟合峰的空心标记与文字，与实测峰点分开存——两者语义不同，
        #: 混在一起会让"标记数 = 峰数"这类检查失效。
        self._fit_markers: list = []
        # 零点竖虚线：横轴 0 = 激光脉冲真正开始的时刻。左侧是开火前的基线。
        self._zero_line = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen("#2c7fb8", width=1.2, style=Qt.PenStyle.DashLine))
        self.plot.addItem(self._zero_line)
        self.plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self.plot, 1)

        self.btn_close.clicked.connect(self.close)
        self.btn_export.clicked.connect(self._export)
        self.sl_smooth.valueChanged.connect(self._on_smooth)
        self.btn_follow.clicked.connect(self._apply_full_view)
        self.chk_fit.toggled.connect(self._on_fit_toggled)

    def _fill_side_panels(self) -> None:
        self.lbl_info.setText("\n".join(self.cfg.summary_lines()))

        if self.res.ok:
            lines = [f"识别到 {len(self.res.peaks)} 个温度峰",
                     f"最大温升 {self.res.delta_t:.2f} °C",
                     f"结束实验 B = {self.res.t_b:.3f} s"]
            if self.res.window is not None:
                lo, hi = self.res.window
                lines.append(f"展示窗口 {lo:.3f} – {hi:.3f} s")
                if self.res.window_clamped:
                    lines.append("⚠ 峰太靠近结束时刻，B′ 被截到 B，"
                                 "实际不是 4:1（下次请晚一点结束实验）")
                else:
                    lines.append(f"（峰前 : 峰后 = {ex.TAIL_RATIO:g} : 1）")
            self.lbl_result.setStyleSheet(
                "color:#b8860b;font-weight:600;"
                if (self.res.window_clamped and SHOW_YELLOW_WARN)
                else "color:#1a7f37;font-weight:600;")
        else:
            lines = ["⚠ 实验异常", self.res.reason,
                     "", "曲线按完整时间窗口展示，未截取、未标注。"]
            self.lbl_result.setStyleSheet("color:#c0392b;font-weight:600;")
        self.lbl_result.setText("\n".join(lines))
        self._fill_thermal()

    def _fill_thermal(self) -> None:
        """把 α、k 与"该不该信"一起显示。

        单独一个数字会骗人：峰点能对上、整条曲线对不上是实测里真实出现过的
        情况（见 :mod:`lfa.theory` 的模块注释），所以这里总是把诊断信息
        一并列出。

        配色分三级（``SHOW_YELLOW_WARN`` 控制中间一级是否着色）：

        * **绿色**——模型被判定为可信（``fit.good``：残差与峰时刻偏差都在限内）。
        * **黄色**——算出来了、但吻合度不够，只当量级参考。
        * **红色**——算不出来（信噪比不足、峰时刻病态、α 发散等）。

        黄色一级目前**不着色**（文字仍逐条列出，只是颜色与绿色相同）：
        现阶段真实数据的残差普遍在 6~16%，绿色几乎不可能出现，满屏黄色会
        让人分不清"算错了"和"算出来了但不够准"。等实验优化到多数能进绿区
        再把它打开——那时黄色才真正代表"这次比平时差"。
        """
        r = self.thermal
        if r is None:
            # 全窗口页（多脉冲）不计算 α/k：含回温等待段，二维线源模型
            # 描述的是**一次脉冲**的响应，套到多峰长记录上没有依据。
            # 注意不要在这里 uncheck「叠加模型曲线」：那等于说"这条曲线
            # 没有模型"，而实际上只是这一页不算。切到单脉冲页时勾选状态
            # 应保持用户原来的选择。
            self.lbl_thermal.setText(
                "多脉冲全窗口：不计算 α/k。\n"
                "二维线源模型只描述一次脉冲的响应；这里含各炮之间的"
                "回温等待段。\n"
                "请切换到「脉冲 n」页看各自的 α/k，或看「平均单峰」页。")
            self.lbl_thermal.setStyleSheet("")
            self.chk_fit.setEnabled(False)
            return
        if not r.ok:
            # 红色：算不出来。逻辑与配色都不受 SHOW_YELLOW_WARN 影响。
            self.lbl_thermal.setText(f"⚠ 无法计算\n{r.reason}")
            self.lbl_thermal.setStyleSheet("color:#c0392b;")
            self.chk_fit.setEnabled(False)
            self.chk_fit.setChecked(False)
            return

        lines = []
        if r.alpha_ok:
            lines.append(
                f"热扩散系数 α = {r.alpha_mm2_s:.3f} ± "
                f"{r.alpha_err * 1e6:.3f} mm²/s")
        else:
            # α 发散时不给数字（给了会被当成测量值引用），只说明"没有"。
            lines.append("热扩散系数 α = 不可用（峰时刻贴近脉宽，反解发散）")
        if r.alpha_ok:
            lines.append(
                f"导热系数 k = {r.k_w_mk:.2f} ± {r.k_err:.2f} W/(m·K)"
                f"（= α·ρ·c_p）")
        else:
            # k 与 α 绑定：α 没有数值，k 就不该出现数字。
            lines.append("导热系数 k = 不可用（k = α·ρ·c_p，α 不可用）")
        lines.append(
            f"峰值温升 Δθ = {r.dtheta_peak:.3f} °C @ {r.t_peak_s:.3f} s")
        if r.t_rise_s > 0:
            lines.append(f"遮挡过渡 = {r.t_rise_s * 1e3:.0f} ms"
                         f"（占脉宽 {r.t_rise_s / r.t0_s * 100:.0f}%，"
                         f"已计入 α）")
        if r.alpha_ok and r.t_plateau[1] > r.t_plateau[0]:
            lines.append(f"峰顶平台 {r.t_plateau[0]:.2f}…{r.t_plateau[1]:.2f} s"
                         f"（α ±{r.alpha_plateau_err * 1e6:.2f} mm²/s）")
        if r.fit.ok:
            lines.append(f"曲线拟合 α = {r.fit.alpha * 1e6:.3f} mm²/s，"
                         f"残差 {r.fit.rel_rmse * 100:.1f}%")
        lines.append("")
        lines += ["· " + n for n in r.notes]
        self.lbl_thermal.setText("\n".join(lines))
        if r.trusted:
            self.lbl_thermal.setStyleSheet("color:#1a7f37;")
        elif SHOW_YELLOW_WARN:
            self.lbl_thermal.setStyleSheet("color:#b8860b;")
        else:
            # 不算"好"但也不着色：数字照常给出，诊断逐条列出，
            # 只是不让整块变黄（见本方法的文档字符串）。
            self.lbl_thermal.setStyleSheet("")
        self.chk_fit.setEnabled(r.fit.ok)

    # ---------------- 绘制 ----------------
    def _redraw(self) -> None:
        self._fill_side_panels()
        if self.t.size == 0:
            return

        level = self.sl_smooth.value() / 100.0
        y = ex.smooth_series(self.temp, level)
        y_disp = c_to_unit(y, self.unit)
        # 与 self.t 等长的平滑曲线：峰点标注的纵坐标从这里插值，
        # 保证标记点必然落在画出的线上（抽稀后的显示数组不能用于插值）。
        self._smooth_disp = y_disp

        width = max(int(self.plot.getViewBox().width()), 300)
        xs, ys = envelope(self.t, y_disp, width * 2)
        self._curve.setData(xs, ys, connect="finite")
        self._update_overlay_curves(level, width)

        self._update_fit_curve()
        self._draw_annotations()
        self._apply_full_view()
        # 视窗定了以后，峰点文字的**屏幕位置**才确定，分层避让才有意义。
        # 放在 _apply_full_view 之前排的话，量到的是上一版视野的坐标。
        self._layout_peak_labels()

    def _update_overlay_curves(self, level: float, width: int) -> None:
        """叠加页：把各单脉冲以低透明度画在平均曲线下方。

        单脉冲只用屏幕宽度 1/3 的包络抽稀（每条最多约 500 点），
        透明度也要低：既看得见各炮的散布，又不干扰平均曲线的可见性。
        非叠加页/单脉冲页清空，不留下上一页的曲线。
        """
        page = self.pages[self.page_idx] if self.pages else None
        want = page is not None and getattr(page, "is_overlay", False)
        if not want:
            for c in self._overlay_curves:
                self.plot.removeItem(c)
            self._overlay_curves = []
            return
        data = getattr(page, "overlay", None) or []
        # 复用已有条目，避免每次重绘都新建/删除 100 条曲线
        while len(self._overlay_curves) < len(data):
            c = self.plot.plot(pen=pg.mkPen("#7a7a7a", width=0.8))
            c.setZValue(-1)
            self._overlay_curves.append(c)
        while len(self._overlay_curves) > len(data):
            c = self._overlay_curves.pop()
            self.plot.removeItem(c)
        n_pts = max(120, width // 2)
        for c, (ot, oy) in zip(self._overlay_curves, data):
            sy = c_to_unit(ex.smooth_series(oy, level), self.unit)
            ox, oyy = envelope(np.asarray(ot, dtype=float), sy, n_pts)
            c.setData(ox, oyy, connect="finite")
            c.setPen(pg.mkPen(122, 122, 122, 70, width=0.8))

    def _on_fit_toggled(self) -> None:
        """勾选框切换：拟合线变了，拟合峰标记必须跟着出现/消失。

        这里只重画标注、不动视窗——用户可能已经缩放/平移过，勾一个
        显示开关不该把他的视角重置回去。
        """
        self._update_fit_curve()
        self._draw_annotations()

    def _update_fit_curve(self) -> None:
        """把拟合出的模型曲线画到同一张图上。

        包围盒不同（模型从 0 开始，实测含零点前基线），所以只画模型在
        数据时间范围内的部分；幅度直接取拟合的 amp，不再二次缩放——
        一旦缩放就变成"事后凑"，看不出形状差异。
        """
        if self.thermal is None:
            self._fit_curve.setData([], [])
            return
        f = self.thermal.fit
        if not (self.chk_fit.isChecked() and f.ok and self.t.size > 2):
            self._fit_curve.setData([], [])
            return
        t0 = max(float(self.t[0]), 1e-4)
        t1 = float(self.t[-1])
        if t1 <= t0:
            self._fit_curve.setData([], [])
            return
        tt = np.linspace(t0, t1, 1200)
        yy = (theory.theta(tt, f.A, f.t0, f.amp, f.t_rise)
              + self.thermal.baseline_c)
        self._fit_curve.setData(tt, c_to_unit(yy, self.unit), connect="finite")

    def _apply_full_view(self) -> None:
        """纵轴按「曲线 + 上方标注区」整体定范围；横轴从数据起点（含基线）起。

        横轴的 0 = 激光脉冲真正开始的那一刻（零点），由电磁铁固件的时间戳给出。
        零点**之前**那一段是开火前的预采集基线（负时间），它是判断"升温了多少"
        的本底参照，必须露出来，因此左端不钳到 0；零点的位置用竖虚线标出。
        """
        if self.t.size == 0:
            return

        vb = self.plot.getViewBox()
        x0 = min(float(self.t[0]), 0.0)
        x1 = max(float(self.t[-1]), x0 + 1e-3)
        pad = (x1 - x0) * 0.012
        vb.setXRange(x0 - pad, x1 + pad, padding=0)

        ys = self._curve.yData
        if ys is None or not len(ys):
            return
        lo, hi = float(np.min(ys)), float(np.max(ys))
        # 叠加页的底层单脉冲曲线也要框进纵轴：否则个别偏高的单脉冲曲线
        # 被裁到画面外，看不出它们与平均曲线的偏离。
        for c in self._overlay_curves:
            cy = c.yData
            if cy is not None and len(cy):
                lo = min(lo, float(np.min(cy)))
                hi = max(hi, float(np.max(cy)))
        # 拟合峰标记画在拟合虚线上，可能高于实测曲线，必须一起框进纵轴，
        # 否则标记被裁到画面外，看起来像"没画"。
        fpeak = self._fit_peak_x()
        if fpeak is not None:
            fpeak_y = self._fit_y_at(fpeak)
            if fpeak_y is not None:
                lo, hi = min(lo, fpeak_y), max(hi, fpeak_y)
        n_rows = len(self.res.intervals) if self.res.ok else 0
        ylo, yhi, _ = ex.band_layout(lo, hi, n_rows)
        vb.setYRange(ylo, yhi, padding=0)
        # 峰点文字现在是分层堆叠的（最多十几行），_layout_peak_labels 之后
        # 要再量一次，把纵轴上限抬够；这里先定个基础视野。
        self._fit_view_for_labels(ylo, yhi)

    def _fit_view_for_labels(self, ylo: float, yhi: float) -> None:
        """把纵轴上限补到"最上面的标签也不出框"。

        峰点文字与区间标签分层堆叠，层数取决于窗口宽度与炮数（13 炮
        实测 5 层），按行数估算总差半个文字高。这里直接量场景包围盒、
        迭代几次把上限顶到位。
        """
        vb = self.plot.getViewBox()
        y_top = float(yhi)
        # 抬高上限会改变像素↔数据的比例，进而改变层数（行间距按数据
        # 坐标固定，行数不变，但每层占的像素变少），所以迭代而不是一次算完。
        for _ in range(4):
            vb.setYRange(ylo, y_top, padding=0)
            self._layout_peak_labels()
            texts = [it for it in self._markers + self._bands
                     if type(it).__name__ == "TextItem"]
            if not texts:
                return
            rect = vb.sceneBoundingRect()
            span_px = abs(rect.height())
            if span_px <= 0:
                return
            top = min(t.mapRectToScene(t.boundingRect()).top() for t in texts)
            # 场景 y 轴向下增大：文字顶端 < 视图顶端 表示越出
            over_px = rect.top() - top
            if over_px <= 2:
                return
            y_top += (y_top - ylo) * over_px / span_px

    def _draw_annotations(self) -> None:
        for item in self._markers + self._bands + self._fit_markers:
            self.plot.removeItem(item)
        self._markers = []
        self._bands = []
        self._fit_markers = []
        self._peak_txts = []
        self._band_txts = []

        if not self.res.ok:
            return

        # ---- 峰点：曲线上打点 + 坐标文字 ----
        # 峰**时刻**用分析结果（定窗口的那一个），纵坐标取**当前平滑度**下
        # 曲线在该时刻的值——这就是"把峰时间对过去、取平滑后曲线的交点"。
        # 这样滑动滑条时点始终贴在线上；若沿用分析时的峰高，滑条一动点就会
        # 和曲线脱开（实测 level 0→0.5 峰高差 1.6%，肉眼可见点浮在线外）。
        #
        # 纵坐标必须从**同一条平滑曲线**（``self._smooth_disp``）插值，不能用
        # 显示数组 ``self._curve.yData``：后者经过 ``envelope`` 抽稀，点数与
        # ``self.t`` 不等，拿它和 ``self.t`` 配对趋势上是错的（早期就是这么写的，
        # 于是永远走 else 分支、退回固定的 ``p.temp_c``，滑条一动点就浮出线外）。
        unit_sym = "K" if self.unit == "K" else "°C"
        # 峰点文字的**共同基线**：所有 M 标注从同一条水平线起排。
        # 各锚各的峰高时，峰高随余温单调递增，"峰高差"会把分层间距
        # 抵消掉（实测 13 炮时 M₃ 与 M₅ 仍压 5 px、M₅ 与 M₇ 压 19 px）。
        y_base = max((p_y for p_y in
                      (self._curve_y_at(p.t) for p in self.res.peaks)),
                     default=0.0) if self.res.peaks else 0.0
        # 靠近右边界的峰，文字要翻到点的**左侧**（右锚）。否则文字整块
        # 伸出视图右边界（实测 M₁₁~M₁₃ 的右端到 1393 px，视图右界 1368 px）。
        # 导出的 PNG 一直是这么做的，界面这边漏了这一步。
        xlo_v, xhi_v = self.plot.getViewBox().viewRange()[0]
        x_span_v = max(xhi_v - xlo_v, 1e-9)
        for i, p in enumerate(self.res.peaks, 1):
            x = p.t
            y = self._curve_y_at(x)
            dot = pg.ScatterPlotItem(
                [x], [y], size=9, brush=pg.mkBrush("#1f6feb"),
                pen=pg.mkPen("#ffffff", width=1.2))
            self.plot.addItem(dot)
            self._markers.append(dot)

            near_right = (x - xlo_v) / x_span_v > 0.72
            txt = pg.TextItem(
                f"M{_sub(i)} ({x:.3f} s, {y:.2f} {unit_sym})",
                color="#1f6feb",
                anchor=(1.0 if near_right else 0.0, 1.2))
            txt.setFont(QFont("Microsoft YaHei", 8))
            txt.setPos(x, y_base)
            self.plot.addItem(txt)
            self._markers.append(txt)
            self._peak_txts.append((txt, x, y_base))

        # ---- 拟合曲线的峰：空心标记，只作对照，不参与区间与截取 ----
        # M 是**实测**曲线的峰，模型峰的横坐标往往与之不同（实测最多差 3.7 s）。
        # 两者画在图上并列，读者一眼能看出模型是否真的复现了这条曲线；
        # 但区间线（AM₁ / M₁B′）仍按实测峰划分——截取窗口的定义基于实测峰，
        # 若跟着模型峰走，同一段数据会因为一次拟合的成败而截出不同窗口。
        fpeak = self._fit_peak_x()
        fy = self._fit_y_at(fpeak) if fpeak is not None else None
        # 拟合线没画出来（勾选框关掉 / 拟合失败）时不标峰：标一个"没有对应
        # 模型线"的拟合峰只会误导。
        if fpeak is not None and fy is not None:
            ring = pg.ScatterPlotItem(
                [fpeak], [fy], size=11, brush=pg.mkBrush(None),
                pen=pg.mkPen("#1f6feb", width=1.6))
            self.plot.addItem(ring)
            self._fit_markers.append(ring)

            ftxt = pg.TextItem(
                f"拟合峰 ({fpeak:.3f} s, {fy:.2f} {unit_sym})",
                color="#1f6feb", anchor=(0.0, -0.45))
            ftxt.setFont(QFont("Microsoft YaHei", 8))
            ftxt.setPos(fpeak, fy)
            self.plot.addItem(ftxt)
            self._fit_markers.append(ftxt)

        self._draw_bands()

    def _layout_peak_labels(self) -> None:
        """把峰点文字与区间标签按**实测宽度**分层，避免互相压叠。

        为什么不能按序号奇偶抬两档（旧办法）：多脉冲时各峰锚在各自的
        峰高上，而峰高随余温单调递增，"峰高差"会把两档的抬升量抵消掉。
        实测 13 炮时相邻文字的框纵向压了 4~14 px，等于没分开。

        做法与导出的 PNG 完全同源（:func:`lfa.experiment.label_rows`），
        保证"界面看到的"和"导出的"是同一套排布。窗口尺寸变了要重排，
        所以由 resizeEvent 再次调用。
        """
        self._stack_text_items(self._peak_txts)
        self._stack_text_items(self._band_txts)

    def _stack_text_items(self, items: list) -> None:
        """``items`` 是 ``[(TextItem, x, base_y), ...]``，就地**纵向分层**。

        只管纵向：横向不在这里做。锚点在绘制阶段就按位置定好
        （见 :meth:`_draw_annotations` / :meth:`_draw_bands`）——靠右的
        用右锚、靠左的用左锚，文字朝图内生长，天然不越界；在这里再改锚
        会把已经算好的横向跨度打乱（实测改锚后区间标签又出现 3 对压叠）。
        这与导出 PNG 的分工一致：那里也是绘制前定锚、绘制后按实测宽度分层。

        同一行内水平不相交的并排（行号 0），相交的抬到下一行。
        """
        if not items:
            return
        vb = self.plot.getViewBox()
        if vb.sceneBoundingRect().width() <= 0:
            return
        for txt, x, y_base in items:
            txt.setPos(x, y_base)

        self.plot.getPlotItem().update()
        spans, heights = [], []
        for txt, _x, _y in items:
            sc = txt.mapRectToScene(txt.boundingRect())
            spans.append((sc.left(), sc.right()))
            heights.append(sc.height())
        rows = ex.label_rows(spans)
        # 行距取**实测文字框高** + 2 px 净空。pyqtgraph 的 TextItem 的
        # boundingRect 在场景坐标里偏高（实测约 19 px 而非 15 px），
        # 按 17 px 估会留下 4 px 的压叠（实测 29 对里全是 4 px）。
        step_px = (max(heights) if heights else 19.0) + 2.0
        y0s = vb.mapViewToScene(QPointF(0.0, 0.0)).y()
        y1s = vb.mapViewToScene(QPointF(0.0, 1.0)).y()
        unit_px = abs(y1s - y0s)
        if not np.isfinite(unit_px) or unit_px <= 0:
            return
        for (txt, x, y_base), r in zip(items, rows):
            txt.setPos(x, y_base + r * step_px / unit_px)

    def _curve_y_at(self, x: float) -> float:
        """**画出来的那条折线**在横坐标 ``x`` 处的值。

        必须从折线（``_curve.xData/yData``）插值，而不是从等间隔的平滑曲线：
        折线经过 ``envelope`` 抽稀，是屏幕上真正被绘制的东西。二者在峰顶附近
        可差 0.6% 纵轴跨度（实测 3 脉冲、平滑度 1.0 时 8.6e-3 °C），足以让
        标记点肉眼可见地偏离曲线。标注要求"点标在线上"，所以以折线为准。
        """
        xs = self._curve.xData
        ys = self._curve.yData
        if xs is not None and ys is not None and len(xs) > 1:
            return float(np.interp(x, np.asarray(xs, dtype=float),
                                   np.asarray(ys, dtype=float)))
        return float(np.interp(x, self.t, self._smooth_disp))

    def _fit_y_at(self, x: float) -> float | None:
        """**画出来的那条拟合虚线**在横坐标 ``x`` 处的值。

        拟合峰标记必须落在这条虚线上，而不是落在实测温升曲线上——它是
        "模型认为峰在哪里、有多高"，取别处的值就变成了一个既不属于模型、
        也不属于实测的混合点。拟合线未显示（勾选框关掉 / 拟合失败）时返回 None。
        """
        xs = self._fit_curve.xData
        ys = self._fit_curve.yData
        if xs is None or ys is None or len(xs) < 2:
            return None
        return float(np.interp(x, np.asarray(xs, dtype=float),
                               np.asarray(ys, dtype=float)))

    def _fit_peak_x(self) -> float | None:
        """拟合曲线的峰时刻；没有可用拟合时为 None。

        ``fit.t_peak_model`` 只对**第一个**脉冲有意义：它是 4:1 窗口内拟合
        曲线的模型峰，多脉冲时模型只描述单脉冲，后面几个脉冲的峰不适用。
        """
        if self.thermal is None:
            return None
        f = self.thermal.fit
        if not (f.ok and f.t_peak_model > 0 and self.t.size > 2):
            return None
        if f.t_peak_model < float(self.t[0]) or f.t_peak_model > float(self.t[-1]):
            return None
        return float(f.t_peak_model)

    def _draw_bands(self) -> None:
        # ---- 区间标注：图像上侧一条等高横线 + 分段端头 + 标签 ----
        if not self.res.intervals:
            return

        ys = self._curve.yData
        if ys is None or not len(ys):
            return
        lo, hi = float(np.min(ys)), float(np.max(ys))
        # 与 _apply_full_view 用同一对边界（含拟合峰），否则横线的高度
        # 按曲线算、纵轴按含标记的范围算，两者会错位。
        fpeak = self._fit_peak_x()
        if fpeak is not None:
            fy_b = self._fit_y_at(fpeak)
            if fy_b is not None:
                lo, hi = min(lo, fy_b), max(hi, fy_b)
        span = max(hi - lo, 1e-9)
        rows = ex.band_layout(lo, hi, len(self.res.intervals))[2]
        y_line = rows[0]                      # 所有横线同高
        tick_h = span * 0.030                 # 端头半高（数据坐标）

        # 每个区间一条横线。同高 + 首尾相连 = 一条被分段的尺寸标注线；
        # 端头由下面的"边界集合"统一画，避免相邻区间各画一根、粗一倍。
        for iv in self.res.intervals:
            line = pg.PlotDataItem(
                [iv.t0, iv.t1], [y_line, y_line],
                pen=pg.mkPen("#333333", width=1.3))
            self.plot.addItem(line)
            self._bands.append(line)

        # 边界（去重）：A、M₁、M₂、…、B′ 各画一根端头 + 一根向下的延伸线。
        # 延伸线让读者一眼看出这条横线管的是哪段时间，而不是悬在空中。
        bounds = sorted({float(iv.t0) for iv in self.res.intervals}
                        | {float(iv.t1) for iv in self.res.intervals})
        # 延伸线只到"峰顶之上"，不伸进曲线区：原来伸到 y_line − 0.10·span
        # （约等于峰顶高度），正好横穿峰点与曲线，看着像标注线插进数据里。
        ext_bottom = y_line - tick_h * 2.0
        for xx in bounds:
            tick = pg.PlotDataItem(
                [xx, xx], [y_line - tick_h, y_line + tick_h],
                pen=pg.mkPen("#333333", width=1.3))
            self.plot.addItem(tick)
            self._bands.append(tick)

            ext = pg.PlotDataItem(
                [xx, xx], [ext_bottom, y_line - tick_h],
                pen=pg.mkPen("#999999", width=0.8,
                             style=Qt.PenStyle.DashLine))
            self.plot.addItem(ext)
            self._bands.append(ext)

        # 标签写在横线**之上**：横线已抬到曲线最高点上方 0.34 跨度处，
        # 与峰点的 M 坐标文字之间留了近 0.2 跨度，不会再压上去。
        # 锚点按位置定：靠右的右锚（否则 M₁₃B′ 的右端顶出视图右界），
        # 靠左的左锚，其余居中。横向的可见性靠锚点保证，不靠事后平移。
        xlo_v, xhi_v = self.plot.getViewBox().viewRange()[0]
        x_span_v = max(xhi_v - xlo_v, 1e-9)
        y_base = y_line + tick_h
        for iv in self.res.intervals:
            mid = (iv.t0 + iv.t1) / 2.0
            rel = (mid - xlo_v) / x_span_v
            ax_x = 1.0 if rel > 0.72 else (0.0 if rel < 0.06 else 0.5)
            label = pg.TextItem(
                f"{iv.label}  {iv.duration:.4f} s",
                color="#222222", anchor=(ax_x, -0.12))
            label.setFont(QFont("Microsoft YaHei", 8))
            label.setPos(mid, y_base)
            self.plot.addItem(label)
            self._bands.append(label)
            self._band_txts.append((label, mid, y_base))

    def _on_smooth(self, value: int) -> None:
        self.lbl_smooth.setText(f"{value / 100.0:.2f}")
        if self.t.size:
            self._redraw()

    # ---------------- 导出 ----------------
    def _export(self) -> None:
        from .result_export import export_multi, export_result

        data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        os.makedirs(data_dir, exist_ok=True)
        default = os.path.join(data_dir, "result_" + time.strftime("%Y%m%d_%H%M%S"))
        path, _ = QFileDialog.getSaveFileName(
            self, "导出实验结果", default, "ZIP (*.zip)")
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"
        smooth = self.sl_smooth.value() / 100.0
        try:
            if self.multi is not None and self.multi.ok and len(self.pages) > 1:
                # 多脉冲：按页面产出各自的 png/csv，另有一份总配置与总述
                out = export_multi(
                    path, self.cfg, self.multi.pulses, self.multi.avg,
                    self.multi.full, self.t_all, self.temp_all,
                    self.unit, self.device_note,
                    smooth_level=smooth, baseline_c=self.multi.baseline_c)
            else:
                out = export_result(
                    path, self.cfg, self.res, self.t_all, self.temp_all,
                    self.unit, self.device_note,
                    smooth_level=smooth, thermal=self.thermal)
        except Exception as exc:                                    # noqa: BLE001
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.lbl_export.setText(f"已导出：\n{out}")
        self.lbl_export.setStyleSheet("color:#1a7f37;")

    # ---------------- 生命周期 ----------------
    def resizeEvent(self, event) -> None:                              # noqa: N802
        # 窗口宽度变了，文字的相对宽度也变了：原来能并排的可能撞上，
        # 原来撞上的可能分得开。重新排一次。
        super().resizeEvent(event)
        self._layout_peak_labels()
    def closeEvent(self, event) -> None:                                # noqa: N802
        # 通知主界面"结果窗口已关闭"，主界面据此恢复「开始实验」
        parent = self.parent()
        if parent is not None and hasattr(parent, "_on_result_closed"):
            parent._on_result_closed()
        super().closeEvent(event)


def _wrap(layout) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    return w
