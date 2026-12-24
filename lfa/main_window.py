"""LFA 测温采集主窗口。

本阶段目标（第一步）：横轴为当前实际精确时间（到 ms）、纵轴为温度的实时曲线，
并支持开始/停止、CSV 导出、时间跨度切换。激光触发通道（时间零点）留出接口。
"""

from __future__ import annotations

import os
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QSizePolicy, QSlider, QSpinBox, QStatusBar, QVBoxLayout, QWidget,
)

from .acquisition import AcquisitionConfig, AcquisitionController
from .experiment import (
    DEFAULT_DENSITY, DEFAULT_SPECIFIC_HEAT, DEFAULT_THICKNESS_MM, PRESETS,
    ExperimentConfig, analyze,
)
from .export import ExportMeta, export_csv
from .multipulse import DEFAULT_PULSE_GAP_S, baseline_level
from .plot import LivePlot
from .store import TraceStore
from .timebase import NS, TimeBase, format_wall
from .trigger import SolenoidLink
from .units import KELVIN_OFFSET, unit_symbol


SPAN_CHOICES = [("10 s", 10.0), ("30 s", 30.0), ("60 s", 60.0),
                ("5 min", 300.0), ("全览", None)]

#: 开火前的预采集时长（ms）。这段数据在时间零点**之前**，是净温升之前的
#: 本底基线：没有它就无法判断"升温了多少"，也无法看出零点附近是否已有扰动。
#: 600 ms 足够覆盖测温仪 1 ms 平均时间下的建立过程，又不会让实验白等。
PRE_ROLL_MS = 600



class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LFA 温度采集 — 实时曲线")
        # 窗口要足够大：左栏 + 实验配置栏各占固定宽，剩下的全给曲线。
        # 1280 宽时曲线只剩约 680 px，图上标注会挤在一起，所以放大默认尺寸。
        self.resize(1680, 950)
        self.setMinimumSize(1200, 720)

        self.timebase = TimeBase()
        self.store = TraceStore()
        self.acq = AcquisitionController(self.timebase)
        self.device_info: DeviceInfo | None = None
        self.zero_wall_ns: int | None = None
        #: 时间零点对应的 perf 时间戳（由电磁铁固件的板载时间戳换算而来）
        self._zero_perf_ns: int | None = None
        self.session_notes: list[str] = []
        self.current_unit = "C"
        #: 实验状态：None=空闲，否则为进行中的 ExperimentConfig
        self.exp_cfg: ExperimentConfig | None = None
        #: 结果窗口（打开期间禁止再开始实验）
        self.result_win = None

        # ---- 激光触发（电磁铁）----
        self.trig = SolenoidLink()
        #: 上一次已经画到界面上的触发状态签名，用来"只在变化时重绘"
        self._trig_shown: tuple | None = None
        #: 上一次画到界面上的连接耗时（秒），用于连接中每秒刷新计数
        self._trig_secs_shown = 0.0
        #: 实验状态机（多脉冲 = 重复单脉冲）：
        #: idle → arming（等预采集）→ firing（已开火，等回报）
        #: → waiting（按固定间隔等下一炮）→ firing … → running
        self._exp_phase = "idle"
        #: 实验开始后锁定加热片占空比（不能在实验中途改变热边界条件）
        self._heat_locked = False
        self._arm_deadline = 0.0          # perf_counter 时刻，到点开火
        #: waiting 阶段：下一炮的时刻（perf_counter 秒）
        self._next_fire_at = 0.0
        #: 本次实验已成功打出的脉冲数（1 起）
        self._pulse_idx = 0
        #: 还计划打几炮（= 配置的脉冲数）
        self._pulse_total = 1
        #: 各脉冲零点（perf ns），第一个是全局零点
        self._pulse_zeros_ns: list[int] = []
        #: 相邻两炮的实际间隔（s），第一个为 0
        self._pulse_waits_s: list[float] = []
        #: 本实验的基线温度（°C），由第一炮前的预采集段给出
        self._baseline_c = 0.0
        self._arm_timer = QTimer(self)
        self._arm_timer.setInterval(5)
        self._arm_timer.timeout.connect(self._on_arm_tick)

        self._build_ui()
        self._connect()
        self._render_heat()          # 初始：未连接 → 加热控件禁用

        # 界面刷新：16 ms 恰好是一个 Windows 系统定时器粒度（15.6 ms），
        # 实测能跑满 62 Hz；其他间隔会被向上量化（66 ms -> 78.7 ms = 12.7 Hz），
        # 这才是之前"界面卡顿"的主因。配合去掉网格（渲染 9.9 -> 3.3 ms），
        # 可以显著提高画面流畅度。
        self._ui_timer = QTimer(self)
        self._ui_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._ui_timer.setInterval(16)
        self._ui_timer.timeout.connect(self._on_refresh)
        self._ui_timer.start()
        self._dirty = False

        # 采样率/点数这类统计量不需要 60 Hz 刷新，单独用 4 Hz 定时器，
        # 避免在主循环里做 searchsorted 之类的额外工作
        self._stat_timer = QTimer(self)
        self._stat_timer.setInterval(250)
        self._stat_timer.timeout.connect(self._update_stats)
        self._stat_timer.start()

        # 顶栏时钟：独立 100 ms 定时器，空闲时也走时间
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(100)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start()

        # 启动后自动读取一次设备设置并常显（延迟到事件循环启动之后执行，
        # 避免在构造函数里阻塞窗口显示）；同时补填两栏的串口列表——
        # _build_ui 期间实验栏还不存在，只能等 UI 全部建好再填。
        QTimer.singleShot(0, self._initial_device_sync)

    def _initial_device_sync(self) -> None:
        self._fill_ports()
        self.refresh_device_settings(auto=True)

    # ---------------- UI ----------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        # 左栏 1：仪器与采集控制。
        # 宽 260：够放下"--:--:--.---"这种 17px 等宽的墙钟时间（需要约 204 px
        # 再加标签 48 px），也够放"平均 1 ms　智能 关　保持 关"这类状态行。
        panel = QWidget()
        panel.setFixedWidth(260)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 0)

        # 设备
        gb_dev = QGroupBox("测温仪")
        f_dev = QFormLayout(gb_dev)
        self.cb_port = QComboBox()
        # 这里**不能**调用 _fill_ports()：实验栏（cb_trig_port）此时还没建出来，
        # 该函数会直接 return，之后再没有人填电磁铁下拉框——真机上表现为
        # 「串口列表是空的、连不上电磁铁」。改用 singleShot(0) 在事件循环
        # 启动后统一填一次，那时两栏都已存在。
        self.btn_rescan = QPushButton("↻")
        self.btn_rescan.setFixedWidth(30)
        self.btn_rescan.setToolTip(
            "重新扫描串口，并重新读取测温仪的信号处理设置。\n"
            "插拔设备后点这里。")
        port_row = QHBoxLayout()
        port_row.addWidget(self.cb_port, 1)
        port_row.addWidget(self.btn_rescan)
        f_dev.addRow("串口", _wrap(port_row))
        self.cb_baud = QComboBox()
        self.cb_baud.addItems(["115200", "921600"])
        f_dev.addRow("波特率", self.cb_baud)
        self.lbl_dev = QLabel("未连接")
        self.lbl_dev.setWordWrap(True)
        f_dev.addRow("状态", self.lbl_dev)
        pl.addWidget(gb_dev)

        # 采集（预览用：不记录实验，只看信号是否正常）
        gb_run = QGroupBox("预览采集")
        f_run = QFormLayout(gb_run)

        self.btn_start = QPushButton("开始采集")
        self.btn_start.setToolTip(
            "仅用于检查信号。实验请用中间的「开始实验」，\n"
            "它会把按下时刻记为时间零点并保存整段数据。")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_export = QPushButton("导出 CSV")
        self.btn_export.setEnabled(False)
        self.btn_clear = QPushButton("清空曲线")
        for b in (self.btn_start, self.btn_stop, self.btn_export, self.btn_clear):
            f_run.addRow(b)

        # 高级参数：默认折叠。推送粒度是内部调优项，对曲线形状没有影响，
        # 放在主界面只会让人误以为"改了没生效"。
        self.btn_adv = QPushButton("高级 ▸")
        self.btn_adv.setCheckable(True)
        self.btn_adv.setChecked(False)
        self.btn_adv.setFlat(True)
        f_run.addRow(self.btn_adv)
        self._adv_widget = QWidget()
        f_adv = QFormLayout(self._adv_widget)
        f_adv.setContentsMargins(0, 0, 0, 0)
        self.sp_block = QSpinBox()
        self.sp_block.setRange(16, 2000)
        self.sp_block.setValue(64)
        self.sp_block.setSingleStep(16)
        self.sp_block.setSuffix(" 点/推送")
        self.sp_block.setToolTip(
            "采集进程每次打包送给界面的采样点数。\n"
            "只影响内部通信节奏，不改变曲线形状与最终数据。\n"
            "经验规则：对应时长应小于界面刷新间隔（16 ms），\n"
            "6.5 kHz 下 64 点 ≈ 10 ms；设太大会变成“两帧才更新一次”，\n"
            "画面看起来一跳一跳的。")
        f_adv.addRow("推送粒度", self.sp_block)
        self._adv_widget.setVisible(False)
        f_run.addRow(self._adv_widget)
        pl.addWidget(gb_run)

        # 信号处理（决定测到的温升是否真实）
        gb_sig = QGroupBox("信号处理")
        f_sig = QFormLayout(gb_sig)
        # 常显：启动即自动读取，不需要手动点按钮。
        self.lbl_sig = QLabel("正在读取设备设置…")
        self.lbl_sig.setWordWrap(True)
        f_sig.addRow(self.lbl_sig)

        # 平均时间：输入框 + 明确的「应用」按钮。
        # 输入框本身**不**直接写设备（避免边打字边发串口命令），
        # 但按钮必须写清楚它做的是"应用框里的值"，而不是只有"设成 1 ms"。
        self.sp_avg = QSpinBox()
        self.sp_avg.setRange(1, 65000)
        self.sp_avg.setValue(1)
        self.sp_avg.setSuffix(" ms")
        self.sp_avg.setKeyboardTracking(False)
        self.sp_avg.setToolTip(
            "平均时间常数（一阶低通），不是滑动窗口。出厂默认 100 ms。\n"
            "改完按回车，或点下面的「应用」按钮写入设备。\n"
            "LFA 测量应设为最小 1 ms：100 ms 会把温升前沿抹平、使半升温时间偏大。\n"
            "注意：静止物体上看不出差别，它只在温度有变化时才显现。")
        f_sig.addRow("平均时间", self.sp_avg)

        self.btn_avg_apply = QPushButton("应用平均时间（写入设备）")
        self.btn_avg_apply.setToolTip(
            "把左边输入框里的值写入测温仪，并回读确认。\n"
            "快捷键：在输入框里按回车效果相同。")
        f_sig.addRow(self.btn_avg_apply)

        self.btn_avg_lfa = QPushButton("设为 1 ms + 关保持（LFA 推荐）")
        self.btn_avg_lfa.setToolTip(
            "把平均时间设为 1 ms 并关闭保持模式，适用于 LFA 测量。\n"
            "这只是个快捷方式，不会使用左边输入框里的值。")
        f_sig.addRow(self.btn_avg_lfa)
        pl.addWidget(gb_sig)

        # 显示
        gb_view = QGroupBox("显示")
        f_view = QFormLayout(gb_view)
        self.cb_span = QComboBox()
        for label, _ in SPAN_CHOICES:
            self.cb_span.addItem(label)
        self.cb_span.setCurrentIndex(0)
        f_view.addRow("时间跨度", self.cb_span)
        self.btn_follow = QPushButton("回到跟随")
        f_view.addRow(self.btn_follow)
        # 温度单位：只影响显示，内部与 CSV 一律 °C
        self.cb_unit = QComboBox()
        self.cb_unit.addItem("°C", "C")
        self.cb_unit.addItem("K", "K")
        self.cb_unit.setToolTip(
            "曲线的纵轴单位。内部数据与导出的 CSV 始终是 °C，\n"
            "切换单位只改变显示与实验结果的标注文字。")
        f_view.addRow("温度单位", self.cb_unit)
        pl.addWidget(gb_view)

        # 读数
        gb_now = QGroupBox("当前读数")
        f_now = QFormLayout(gb_now)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.lbl_clock = QLabel("--:--:--.---")
        self.lbl_temp = QLabel("--.- °C")
        self.lbl_rate = QLabel("-- Hz")
        self.lbl_count = QLabel("0")
        for w, txt in ((self.lbl_clock, None), (self.lbl_temp, None),
                       (self.lbl_rate, None), (self.lbl_count, None)):
            w.setFont(mono)
        self.lbl_clock.setStyleSheet("font-size: 17px; font-weight: 600;")
        self.lbl_temp.setStyleSheet("font-size: 26px; font-weight: 700; color:#c0392b;")
        # 这一组的标签压在时间数字的左边，时间本身 17px 等宽已经要 194 px，
        # 再加 48 px 标签就放不进 260 px 的栏——把标签放到数值上方更省宽。
        f_now.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows)
        f_now.addRow("墙钟时间", self.lbl_clock)
        f_now.addRow("温度", self.lbl_temp)
        f_now.addRow("采样率", self.lbl_rate)
        f_now.addRow("样本数", self.lbl_count)
        pl.addWidget(gb_now)
        pl.addStretch(1)

        root.addWidget(panel)

        # 中栏：实验配置（本次实验的信息 + 开始/结束）
        root.addWidget(self._build_experiment_panel())

        # 右侧曲线（占大部分面积）
        self.plot = LivePlot(self.store)
        self.plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plot.setMinimumWidth(600)
        root.addWidget(self.plot, 1)

        # 左栏与配置栏都固定宽，曲线吃掉其余空间；显式指定拉伸因子，
        # 保证拉大窗口时多出来的宽度全部给曲线，而不是被两栏分走。
        root.setStretch(0, 0)
        root.setStretch(1, 0)
        root.setStretch(2, 1)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("就绪：选择串口后点击「开始实验」")

    def _build_experiment_panel(self) -> QWidget:
        """实验配置栏：一次实验的描述信息，以及开始/结束按钮。"""
        # 宽 318：实测最宽的一行是"500.0 J/(kg·K)"（176 px 文本 + 输入框内边
        # 距 + 左侧标签），248 px 时被截成"500.0 J/(k"，看不出单位。
        panel = QWidget()
        panel.setFixedWidth(318)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 0)

        gb_cfg = QGroupBox("实验配置")
        f = QFormLayout(gb_cfg)

        self.sp_ambient = _dspin(0.0, 1000.0, 300.0, 1.0, " K")
        self.sp_ambient.setToolTip(
            "样品所处的环境温度（K），默认 300 K。\n"
            "加热片会把样品加热到高于室温，程序无法自动判定实际环境温度，\n"
            "请在温度稳定后手动填入这里的读数。")
        f.addRow("环境温度", self.sp_ambient)

        self.sp_power = _dspin(0.0, 10000.0, 10.0, 0.5, " W")
        f.addRow("激光功率", self.sp_power)

        self.sp_pulsew = _dspin(0.001, 1000.0, 0.1, 0.01, " s")
        self.sp_pulsew.setToolTip("单个脉冲的激光持续时间。用于识别峰的合并窗口。")
        f.addRow("激光脉冲时间", self.sp_pulsew)

        self.sp_pulsen = QSpinBox()
        self.sp_pulsen.setRange(1, 100)
        self.sp_pulsen.setValue(1)
        self.sp_pulsen.setToolTip("脉冲数，必须是 >= 1 的整数。\n"
                                  "每个脉冲 = 电磁铁通电一次（挡片移开一次）。")
        f.addRow("脉冲数", self.sp_pulsen)

        self.sp_gap = _dspin(1.0, 600.0, DEFAULT_PULSE_GAP_S, 5.0, " s")
        self.sp_gap.setToolTip(
            "多脉冲时相邻两炮的固定间隔。\n"
            "软件不判断样品是否回温，到点即打下一炮；\n"
            "间隔应取足够长，确保样品在下一次脉冲前回到环境温度。")
        f.addRow("脉冲间隔", self.sp_gap)

        # 样品：下拉可选预设，也可直接输入材料名（此时用默认参数）
        self.cb_material = QComboBox()
        self.cb_material.setEditable(True)
        self.cb_material.addItem("")
        for name in PRESETS:
            self.cb_material.addItem(name)
        self.cb_material.setToolTip(
            "选择预设材料会自动填入比热容与密度；\n"
            "也可以直接输入名称，此时两者取默认值。")
        f.addRow("样品材料", self.cb_material)

        self.sp_heat = _dspin(1.0, 100000.0, DEFAULT_SPECIFIC_HEAT, 10.0,
                              " J/(kg·K)")
        f.addRow("样品比热容", self.sp_heat)

        self.sp_density = _dspin(1.0, 100000.0, DEFAULT_DENSITY, 10.0,
                                 " kg/m³")
        f.addRow("样品密度", self.sp_density)

        self.sp_radius = _dspin(0.1, 1000.0, 10.0, 1.0, " mm")
        self.sp_radius.setToolTip(
            "红外测温点离激光光斑中心的距离 r。\n"
            "二维线源模型里 α ∝ r²，这个值错了 α 会平方级地错。")
        f.addRow("测温半径", self.sp_radius)

        self.sp_thick = _dspin(0.01, 200.0, DEFAULT_THICKNESS_MM, 0.1, " mm")
        self.sp_thick.setToolTip(
            "样品厚度。模型把激光功率折算成「单位厚度」的功率 P=功率×吸收率/厚度，\n"
            "所以 k 与厚度成反比。")
        f.addRow("样品厚度", self.sp_thick)

        self.sp_abs = _dspin(0.0, 1.0, 1.0, 0.05, "")
        self.sp_abs.setDecimals(3)
        self.sp_abs.setToolTip(
            "样品表面对 1064 nm 的吸收率（0~1）。抛光金属远小于 1，\n"
            "它是 k 绝对值最大的不确定来源。")
        f.addRow("表面吸收率", self.sp_abs)

        self.sp_rise = _dspin(0.0, 200.0, 0.0, 5.0, " ms")
        self.sp_rise.setToolTip(
            "挡片移开时的通光过渡时间（0 = 理想阶跃）。\n"
            "挡片不可能瞬间移开，中间会经过「挡住半个光斑」的时刻。\n"
            "实测：过渡 10 ms 约压低峰高 5%（→k 偏低 5%），50 ms 压低 19%。\n"
            "它几乎不影响 α。不确定就填 0，此时 k 的结果偏高。")
        f.addRow("遮挡过渡", self.sp_rise)
        pl.addWidget(gb_cfg)

        gb_run = QGroupBox("实验控制")
        f_run = QFormLayout(gb_run)
        self.btn_exp_start = QPushButton("开始实验")
        self.btn_exp_start.setToolTip(
            "连接激光触发，先预采集约 0.6 s 基线，然后由单片机施加激光脉冲；\n"
            "**脉冲真正开始的时刻**（板载时间戳换算后）记为时间零点。")
        self.btn_exp_stop = QPushButton("结束实验")
        self.btn_exp_stop.setEnabled(False)
        f_run.addRow(self.btn_exp_start)
        f_run.addRow(self.btn_exp_stop)
        self.lbl_exp_state = QLabel("未开始")
        self.lbl_exp_state.setWordWrap(True)
        f_run.addRow(self.lbl_exp_state)
        pl.addWidget(gb_run)

        # 激光触发链路：电磁铁（UNO + 继电器）是"激光脉冲"的执行者，
        # 它同时也是时间零点的来源，所以放在实验栏里而不是左栏。
        gb_trig = QGroupBox("激光触发（电磁铁）")
        f_trig = QFormLayout(gb_trig)
        self.cb_trig_port = QComboBox()
        self.btn_trig_scan = QPushButton("刷新")
        row_t = QHBoxLayout()
        row_t.addWidget(self.cb_trig_port, 1)
        row_t.addWidget(self.btn_trig_scan)
        f_trig.addRow("串口", _wrap(row_t))
        self.btn_trig_connect = QPushButton("连接电磁铁")
        f_trig.addRow(self.btn_trig_connect)
        self.lbl_trig = QLabel("未连接")
        self.lbl_trig.setWordWrap(True)
        f_trig.addRow(self.lbl_trig)
        pl.addWidget(gb_trig)

        # 加热片：同一块 UNO 的 D9 PWM → MOSFET → 圆形加热片，用来改变环境温度。
        # 开始实验后占空比锁定，不能在中途改变热边界条件。
        gb_heat = QGroupBox("加热片（温控）")
        f_heat = QFormLayout(gb_heat)
        self.heat_pct = QSlider(Qt.Orientation.Horizontal)
        self.heat_pct.setRange(0, 100)
        self.heat_pct.setTickInterval(10)
        self.heat_pct.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.heat_spin = QSpinBox()
        self.heat_spin.setRange(0, 100)
        self.heat_spin.setSuffix(" %")
        self.heat_pct.valueChanged.connect(self.heat_spin.setValue)
        self.heat_spin.valueChanged.connect(self.heat_pct.setValue)
        row_h = QHBoxLayout()
        row_h.addWidget(self.heat_pct, 1)
        row_h.addWidget(self.heat_spin)
        f_heat.addRow("占空比", _wrap(row_h))
        self.btn_heat_apply = QPushButton("设定功率")
        self.btn_heat_apply.setToolTip(
            "把占空比写入 UNO（D9 PWM）。需要先「连接电磁铁」（同一块板）。\n"
            "占空比 >0 时后台每秒重发一次心跳，固件 5 s 收不到会自动关断。")
        self.btn_heat_off = QPushButton("立即关断")
        self.btn_heat_off.setStyleSheet(
            "QPushButton{background:#c0392b;color:white;font-weight:600;}"
            "QPushButton:disabled{background:#e0b4ae;}")
        row_hb = QHBoxLayout()
        row_hb.addWidget(self.btn_heat_apply)
        row_hb.addWidget(self.btn_heat_off)
        f_heat.addRow(_wrap(row_hb))
        self.lbl_heat = QLabel("未连接")
        self.lbl_heat.setWordWrap(True)
        f_heat.addRow(self.lbl_heat)
        pl.addWidget(gb_heat)

        pl.addStretch(1)
        return panel

    def _fill_ports(self) -> None:
        """同时填充测温仪与电磁铁两个串口下拉框。

        两个设备各要一个串口，靠 USB 描述区分：测温仪是 Optris 的 USB
        串行设备（VID 0x1FC9 附近），电磁铁是 CH340（VID 0x1A86）。
        识别不出来时把全部可用口都列出来，让用户自己选——宁可选错，
        也不要因为"猜错"让设备选不到。
        """
        import serial.tools.list_ports as lp

        ports = []
        for p in sorted(lp.comports(), key=lambda x: x.device):
            hwid = p.hwid or ""
            if "BTHENUM" in hwid:          # 蓝牙虚拟串口，与课题无关
                continue
            ports.append(p)

        cur = self.cb_port.currentData()
        self.cb_port.clear()
        # 测温仪 VID 0x3235 排在最前：COM9 是电磁铁的 CH340，两个口都列出来
        # （宁可选错也不让设备选不到），但默认选中测温仪那一个。
        ports.sort(key=lambda p: (p.vid != 0x3235, p.device))
        for p in ports:
            # 只显示端口号：完整描述（"USB 串行设备"）会把这个下拉框撑到
            # 截断，而它旁边还有一个「刷新串口」按钮，横向空间有限。
            # 完整描述放进条目提示里，悬停可见。
            self.cb_port.addItem(p.device, p.device)
            self.cb_port.setItemData(
                self.cb_port.count() - 1,
                f"{p.device} — {(p.description or '').strip()}\n{p.hwid or ''}",
                Qt.ItemDataRole.ToolTipRole)
        if cur:
            idx = self.cb_port.findData(cur)
            if idx >= 0:
                self.cb_port.setCurrentIndex(idx)

        # 电磁铁：只列 CH340（UNO 的 USB-串口芯片），有多个时按口序
        # （_build_ui 里第一次调用本函数时，实验栏还没建出来，跳过）
        if not hasattr(self, "cb_trig_port"):
            return
        cur_t = self.cb_trig_port.currentData()
        self.cb_trig_port.clear()
        for p in ports:
            if p.vid == 0x1A86:
                self.cb_trig_port.addItem(p.device, p.device)
        if cur_t:
            idx = self.cb_trig_port.findData(cur_t)
            if idx >= 0:
                self.cb_trig_port.setCurrentIndex(idx)

    # ---------------- 激光触发 ----------------
    def _on_trig_connect(self) -> None:
        if self.trig.state == "ready":
            self.trig.close()
            self._render_trigger()
            return
        # 卡在 connecting（后台线程没回应）时点按钮 = 强制重来：
        # 先关掉旧串口，让状态回到 disconnected，再走正常连接流程。
        if self.trig.state == "connecting" and self.trig.stuck_seconds > 0:
            self.trig.close()
            self._render_trigger()
            self.statusBar().showMessage("已放弃上一次连接，正在重试 …")
        port = self.cb_trig_port.currentData()
        if not port:
            QMessageBox.warning(
                self, "没有串口",
                "没有找到 CH340 串口。请确认 UNO 已插好，然后点「刷新」。")
            return
        if not self.trig.open_async(port):
            # 没起来就别把按钮锁上：否则用户点一次就永久卡在灰按钮上
            self._render_trigger()
            self.statusBar().showMessage(self.trig.message or "连接未启动")
            return
        self._render_trigger()

    def _render_trigger(self) -> None:
        """把触发链路的状态搬到界面上。**每个状态都必须重新启用按钮**。

        曾经的坑：只把 ready / error 两个分支写全，connecting 分支没有
        `setEnabled(True)`。连接是在后台线程里做的，线程结束时状态直接从
        "connecting" 变成 "ready"——而 `_on_refresh` 又只在 busy 或
        connecting 时才刷新界面，于是同一个 16 ms 里状态已经是 ready、
        界面却永远停在「正在打开 COM9 …」，按钮也一直灰着。
        """
        st = self.trig.snapshot()
        state = st["state"]
        if state == "ready":
            self.lbl_trig.setText(
                f"✓ {st['port']}　固件 v{st['firmware']}\n"
                f"零点精度 ±{st['uncertainty_ms']:.2f} ms")
            self.lbl_trig.setStyleSheet("color:#1a7f37;font-weight:600;")
            self.btn_trig_connect.setText("断开")
        elif state == "connecting":
            secs = self.trig.stuck_seconds
            if secs > 15.0:
                self.lbl_trig.setText(
                    f"⚠ 连接卡住 {secs:.0f} s，后台没有回应。\n"
                    "点「重试连接」会重开一次串口；仍不行请拔插 USB。")
                self.lbl_trig.setStyleSheet(
                    "color:#c0392b;font-weight:600;")
                self.btn_trig_connect.setText("重试连接")
                self.btn_trig_connect.setEnabled(True)
                return
            self.lbl_trig.setText(
                f"{st['message']}\n{secs:.1f} s（正常 <5 s）")
            self.lbl_trig.setStyleSheet("color:#b8860b;font-weight:600;")
            self.btn_trig_connect.setText("连接中…")
        elif state == "error":
            self.lbl_trig.setText("⚠ " + st["message"])
            self.lbl_trig.setStyleSheet("color:#c0392b;font-weight:600;")
            self.btn_trig_connect.setText("重新连接")
        else:
            self.lbl_trig.setText("未连接")
            self.lbl_trig.setStyleSheet("")
            self.btn_trig_connect.setText("连接电磁铁")
        # 只有"真正在连"的时候才禁用按钮；其余任何状态都必须可点，
        # 否则一次超时就把用户锁死在这个界面上。
        self.btn_trig_connect.setEnabled(state != "connecting")
        self._render_heat()

    # ---------------- 加热片 ----------------
    def _heat_can_edit(self) -> bool:
        st = self.trig.snapshot()
        return st["state"] == "ready" and not self._heat_locked

    def _render_heat(self) -> None:
        st = self.trig.snapshot()
        ready = st["state"] == "ready"
        editable = ready and not self._heat_locked
        self.heat_pct.setEnabled(editable)
        self.heat_spin.setEnabled(editable)
        self.btn_heat_apply.setEnabled(editable)
        self.btn_heat_off.setEnabled(editable)
        err = st.get("heat_error") or ""
        if not ready:
            if self._heat_locked:
                self.lbl_heat.setText("加热已锁定（实验进行中）")
                self.lbl_heat.setStyleSheet("color:#b8860b;font-weight:600;")
            else:
                self.lbl_heat.setText("未连接（先连接电磁铁，同一块 UNO）")
                self.lbl_heat.setStyleSheet("color:#666;")
            return
        if self._heat_locked:
            self.lbl_heat.setText(
                f"已锁定：{st['heat_applied']} %（实验结束后解锁）")
            self.lbl_heat.setStyleSheet("color:#b8860b;font-weight:600;")
        elif err:
            self.lbl_heat.setText("⚠ " + err)
            self.lbl_heat.setStyleSheet("color:#c0392b;font-weight:600;")
        elif st["heat_applied"] > 0:
            self.lbl_heat.setText(
                f"加热中：{st['heat_applied']} %（D9 PWM，心跳保持）")
            self.lbl_heat.setStyleSheet("color:#1a7f37;font-weight:600;")
        else:
            self.lbl_heat.setText("已连接，未加热（0 %）")
            self.lbl_heat.setStyleSheet("color:#666;")

    def _on_heat_apply(self) -> None:
        if self._heat_locked:
            self.statusBar().showMessage("实验进行中，加热占空比已锁定")
            return
        if self.trig.state != "ready":
            QMessageBox.warning(
                self, "未连接",
                "加热片与电磁铁在同一块 UNO 上，请先点「连接电磁铁」。")
            return
        pct = int(self.heat_spin.value())
        if not self.trig.set_heat_async(pct):
            self.statusBar().showMessage("加热命令未能提交（链路未就绪）")
            return
        self.statusBar().showMessage(
            f"已提交加热占空比 {pct} %" + ("（保持心跳）" if pct > 0 else ""))
        self._render_heat()

    def _on_heat_off(self) -> None:
        if self._heat_locked:
            self.statusBar().showMessage("实验进行中，加热占空比已锁定")
            return
        if self.trig.state != "ready":
            return
        self.trig.heat_off_async()
        self.heat_pct.setValue(0)
        self.statusBar().showMessage("已提交关断加热片")
        self._render_heat()

    def _set_heat_locked(self, locked: bool) -> None:
        self._heat_locked = bool(locked)
        self._render_heat()

    # ---------------- 信号 ----------------
    def _connect(self) -> None:
        self.btn_rescan.clicked.connect(self._on_rescan)
        self.cb_port.currentIndexChanged.connect(
            lambda _i: self.refresh_device_settings(auto=True))
        self.btn_avg_apply.clicked.connect(self._apply_avg_value)
        self.btn_avg_lfa.clicked.connect(self._apply_lfa_setup)
        self.btn_adv.toggled.connect(self._on_adv_toggled)
        # 输入框回车 = 点「应用」。用 editingFinished 而不是 valueChanged：
        # 前者只在用户真正结束编辑（回车/失焦）时发一次，后者会在
        # 上下箭头、程序同步设备真值时也发，容易误触发写设备。
        self.sp_avg.editingFinished.connect(self._apply_avg_value)
        self.btn_start.clicked.connect(self._start)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_export.clicked.connect(self._export)
        self.btn_clear.clicked.connect(self._clear)
        self.cb_span.currentIndexChanged.connect(self._on_span_changed)
        self.btn_follow.clicked.connect(self.plot.resume_follow)
        self.plot.view_changed.connect(self._on_view_changed)
        self.cb_unit.currentIndexChanged.connect(self._on_unit_changed)

        # 实验
        self.btn_exp_start.clicked.connect(self._start_experiment)
        self.btn_exp_stop.clicked.connect(self._stop_experiment)
        self.cb_material.currentTextChanged.connect(self._on_material_changed)

        # 激光触发
        self.btn_trig_scan.clicked.connect(self._on_rescan)
        self.btn_trig_connect.clicked.connect(self._on_trig_connect)

        # 加热片
        self.btn_heat_apply.clicked.connect(self._on_heat_apply)
        self.btn_heat_off.clicked.connect(self._on_heat_off)

        self.acq.block_ready.connect(self._on_block)
        self.acq.opened.connect(self._on_opened)
        self.acq.failed.connect(self._on_failed)
        self.acq.stopped.connect(self._on_stopped)

    def _on_unit_changed(self) -> None:
        self.current_unit = self.cb_unit.currentData() or "C"
        self.plot.set_temp_unit(self.current_unit)
        self._dirty = True

    def _on_material_changed(self, name: str) -> None:
        """选择预设材料时自动填入比热容与密度。

        用户手动输入材料名时（不在预设里）不覆盖他已改过的数值——
        否则改完参数再补个名字，数值就被悄悄重置了。
        """
        name = (name or "").strip()
        if name in PRESETS:
            heat, dens = PRESETS[name]
            self.sp_heat.setValue(heat)
            self.sp_density.setValue(dens)

    def _on_adv_toggled(self, checked: bool) -> None:
        self._adv_widget.setVisible(checked)
        self.btn_adv.setText("高级 ▾" if checked else "高级 ▸")

    def _on_rescan(self) -> None:
        self._fill_ports()
        self.refresh_device_settings(auto=True)

    # ---------------- 信号处理设置 ----------------
    def _open_device(self):
        """打开一次测温仪连接（静默版，不弹窗）。返回设备对象或 None。"""
        if self.acq.is_running:
            return None
        port = self.cb_port.currentData()
        if not port:
            return None
        from .optris import OptrisCT4M

        dev = OptrisCT4M(port, int(self.cb_baud.currentText()))
        try:
            dev.open()
            return dev
        except Exception:
            return None

    def refresh_device_settings(self, auto: bool = False) -> None:
        """读取并常显设备的信号处理设置与连接状态。

        采集前会自动调用（见 :meth:`_start`），界面启动和换串口时也会调用，
        因此去掉了原来那个"点了看不出变化"的手动按钮。

        "测温仪 → 状态"这一行也在这里更新：之前只有开始采集后的
        `_on_opened` 会写它，设备插着、能读出设置，状态栏却一直显示
        "未连接"，用户会误以为测温仪没连上。
        """
        if self.acq.is_running:
            return
        dev = self._open_device()
        if dev is None:
            self.lbl_sig.setText("⚠ 未连接设备")
            self.lbl_sig.setStyleSheet("color:#c0392b; font-weight:600;")
            self._signal_state = None
            self.lbl_dev.setText("未连接")
            self.lbl_dev.setStyleSheet("color:#c0392b; font-weight:600;")
            return
        try:
            self._signal_state = (dev.read_averaging_time_ms(),
                                  dev.read_smart_averaging(),
                                  dev.read_hold_mode())
            try:
                info = dev.identify()
            except Exception:
                info = None
        finally:
            dev.close()
        if info is not None:
            self.lbl_dev.setText(f"{info.port} @ {info.baudrate}\n"
                                 f"SN {info.serial_number}  FW {info.firmware}")
            self.lbl_dev.setStyleSheet("color:#1a7f37; font-weight:600;")
            self.device_info = info
        else:
            self.lbl_dev.setText(f"{self.cb_port.currentData()} 已打开（设备信息读取失败）")
            self.lbl_dev.setStyleSheet("color:#b8860b; font-weight:600;")
        self._render_signal_state()

    def _write_device_settings(self, avg_ms: int | None = None,
                               hold: int | None = None) -> bool:
        """把设置写入设备并回读确认。返回是否成功。

        ``avg_ms`` / ``hold`` 为 None 表示该项不动。这里是唯一的写设备入口，
        两个按钮都走它，避免"某个入口忘了回读"这类不一致。
        """
        if self.acq.is_running:
            self.statusBar().showMessage("采集中不能改设备设置，请先停止采集。")
            self._sync_avg_spinbox()
            return False
        if getattr(self, "_avg_writing", False):
            return False

        self._avg_writing = True
        try:
            dev = self._open_device()
            if dev is None:
                self.statusBar().showMessage(
                    f"⚠ 无法打开 {self.cb_port.currentData()}，设置未改变")
                self._sync_avg_spinbox()
                return False
            try:
                ok = True
                if avg_ms is not None:
                    ok &= dev.set_averaging_time_ms(avg_ms)
                if hold is not None:
                    ok &= dev.set_hold_mode(hold)
                # 无论成败都回读一次，界面永远显示设备真值而不是我们的意图
                self._signal_state = (dev.read_averaging_time_ms(),
                                      dev.read_smart_averaging(),
                                      dev.read_hold_mode())
            finally:
                dev.close()
        finally:
            self._avg_writing = False

        self._render_signal_state()
        real = self._signal_state[0]
        if ok and (avg_ms is None or real == avg_ms):
            extra = "，保持已关闭" if hold == 0 else ""
            self.statusBar().showMessage(
                f"已写入设备：平均 {real} ms{extra}（已回读确认）")
        else:
            self.statusBar().showMessage(
                f"⚠ 写入失败，设备实际为 {real} ms")
            self._sync_avg_spinbox()
        return bool(ok and (avg_ms is None or real == avg_ms))

    def _apply_avg_value(self) -> None:
        """「应用平均时间」/ 输入框回车：把框里的值写入设备。"""
        self._write_device_settings(avg_ms=int(self.sp_avg.value()))

    def _apply_lfa_setup(self) -> None:
        """「设为 1 ms + 关保持」：LFA 推荐的固定配置（不使用框里的值）。"""
        if self._write_device_settings(avg_ms=1, hold=0):
            self.statusBar().showMessage(
                "已写入设备：平均 1 ms，保持已关闭（已回读确认）")

    def _sync_avg_spinbox(self) -> None:
        """把数字框同步成设备的真实值（blockSignals 防误触发写设备）。

        ``_signal_state`` 在"没插 USB / 设备无响应"时是 ``None``（见
        :meth:`refresh_device_settings`），所以这里不能直接下标——那样
        拔掉设备后点一下「应用平均时间」就会抛 ``TypeError``（实测必现）。
        """
        state = getattr(self, "_signal_state", None)
        if not state:
            return
        avg = state[0]
        if avg is None:
            return
        blocked = self.sp_avg.blockSignals(True)
        try:
            self.sp_avg.setValue(int(avg))
        finally:
            self.sp_avg.blockSignals(blocked)

    def _render_signal_state(self) -> None:
        avg, smart, hold = getattr(self, "_signal_state", (None, None, None))
        if avg is None:
            self.lbl_sig.setText("⚠ 设备无响应")
            self.lbl_sig.setStyleSheet("color:#c0392b; font-weight:600;")
            return
        self._sync_avg_spinbox()
        hold_txt = {0: "关", 1: "峰值保持", 2: "谷值保持"}.get(hold, str(hold))
        lines = [f"设备当前：平均 {avg} ms　智能 {'开' if smart else '关'}　"
                 f"保持 {hold_txt}"]

        warn = []
        if avg > 1:
            warn.append("平均时间过大，会抹平升温沿")
        if hold not in (None, 0):
            warn.append("保持模式会粘住峰值")
        if smart:
            warn.append("智能平均在大边沿处会改变时间常数")

        if warn:
            self.lbl_sig.setStyleSheet("color:#c0392b; font-weight:600;")
            lines.append("⚠ " + "；".join(warn))
        else:
            self.lbl_sig.setStyleSheet("color:#1a7f37; font-weight:600;")
            lines.append("✓ 适合 LFA 测量")
        self.lbl_sig.setText("\n".join(lines))

    def _ensure_signal_ready(self) -> bool:
        """采集前检查设备信号处理设置；返回 False 表示用户选择放弃。

        为什么必须检查：平均时间是**一阶低通时间常数**，出厂 100 ms 会把
        LFA 的温升前沿整体平滑掉，导致半升温时间偏大，而且从曲线上看不出来
        ——这是最容易悄悄毁掉一次测量的设置。
        """
        # 采集前自动读取一次，保证显示的是"此刻"的真实设置
        self.refresh_device_settings(auto=True)
        state = getattr(self, "_signal_state", None)
        if state is None:
            return True          # 读不到就不拦，交给采集线程报错

        avg, smart, hold = state
        problems = []
        if avg is not None and avg > 20:
            problems.append(f"平均时间 {avg} ms（建议 1 ms）")
        if hold not in (None, 0):
            problems.append("保持模式未关闭")

        if not problems:
            return True
        ans = QMessageBox.question(
            self, "信号处理设置不适合 LFA",
            "设备当前设置：\n  " + "\n  ".join(problems) +
            "\n\n这会抹平温升前沿、使半升温时间偏大，且从曲线上看不出来。\n"
            "建议先点「设为 1 ms + 关保持（LFA 推荐）」。\n\n仍要以当前设置继续采集吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return ans == QMessageBox.Yes

    def _start(self) -> None:
        port = self.cb_port.currentData()
        if not port:
            QMessageBox.warning(self, "无串口", "没有可用串口，请检查测温仪连接。")
            return
        cfg = AcquisitionConfig(
            port=port,
            baudrate=int(self.cb_baud.currentText()),
            block_size=self.sp_block.value(),
        )
        # 平均时间过大时提醒：这会直接抹平温升前沿，是不易察觉的系统性误差
        if not self._ensure_signal_ready():
            return

        self.store.clear()
        self.zero_wall_ns = None
        self.plot.set_zero_time(None)
        # 会话起点用当前墙钟；worker 的首点会略晚于它，导出时以首点为准
        self.plot.start_session(self.timebase.wall_now())
        self._follow_started = False

        self.acq.start(cfg)
        self.btn_start.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.statusBar().showMessage(f"正在打开 {port} …")
    # ---------------- 实验 ----------------
    def _collect_config(self) -> ExperimentConfig:
        """从界面读取一次实验配置。"""
        return ExperimentConfig(
            ambient_k=float(self.sp_ambient.value()),
            laser_power_w=float(self.sp_power.value()),
            pulse_width_s=float(self.sp_pulsew.value()),
            pulse_count=int(self.sp_pulsen.value()),
            pulse_gap_s=float(self.sp_gap.value()),
            material=(self.cb_material.currentText() or "").strip(),
            specific_heat=float(self.sp_heat.value()),
            density=float(self.sp_density.value()),
            radius_mm=float(self.sp_radius.value()),
            thickness_mm=float(self.sp_thick.value()),
            absorptivity=float(self.sp_abs.value()),
            shutter_rise_ms=float(self.sp_rise.value()),
        )

    def _start_experiment(self) -> None:
        """开始一次正式实验：此刻即时间零点，整段数据保存到结束为止。"""
        if self.result_win is not None:
            QMessageBox.information(
                self, "请先关闭结果窗口",
                "「实验结果」窗口还开着。关闭它之后才能开始新的实验。")
            return
        if self.acq.is_running:
            QMessageBox.information(
                self, "正在采集", "请先停止当前的预览采集。")
            return

        port = self.cb_port.currentData()
        if not port:
            QMessageBox.warning(self, "无串口", "没有可用串口，请检查测温仪连接。")
            return
        if not self._ensure_signal_ready():
            return
        # 激光侧必须就绪：时间零点由电磁铁动作给出，没有它就没有零点，
        # 数据只能算"温度记录"而不是"一次 LFA 脉冲实验"。
        if self.trig.state != "ready":
            QMessageBox.warning(
                self, "激光触发未连接",
                "「激光触发（电磁铁）」还没连上。\n\n"
                "先确认 UNO 的 USB 插好、点「连接电磁铁」，看到绿色的"
                "「✓ COMx 固件 v…」之后才能开始实验——\n"
                "时间零点要靠它给出的板载时间戳，否则无法确定脉冲起点。")
            return

        cfg = self._collect_config()
        cfg.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        cfg.zero_wall_ns = 0             # 真正开火后填
        cfg.trigger_port = self.trig.port

        self.store.clear()
        self.zero_wall_ns = None
        self._zero_perf_ns = None
        self.exp_cfg = cfg
        self._fire_result = None
        self._exp_phase = "starting"
        self._pre_roll_started = False
        self._fire_seq_seen = -1
        # 多脉冲时序：逐炮记录零点、间隔、是否回温
        self._pulse_idx = 0
        self._pulse_total = max(1, int(cfg.pulse_count))
        self._pulse_zeros_ns = []
        self._pulse_waits_s = []
        self._baseline_c = 0.0
        self.plot.clear_pulse_markers()
        #: arming 阶段的兜底超时（perf_counter 时刻）。采集端一块数据都推不上来
        #: 时（子进程起不来、串口无响应），不能永远停在"建立基线"——
        #: 那样按钮全灰、用户只能杀进程。到点仍未开火就明确报错中止。
        self._arm_hard_deadline = 0.0

        acq_cfg = AcquisitionConfig(
            port=port,
            baudrate=int(self.cb_baud.currentText()),
            block_size=self.sp_block.value(),
        )
        # 先按墙钟出图：此时零点还不知道（要等板子回报通电时刻）。
        # 开火后立刻切到相对时间，横轴 0 = 真正的出光时刻。
        self.plot.start_session(self.timebase.wall_now())
        self.plot.set_rel_mode(False)
        self.plot.set_zero_time(None)
        self.plot.set_zero_perf(None)
        self._follow_started = False

        self.acq.start(acq_cfg)
        self.btn_exp_start.setEnabled(False)
        self.btn_exp_stop.setEnabled(False)      # 开火前不能结束
        self.btn_start.setEnabled(False)
        self._set_heat_locked(True)              # 实验开始后不能改占空比
        self.lbl_exp_state.setText("正在建立基线 …")
        self.lbl_exp_state.setStyleSheet("color:#b8860b;font-weight:600;")
        self.statusBar().showMessage("正在建立基线，随后自动施加激光脉冲 …")
        # 采集端若 8 s 还拿不到任何数据，就不必再等了（正常情况 <1 s）
        self._arm_hard_deadline = time.perf_counter() + 8.0
        self._arm_timer.start()

    def _arm_after_pre_roll(self) -> None:
        """首批数据到手后开始计时：预采集 ``PRE_ROLL_MS`` 再开火。

        为什么要等首批数据：开火是有代价的（激光打一次样品就多一次热历史），
        若采集进程还没真正开始（spawn 要 ~300 ms），零点之前的基线就是空的，
        判定温升时就失去了本底参照。
        """
        if self._exp_phase != "arming":
            return
        if not self._pre_roll_started:
            # 首批数据还没到，倒计时起点未知；等 _on_block 把它立起来
            return
        remain = self._arm_deadline - time.perf_counter()
        if remain > 0:
            self.lbl_exp_state.setText(
                f"正在建立基线 …\n{remain * 1000:.0f} ms 后施加脉冲")
            return
        self._arm_timer.stop()
        self._exp_phase = "firing"
        # 多脉冲 = 重复单脉冲：**每次只让固件打一炮**，回温后由软件再发下一炮。
        # 不再用固件的 TRAIN 连发——那样软件完全不知道每炮的零点，
        # 就没法给每个单脉冲一个独立的时间基准。
        on_ms = max(1, int(round(self.exp_cfg.pulse_width_s * 1000)))
        self.lbl_exp_state.setText(
            f"正在施加脉冲 {self._pulse_idx + 1}/{self._pulse_total}"
            f"（{on_ms} ms）…")
        self.statusBar().showMessage(
            f"已发出触发命令：第 {self._pulse_idx + 1} 炮，脉宽 {on_ms} ms")
        if not self.trig.fire_async(on_ms=on_ms, n_pulses=1, off_ms=0):
            self._on_fire_failed("触发链路忙或已断开，未能施加脉冲")
            return
        # 这里**不能**停掉定时器：脉冲的结束回报要在 firing 阶段轮询。
        # 早先版本停掉了它，结果"等回报"完全依赖界面的 16 ms 重绘回调，
        # 一旦重绘抛异常（例如绘图数据形状不一致）实验就会永久卡在"施加脉冲"。
        self._arm_timer.start()

    def _on_arm_tick(self) -> None:
        if self._exp_phase == "starting" and self._arm_hard_deadline:
            if (time.perf_counter() > self._arm_hard_deadline):
                self._on_fire_failed(
                    "采集端 8 s 内没有推上任何数据，无法建立基线。\n"
                    "请检查测温仪串口是否被其他程序占用。")
            return
        if self._exp_phase == "arming":
            self._arm_after_pre_roll()
        elif self._exp_phase == "firing":
            self._poll_fire_result()
        elif self._exp_phase == "waiting":
            self._poll_waiting()

    def _poll_waiting(self) -> None:
        """按固定间隔等下一炮。到点即打，不判断样品是否回温。

        间隔由配置的 ``pulse_gap_s`` 给出，从**本炮零点**起算。软件不判断
        回温的原因：测温仪输出分辨率为 0.1~0.2 °C，高于回温判据所需精度，
        判稳结果只反映量化噪声（实测回温末段 1 s 内极差恒为 1.0 °C，
        全由量化台阶造成）。
        """
        cfg = self.exp_cfg
        if cfg is None:
            return
        now = time.perf_counter()
        remain = self._next_fire_at - now
        if remain > 0:
            self.lbl_exp_state.setText(
                f"已打 {self._pulse_idx}/{self._pulse_total} 炮\n"
                f"{remain:.0f} s 后打下一炮\n"
                f"（固定间隔 {cfg.pulse_gap_s:g} s）")
            return
        self._fire_next_pulse()

    def _fire_next_pulse(self) -> None:
        """立即打下一炮。"""
        self._arm_timer.stop()
        self._exp_phase = "firing"
        on_ms = max(1, int(round(self.exp_cfg.pulse_width_s * 1000)))
        nxt = self._pulse_idx + 1
        self.lbl_exp_state.setText(f"正在施加脉冲 {nxt}/{self._pulse_total} …")
        if not self.trig.fire_async(on_ms=on_ms, n_pulses=1, off_ms=0):
            self._on_fire_failed("触发链路忙或已断开，未能施加脉冲")
            return
        self._arm_timer.start()

    def _poll_fire_result(self) -> None:
        """轮询电磁铁那边有没有开出结果（后台线程完成后置 result_seq）。

        只认**本次**开火的结果：``fire_pending`` 为真时说明后台线程还没走完，
        此时 ``last_result`` 仍是上一轮的值，读它就会把旧结论当成本次的。
        """
        if self.trig.fire_pending:
            return
        res = self.trig.last_result
        if not res.ok:
            self._on_fire_failed(res.reason or "脉冲未施加")
            return

        # ---- 本炮的时间零点：板子记的通电时刻，已换算到 PC 单调时钟 ----
        prev_zero = self._pulse_zeros_ns[-1] if self._pulse_zeros_ns else None
        zero_ns = int(res.zero_perf_ns)
        self._pulse_zeros_ns.append(zero_ns)
        if prev_zero is None:
            self._pulse_waits_s.append(0.0)
            # 全局零点 = 第一炮的零点（结果页的横轴 0）
            self._zero_perf_ns = zero_ns
            zero_wall = self.timebase.wall_from_perf(zero_ns)
            self.zero_wall_ns = int(zero_wall)
            cfg = self.exp_cfg
            cfg.zero_wall_ns = int(zero_wall)
            self.plot.set_zero_perf(zero_ns)
            self.plot.set_rel_mode(True)
            self.plot.set_zero_time(int(zero_wall))
        else:
            self._pulse_waits_s.append((zero_ns - prev_zero) / NS)
            # 逐脉冲竖线：横轴仍是相对第一炮的秒数，后续脉冲各自标一条线
            self.plot.add_pulse_marker(
                (zero_ns - int(self._zero_perf_ns)) / NS,
                f"脉冲 {self._pulse_idx + 1}")
        self._follow_started = True

        cfg = self.exp_cfg
        cfg.start_delay_s = 0.0          # 结束后按实际首点重算
        cfg.trigger_offset_ms = float(res.offset_ms)
        cfg.trigger_uncertainty_ms = float(res.uncertainty_ms)
        cfg.trigger_ok = bool(res.done_ok)

        self._pulse_idx += 1
        self.btn_exp_stop.setEnabled(True)
        self.lbl_exp_state.setStyleSheet("color:#c0392b;font-weight:600;")
        warn = "" if res.done_ok else "\n⚠ 未收到完整的结束回报"

        if self._pulse_idx < self._pulse_total:
            # 还有后续脉冲：按固定间隔等下一炮。
            # 间隔从**本炮零点**起算，这样导出里的脉冲间距与配置值一致。
            self._exp_phase = "waiting"
            gap = max(float(self.exp_cfg.pulse_gap_s), 0.1)
            self._next_fire_at = zero_ns / NS + gap
            self.lbl_exp_state.setText(
                f"已打 {self._pulse_idx}/{self._pulse_total} 炮\n"
                f"{gap:.0f} s 后打下一炮（固定间隔）{warn}")
            self.statusBar().showMessage(
                f"第 {self._pulse_idx} 炮已完成，{gap:g} s 后打下一炮")
            self._arm_timer.start()
            return

        # 全部打完：停在 running，等用户点「结束实验」
        self._exp_phase = "running"
        self._arm_timer.stop()
        self.lbl_exp_state.setText(
            f"已完成全部 {self._pulse_total} 炮\n"
            f"零点 {format_wall(int(self.zero_wall_ns))}\n"
            f"（±{res.uncertainty_ms:.2f} ms）\n"
            f"可以点「结束实验」了{warn}")
        self.statusBar().showMessage(
            f"全部 {self._pulse_total} 炮已完成，"
            f"零点不确定度 ±{res.uncertainty_ms:.2f} ms")

    def _on_fire_failed(self, reason: str) -> None:
        """脉冲没打出去：这次实验没有意义，停采并如实说明。"""
        self._arm_timer.stop()
        self._exp_phase = "idle"
        self.exp_cfg = None
        self.trig.submit_retract()
        self.acq.stop()
        self._reset_experiment_ui()
        QMessageBox.critical(
            self, "激光脉冲未施加",
            f"{reason}\n\n本次实验已中止：没有脉冲就没有时间零点，"
            "采到的只是无扰动的温度记录。\n"
            "挡片已复位到挡光位。请检查电磁铁接线/电源后重试。")
        self.statusBar().showMessage(f"实验中止：{reason}")


    def _stop_experiment(self) -> None:
        """结束实验：停采 → 分析 → 弹出结果窗口。"""
        if self.exp_cfg is None:
            return
        if self._exp_phase in ("starting", "arming", "firing", "waiting"):
            # 还没开火就结束：这次没有脉冲，等于白测
            self._arm_timer.stop()
            self._exp_phase = "idle"
            self.exp_cfg = None
            self.trig.submit_retract()
            self.acq.stop()
            self._reset_experiment_ui()
            self.statusBar().showMessage("已在施加脉冲前结束，本次未记录结果")
            return
        self._exp_phase = "finishing"
        self.btn_exp_stop.setEnabled(False)
        self.lbl_exp_state.setText("正在结束 …")
        self.statusBar().showMessage("正在结束实验 …")
        self.acq.stop()

    def _show_result(self) -> None:
        """实验结束后做分析并打开结果窗口。"""
        from .result_window import ResultWindow

        cfg = self.exp_cfg
        self.exp_cfg = None
        if cfg is None:
            return

        cfg.ended_at = time.strftime("%Y-%m-%d %H:%M:%S")
        n = len(self.store)
        if n == 0:
            QMessageBox.warning(self, "无数据", "本次实验没有采到任何数据。")
            self._reset_experiment_ui()
            return

        t_perf = self.store.t_perf_all
        temp = self.store.temp_all.astype(np.float64)
        # 相对时间零点（脉冲真正开始的时刻）。零点之前已经采到的基线是负时间，
        # 如实保留——它是判"升温了多少"的本底参照。
        t = (t_perf - self.zero_perf_ns()) / NS
        cfg.n_samples = int(n)
        dur = float(t[-1] - t[0]) if n > 1 else 0.0
        cfg.sample_rate_hz = (n - 1) / dur if dur > 0 else 0.0
        # 数据起点相对零点的位置。接了机械遮挡后通常是负值（预采集基线），
        # 早期无触发版本是正值（子进程 spawn 造成的空档）。
        cfg.start_delay_s = float(t[0])

        # 多脉冲时序写进配置：结果页与导出都靠它分段。
        # 零点统一换算成**相对第一炮**的秒数，非法值（0）时退回按配置推算。
        if self._pulse_zeros_ns and self._zero_perf_ns is not None:
            base = int(self._pulse_zeros_ns[0])
            cfg.pulse_zeros_rel_s = [
                (int(z) - base) / NS for z in self._pulse_zeros_ns]
            cfg.pulse_waits_s = list(self._pulse_waits_s)
            # 实际打出的炮数可能少于配置（中途结束），以实际为准
            cfg.pulse_count = len(self._pulse_zeros_ns)
        cfg.baseline_c = float(self._baseline_c)

        res = analyze(t, temp, cfg)
        self._dirty = False

        info = self.device_info
        note = ""
        if info is not None:
            note = f"Optris CT4ML  SN {info.serial_number}  FW {info.firmware}"

        self.result_win = ResultWindow(
            t, temp, cfg, res, unit=self.current_unit,
            device_note=note, parent=self)
        self.result_win.show()
        self.result_win.raise_()
        self.statusBar().showMessage(
            "实验结束，已打开结果窗口" if res.ok else
            f"实验结束，但判定异常：{res.reason}")

    def zero_perf_ns(self) -> int:
        """时间零点对应的 perf 时间戳。

        机械遮挡方案下，零点直接由电磁铁固件回报的板载时间戳给出
        （见 :class:`lfa.trigger.SolenoidLink`），已经是 PC 的
        ``perf_counter_ns()`` 时间基，与采集数据可直接相减，不必再经墙钟换算。
        """
        if self._zero_perf_ns is not None:
            return int(self._zero_perf_ns)
        if self.zero_wall_ns is None:
            return TimeBase.perf_now()
        ap, aw = self.timebase.anchor()
        return int(self.zero_wall_ns) - aw + ap

    def _on_result_closed(self) -> None:
        self.result_win = None
        self._reset_experiment_ui()

    def _reset_experiment_ui(self) -> None:
        self._arm_timer.stop()
        self._exp_phase = "idle"
        self._set_heat_locked(False)             # 实验结束/中止后解锁占空比
        self.btn_exp_start.setEnabled(True)
        self.btn_exp_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.lbl_exp_state.setText("未开始")
        self.lbl_exp_state.setStyleSheet("")

    def _stop(self) -> None:
        self.btn_stop.setEnabled(False)
        self.statusBar().showMessage("正在停止 …")
        self.acq.stop()

    def _on_opened(self, info: DeviceInfo) -> None:
        self.device_info = info
        self.btn_stop.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.lbl_dev.setText(f"{info.port} @ {info.baudrate}\n"
                             f"SN {info.serial_number}  FW {info.firmware}")
        self.statusBar().showMessage("采集中 …")
        # 正式实验：设备一打开就进入"建立基线 → 开火"的流程。
        # 预览采集（exp_cfg 为 None）不触发激光。
        if self.exp_cfg is not None and self._exp_phase == "starting":
            self._exp_phase = "arming"

    def _on_block(self, block) -> None:
        self.store.append_block(block.t_perf_ns, block.t_wall_ns, block.temp_c)
        self._dirty = True          # 有数据才重绘，没数据不白刷
        # 预览采集时用首点确定会话起点，使横轴零点与数据严格对齐。
        # 正式实验不这样做：零点必须由脉冲给出，否则 AM 区间会错位。
        if self.exp_cfg is None:
            if not getattr(self, "_follow_started", False) and len(self.store):
                self.plot.start_session(int(self.store.t_wall_all[0]))
                self._follow_started = True
        elif self._exp_phase == "arming":
            # 首批数据到了：记下基线温度（判"回温"的参照），并开始预采集倒计时。
            if not self._pre_roll_started:
                self._pre_roll_started = True
                temp = self.store.temp_all
                if temp.size:
                    # 预采集段就是零点前的那一小段，此时样品处于环境温度。
                    # 取 80% 分位而不是中位数：刚起步的几块数据里可能混着
                    # 上一炮的余温（不会，但保留这点余量更稳），用分位能避开
                    # 偶发的低值毛刺。
                    self._baseline_c = float(np.percentile(temp, 80.0))
                self._arm_deadline = time.perf_counter() + PRE_ROLL_MS / 1000.0
                self._arm_timer.start()

    def _on_failed(self, msg: str) -> None:
        QMessageBox.critical(self, "采集错误", msg)
        self.statusBar().showMessage(msg)
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._arm_timer.stop()
        if self.exp_cfg is not None:
            self.exp_cfg = None
            self._exp_phase = "idle"
            self.trig.submit_retract()
            self._reset_experiment_ui()

    def _on_stopped(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_export.setEnabled(len(self.store) > 0)
        self._arm_timer.stop()
        # 实验结束走结果窗口；预览采集只更新状态栏
        if self.exp_cfg is not None:
            self._exp_phase = "idle"
            self._show_result()
            return
        # 预览采集结束后回到墙钟横轴，避免下次预览还停在相对模式
        self.plot.set_rel_mode(False)
        self.plot.set_zero_perf(None)
        self.statusBar().showMessage(f"已停止，共 {len(self.store)} 点")

    # ---------------- 刷新 ----------------
    def _on_span_changed(self) -> None:
        self.plot.set_span(SPAN_CHOICES[self.cb_span.currentIndex()][1])

    def _on_view_changed(self) -> None:
        """跨度 / 跟随 / 手动缩放变化后要求重绘一次（停采时同样有效）。"""
        self._dirty = True

    def _on_refresh(self) -> None:
        # 只在"有新数据"时重绘。采集放进独立进程后，重绘不再阻塞采样，
        # 但每帧对同一批数据重复 setData 仍是纯浪费——推送间隔已经调到
        # 小于 16 ms，正常情况下每帧都会有新数据。
        if self._dirty:
            self.plot.refresh()
            self._dirty = False
        self._update_readouts()
        # 触发链路在后台线程里连接/开火，这里顺手把状态搬到界面上。
        # 判据是"状态变了就刷一次"，不能写成 busy 或 state=="connecting"：
        # 后台线程结束时状态直接跳到 ready，那个条件随即不再成立，
        # 界面就永远停在「正在打开 COM9 …」（实测必现）。
        st = self.trig.snapshot()
        sig = (st["state"], st["busy"], round(float(st["rtt_ms"]), 3),
               st["port"], st["message"], st["heat_pct"],
               st["heat_applied"], st["heat_error"], self._heat_locked)
        if sig != self._trig_shown:
            self._trig_shown = sig
            self._render_trigger()
        elif st["state"] == "connecting":
            # 连接中签名不变，但秒数要继续走（否则 15 s 超时提示永远不会
            # 出现：签名一样就不重绘，界面永远停在"0.0 s"）。一秒刷一次够用。
            secs = self.trig.stuck_seconds
            if secs - self._trig_secs_shown >= 1.0:
                self._trig_secs_shown = secs
                self._render_trigger()
        if self._exp_phase == "firing":
            self._poll_fire_result()

    def _update_readouts(self) -> None:
        now = self.timebase.wall_now()
        self.lbl_clock.setText(format_wall(now))
        if len(self.store):
            t = float(self.store.temp_all[-1])
            unit = unit_symbol(self.current_unit)
            v = t + KELVIN_OFFSET if self.current_unit == "K" else t
            self.lbl_temp.setText(f"{v:.1f} {unit}")
            self.lbl_count.setText(f"{len(self.store):,}")
            # 只在真正采集中刷新这段文字：结束/开火阶段有自己的提示，
            # 被这里覆盖掉会让"零点未定"变成一串 0。
            if (self.exp_cfg is not None and self._exp_phase == "running"
                    and self.zero_wall_ns):
                self.lbl_exp_state.setText(
                    f"进行中：{self.exp_cfg.pulse_count} 个脉冲\n"
                    f"零点 {format_wall(int(self.zero_wall_ns))}\n"
                    f"{len(self.store):,} 点　"
                    f"{self.plot.rel_time_text()}")

    def _update_rate(self) -> None:
        """瞬时采样率：取最近约 1 s 的窗口，而不是整段平均。

        整段平均会在采集初期显示偏低（首块尚未填满），停采后也不再变化，
        容易误判设备性能。
        """
        n = len(self.store)
        if n < 30:
            self.lbl_rate.setText("-- Hz")
            return
        t = self.store.t_perf_all
        span_ns = 1 * NS
        i0 = int(np.searchsorted(t, t[-1] - span_ns, "left"))
        if n - i0 < 10:
            i0 = max(0, n - 100)
        dur = (t[-1] - t[i0]) / NS
        if dur <= 0:
            return
        self.lbl_rate.setText(f"{(n - 1 - i0) / dur:,.0f} Hz")

    def _update_stats(self) -> None:
        """4 Hz 更新采样率（60 Hz 刷新这个量既没意义也多余）。"""
        self._update_rate()

    def _update_clock(self) -> None:
        if not self.acq.is_running:
            self.lbl_clock.setText(format_wall(self.timebase.wall_now()))

    # ---------------- 其它 ----------------
    def _clear(self) -> None:
        if self.acq.is_running:
            QMessageBox.information(self, "采集中", "请先停止采集再清空。")
            return
        self.store.clear()
        self.plot.plot.clear()
        self.plot.start_session(self.timebase.wall_now())
        self.plot.set_rel_mode(False)
        self.plot.set_zero_perf(None)
        self.lbl_count.setText("0")
        self.btn_export.setEnabled(False)

    def _export(self) -> None:
        if len(self.store) == 0:
            return
        default = time.strftime("lfa_temp_%Y%m%d_%H%M%S.csv")
        # 默认存到项目 data 目录，避免落在不确定的当前工作目录
        data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        os.makedirs(data_dir, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 CSV", os.path.join(data_dir, default), "CSV (*.csv)")
        if not path:
            return
        info = self.device_info
        meta = ExportMeta(
            device=f"Optris CT4ML",
            serial_number=info.serial_number if info else "",
            firmware=info.firmware if info else "",
            zero_wall_ns=self.zero_wall_ns,
        )
        n = export_csv(path, self.store, meta)
        self.statusBar().showMessage(f"已导出 {n} 点到 {path}")

    def closeEvent(self, event) -> None:                                  # noqa: N802
        self.acq.stop()
        # 退出时主动关加热片并让挡片回位（不等固件 5 s 心跳超时兜底）
        try:
            self.trig.close()
        except Exception:                                                 # noqa: BLE001
            pass
        super().closeEvent(event)


def _wrap(layout) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    return w


def _dspin(lo: float, hi: float, val: float, step: float,
           suffix: str) -> QDoubleSpinBox:
    """统一的浮点输入框：去掉千分位、固定小数位、带单位后缀。"""
    sp = QDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setDecimals(3 if step < 0.01 else (2 if step < 0.1 else 1))
    sp.setSingleStep(step)
    sp.setValue(val)
    sp.setSuffix(suffix)
    sp.setKeyboardTracking(False)
    sp.setGroupSeparatorShown(False)
    return sp
