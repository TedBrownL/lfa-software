"""实验配置、峰值识别与结果窗口截取。

本模块只做**纯计算**，不导入 Qt：便于单独测试，也方便将来的「分析」模块复用。

几个约定
--------
* 时间 ``t`` 一律是**相对实验起点（时间零点）的秒数**。时间零点＝按下
  「开始实验」的那一刻，机械遮挡方案接入后要换成硬件边沿，届时只改
  ``main_window`` 里给零点赋值的那一行，本模块不受影响。
* 温度内部一律用 **°C**（与测温仪原始输出一致），只在显示层换算成 K。
  这样配置文件、CSV、标注之间不会出现两套数值。
* 峰值识别在**原始数据**上做，平滑只影响画图，因此拖动平滑滑条时
  标注（峰点、区间）不会跳动 —— 这是需求里明确要求的。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .units import subscript as _sub

# --------------------------------------------------------------------------
# 材料预设
# --------------------------------------------------------------------------

#: 样品预设：(比热容 J/(kg·K), 密度 kg/m³)，取室温附近的典型值。
#: 不锈钢按 304 奥氏体取值；氮化铝按常压烧结致密陶瓷取值（粉压样品实际密度
#: 会偏低，需按实测修正）；碳化硅按 6H-SiC 陶瓷取值。这些数字只用于估算，
#: 测量时以实际牌号/致密度为准。
PRESETS: dict[str, tuple[float, float]] = {
    "不锈钢": (500.0, 7900.0),
    "铜": (385.0, 8960.0),
    "铝": (900.0, 2700.0),
    "氮化铝（粉压）": (740.0, 3260.0),
    "碳化硅": (690.0, 3210.0),
}

DEFAULT_SPECIFIC_HEAT = 500.0
DEFAULT_DENSITY = 7900.0
#: 样品厚度默认值 mm。**只作记录**：k = α·ρ·c_p 与厚度无关。
#: 取 0.5 mm：当前实验用的样品就是这个厚度。
DEFAULT_THICKNESS_MM = 0.5

#: 判定「没有明显温升特征」的阈值（°C）。参照点是**零点前的基线**，
#: 不是全程极差。
#:
#: 为什么改成基线参照：原先 ``rise = p99.5(sm) − p0.5(sm)`` 量的是整段数据的
#: 极差，16 s 里缓慢的热漂移（实测每秒约 0.01 °C）会累积成 0.2~0.7 °C 的
#: "假温升"，只能靠一条很高的绝对线（0.5 °C）把它挡住。代价是小温升被误杀：
#: 实测铝片 0.1 s 脉冲的真实温升 0.322 °C（曲线从 25.11 冲到 25.42 再回落，
#: 人眼一目了然），却被判成"实验未开始"。
#:
#: 改用量纲正确的量后，阈值有了分布依据。在 13 份真机数据的**平稳段**
#: （峰后 2.5 s 起）内随机放置零点 780 次，同一统计量的分布是：
#:   中位 0.003 °C，p95 0.024，p99 0.036，最大 0.068。
#: 取 0.10 °C ≈ 零假设最大值的 1.5 倍，既能挡住漂移与噪声，
#: 又放得过 0.32 °C 这种真实小温升（4.7 倍于零假设最大值）。
MIN_RISE_C = 0.10

#: 极性判定的余量（°C）：只有"向下凹陷"明显超过"向上凸起"这么多，才算
#: 曲线的主要形态是下陷（遮挡挡住辐射），而不是升温。
#: 它和 :data:`MIN_RISE_C` 语义不同，不能共用一个常量：前者问"有没有抬升"，
#: 后者问"抬升和下陷谁占主导"。
POLARITY_MARGIN_C = 0.05

#: 结果窗口的截取比例：峰前 : 峰后 = 4 : 1
TAIL_RATIO = 4.0

#: 标注横线的位置参数，单位都是**数据跨度**（hi-lo）的比例。
#: 界面与导出的 PNG 共用这一套，保证看到的就是导出的。
#:
#: ``BAND_Y``：所有横线统一放在曲线最高点之上这么高的地方。
#:   取 0.34 而不取更小值，是因为峰点的 M 标注文字（8pt）向上会占掉
#:   跨度的一小部分，横线必须完全避开它——否则"横线压住 M 文字"。
#:   各区间在时间上首尾相连，同高不会互相遮挡，视觉上就是一条被分段的
#:   尺寸标注线，比阶梯状更易读（阶梯状会让人以为高度有含义）。
#: ``BAND_TOP_PAD``：横线之上再留给标签文字的空间。
BAND_Y = 0.34
BAND_TOP_PAD = 0.16
Y_BOTTOM_PAD = 0.12     # 曲线底部留白


def label_rows(spans, max_rows: int = 12):
    """给一组水平占用的文字标签分层，返回每个标签的行号。

    ``spans`` 是 ``[(x0, x1), ...]``（像素或数据坐标，同一体系即可）。
    同一行的标签水平不相交，所以可以直接并排写；相交的换到下一行。

    为什么需要这个：旧办法按峰序号奇偶抬两档。多脉冲时每炮的峰高
    单调递增（余温累积），峰高差恰好抵消了两档的抬升量——实测 13 炮
    时 M₂ 与 M₃ 的框纵向压了 24 px，等于没分开。按**真实宽度**分层
    才是稳的。

    贪心：按左端排序，塞进第一个"同层都不相交"的行；层数超过
    ``max_rows`` 时塞进最空的一行——宁可挤，也不把标签排出图幅。
    """
    spans = list(spans)
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    occupied: list[list[tuple[float, float]]] = []
    rows = [0] * len(spans)
    for i in order:
        a, b = float(spans[i][0]), float(spans[i][1])
        for r, occ in enumerate(occupied):
            if all(b <= c or a >= d for c, d in occ):
                occ.append((a, b))
                rows[i] = r
                break
        else:
            if len(occupied) < max_rows:
                occupied.append([(a, b)])
                rows[i] = len(occupied) - 1
            else:
                r = min(range(len(occupied)), key=lambda k: len(occupied[k]))
                occupied[r].append((a, b))
                rows[i] = r
    return rows


def band_layout(lo: float, hi: float, n_rows: int):
    """算出「曲线纵轴范围」和「每条标注横线的 y 值」。

    这是上一版最要命的 bug 的修复点：旧代码把 ``ViewBox.height()``
    （像素）乘进数据坐标里，算出的 y 远远超出视图范围，横线被画到画面外，
    所以界面上根本看不到标注。

    现在统一在**数据坐标**里算，并且**所有横线共用同一个 y**：
    区间在时间上首尾相连（A→M₁→M₂→…→B′），同高只会水平并排、
    不会互相遮挡；而阶梯状排布会让人误以为高度有物理含义。

    返回 ``(y_min, y_max, [row_y, ...])``；``row_y`` 全部相等，
    长度等于 ``n_rows``，与 ``res.intervals`` 一一对应。
    """
    span = max(float(hi) - float(lo), 1e-9)
    n = max(0, int(n_rows))
    y_min = float(lo) - span * Y_BOTTOM_PAD
    if n == 0:
        return y_min, float(hi) + span * 0.12, []

    y_line = float(hi) + span * BAND_Y
    y_max = y_line + span * BAND_TOP_PAD
    return y_min, y_max, [y_line] * n


@dataclass
class ExperimentConfig:
    """一次实验的全部配置。字段名即 JSON 键名。"""

    ambient_k: float = 300.0                 # 环境温度 K
    laser_power_w: float = 10.0              # 激光功率 W
    pulse_width_s: float = 0.1               # 单个脉冲持续时间 s
    pulse_count: int = 1                     # 脉冲数（>=1 的整数）
    material: str = ""                       # 样品材料（可自定义）
    specific_heat: float = DEFAULT_SPECIFIC_HEAT   # 比热容 J/(kg·K)
    density: float = DEFAULT_DENSITY               # 密度 kg/m³
    radius_mm: float = 10.0                  # 测温半径 mm
    #: 样品厚度 mm。**只作记录**：k = α·ρ·c_p 与厚度无关。
    thickness_mm: float = DEFAULT_THICKNESS_MM
    #: 样品表面对 1064 nm 的吸收率（0~1）。**只作记录**：不参与计算。
    absorptivity: float = 1.0
    #: 挡片移开时的通光过渡时间 ms（0 = 理想阶跃）。挡片不可能瞬间移开，
    #: 中间会经过"挡住半个光斑"的时刻。它推后峰时刻→让 α 略偏低，
    #: k 随 α 同比例偏低。
    shutter_rise_ms: float = 0.0

    # 以下由程序填写
    started_at: str = ""                     # 实验开始时间（本地时间字符串）
    zero_wall_ns: int = 0                    # 时间零点（墙钟 ns）
    ended_at: str = ""
    sample_rate_hz: float = 0.0
    n_samples: int = 0
    #: 零点到数据起点的时间（s）。接了机械遮挡后有预采集基线，这个值为**负**，
    #: 表示零点之前已经采了多久（这段是净温升之前的本底，用于定基线）。
    start_delay_s: float = 0.0

    # 激光触发（电磁铁遮挡）信息
    #: 多脉冲时相邻两炮的间隔（s）。固定值，到点即打下一炮。
    #: 软件不判断样品是否回温：测温仪的输出分辨率（0.1~0.2 °C）高于回温
    #: 判据所需的精度，判稳结果只反映量化噪声。间隔取足够长以确保回温。
    pulse_gap_s: float = 60.0

    # 以下由程序填写：多脉冲的实际时序
    #: 各脉冲零点，**相对第一个零点**（s）。长度 = 实际打出的脉冲数。
    pulse_zeros_rel_s: list[float] = field(default_factory=list)
    #: 各脉冲与上一炮的间隔（s）。第一个为 0。
    pulse_waits_s: list[float] = field(default_factory=list)
    #: 本实验的基线温度 °C（第一炮前的预采集段）。结果页用它画参考线。
    baseline_c: float = 0.0

    trigger_port: str = ""                   # 电磁铁所在串口
    trigger_offset_ms: float = 0.0           # 板载时钟与电脑单调时钟的偏差
    trigger_uncertainty_ms: float = 0.0      # 零点估计的不确定度
    trigger_ok: bool = True                  # 脉冲是否确认执行完毕

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        """从 JSON 恢复；忽略未知键，缺失键取默认值。"""
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def summary_lines(self) -> list[str]:
        """给结果窗口左栏显示的简要说明。"""
        lines = [
            f"样品材料：{self.material or '（未填写）'}",
            f"比热容：{self.specific_heat:g} J/(kg·K)",
            f"密度：{self.density:g} kg/m³",
            f"测温半径：{self.radius_mm:g} mm",
            f"样品厚度：{self.thickness_mm:g} mm",
            f"表面吸收率：{self.absorptivity:g}",
            f"遮挡过渡：{self.shutter_rise_ms:g} ms",
            f"环境温度：{self.ambient_k:g} K",
            f"激光功率：{self.laser_power_w:g} W",
            f"脉冲：{self.pulse_width_s:g} s × {self.pulse_count}",
            f"开始：{self.started_at or '—'}",
        ]
        if self.pulse_count > 1:
            i = next(k for k, s in enumerate(lines) if s.startswith("脉冲："))
            lines.insert(i + 1, f"脉冲间隔：{self.pulse_gap_s:g} s（固定）")
        if self.start_delay_s < 0:
            lines.append(f"零点前基线：{-self.start_delay_s * 1000:.0f} ms")
        elif self.start_delay_s > 0:
            lines.append(f"启动延迟：{self.start_delay_s * 1000:.0f} ms（零点后空白）")
        if self.trigger_uncertainty_ms:
            lines.append(f"零点精度：±{self.trigger_uncertainty_ms:.2f} ms")
        return lines


# --------------------------------------------------------------------------
# 平滑
# --------------------------------------------------------------------------

def boxcar(y: np.ndarray, width: int) -> np.ndarray:
    """长度为 ``width`` 的滑动平均（边界按实际点数归一），O(n)。

    用累积和实现：6.6 kHz 下 1 分钟就有 40 万点，逐窗口求和会让滑条卡住。
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if width <= 1 or n < 3:
        return y.copy()
    width = int(min(width, n))
    half = width // 2
    pad = np.pad(y, (half, width - half - 1), mode="edge")
    c = np.concatenate(([0.0], np.cumsum(pad)))
    return (c[width:] - c[:-width]) / width


def smooth_level_to_width(n: int, level: float) -> int:
    """把 0..1 的平滑程度映射成窗口点数。

    用平方映射：低端（0~0.3）变化细，方便去掉毛刺而不抹平升温沿；
    高端才有明显的 TensorBoard 式平滑。
    """
    level = min(max(float(level), 0.0), 1.0)
    if level <= 0.0:
        return 1
    max_w = max(5, min(n // 10, 2001))
    return int(round(1 + (max_w - 1) * level ** 2))


def smooth_series(y: np.ndarray, level: float) -> np.ndarray:
    """按 0..1 的平滑程度返回平滑后的曲线（0 = 原样）。"""
    return boxcar(y, smooth_level_to_width(len(y), level))


#: 峰坐标用的平滑度。与结果窗口滑条的默认值一致（``DEFAULT_SMOOTH``），
#: 让"图上画的曲线"和"标在曲线上的峰点"是同一平滑度下的同一条线。
PEAK_SMOOTH_LEVEL = 0.5


def peak_on_curve(t: np.ndarray, y: np.ndarray,
                  level: float = PEAK_SMOOTH_LEVEL) -> tuple[float, float, int]:
    """峰值点的坐标：**平滑曲线上的最高点**。返回 ``(t, T, index)``。

    为什么不取原始数据的最低温/最高温点：峰顶是平的，单点噪声让"最高点"
    每次落在不同的噪声尖上。实测同一条真机曲线，在峰顶 ±0.6 s 内滑动取值点，
    峰高的极差达 **44%**；而 k ∝ 1/Δθ_peak，这个抖动会原样变成 k 的抖动。
    取"±1 s 内的最大值"更糟：它稳定地抓同一个噪声尖，峰高偏高 **47%**，
    等于 k 系统性偏低 **32%**（见 tools/peak_estimator_bias.py）。

    直接取平滑曲线的顶点，好处是**标记点必然落在画出来的那条线上**——
    用户看到的点和线是同一个对象，不会出现"点飘在曲线外面"。实测这个
    做法的峰高对平滑度不敏感：level 从 0.2 到 1.0，峰高只变 1.6%
    （见 tools/diag_peak_on_curve.py）。

    平滑度越低，顶点越贴噪声、峰高偏大（level=0 时比 level=0.5 高 1.6%），
    这是"读曲线上的一点"无法回避的性质，界面上把数值和曲线一起显示，
    让这个依赖关系可见，而不是隐藏它。
    """
    s = smooth_series(y, level)
    i = int(np.argmax(s))
    return float(t[i]), float(s[i]), i


#: 峰时刻主判据（方法3）的平滑度与阈值。
#:
#: 峰顶是**平台**而不是尖点：二维线源的峰附近温度对时间的二阶导很小，
#: 0.1 °C 的量化噪声就能让 argmax 在平台里乱跳（实测 ±0.6 s）。所以不能
#: 取"某一条曲线上的最高点"，而要取"平台的中点"——平台里所有点都在噪声
#: 容差内同样高，取中位数才是不带偏向的代表值。
#:
#: 阈值取「峰值 − 2%×(峰值 − 基线)」。2% 是对峰形扫描后定的：阈值在
#: 0.1%~0.5% 峰高之间变动时，平台中点只移动 1~8 ms（合成、无噪声），
#: 而噪声导致的散布比这个小一个量级。
PEAK_PLATEAU_LEVEL = 1.0
PEAK_PLATEAU_FRAC = 0.02


def plateau_width_points(n: int, fs: float, t_apex_rough: float,
                        level: float = PEAK_PLATEAU_LEVEL) -> int:
    """找平台用的平滑窗宽（点数）：默认取 ``level`` 对应窗宽，但**不超过
    峰时刻的 1/8**。

    这个上限是必需的：1.0 级在 6.4 kHz、9 万点的数据上约 0.32 s，而正常
    峰时刻是 1~14 s，窗宽只占 2%~30%，不碍事；但峰很窄时（实测有一次
    峰在 0.19 s，脉宽 0.1 s），0.32 s 的窗比峰本身还宽，平滑会把整个峰
    抹成一段缓坡，"平台"随之退化成数据尾段，峰时刻被拖到尾段中点——实测
    峰温升会从 +1.3 °C 变成 −0.13 °C，α 直接算不出来。

    上限按 ``t_apex_rough``（轻平滑后的最高点）算，不需要预先知道峰宽。
    """
    w = smooth_level_to_width(n, level)
    cap = max(3, int(round(fs * max(float(t_apex_rough), 0.0) / 8.0)))
    return int(min(w, cap))


def _plateau_run(s: np.ndarray, i0: int, i1: int,
                 base: float, frac: float) -> tuple[int, float, int, int]:
    """在已平滑序列 ``s`` 的 ``[i0, i1)`` 内找峰顶平台。

    返回 ``(顶点下标, 平台高度, 左端, 右端)``。平台 = 顶点所在的、温度不低于
    ``apex − frac·(apex − base)`` 的**连续**区间。限定在窗口内是必须的：
    多脉冲时相邻脉冲的峰顶高度接近，不设窗口会把两个峰顶连成一条平台。
    """
    i0 = max(0, min(int(i0), s.size - 1))
    i1 = max(i0 + 1, min(int(i1), s.size))
    k = i0 + int(np.argmax(s[i0:i1]))
    apex = float(s[k])
    thr = apex - frac * (apex - float(base))
    lo = k
    while lo > i0 and s[lo - 1] >= thr:
        lo -= 1
    hi = k
    while hi < i1 - 1 and s[hi + 1] >= thr:
        hi += 1
    return k, apex, lo, hi


def peak_plateau_median(t: np.ndarray, y: np.ndarray,
                        base: float = 0.0,
                        level: float = PEAK_PLATEAU_LEVEL,
                        frac: float = PEAK_PLATEAU_FRAC,
                        span: tuple[int, int] | None = None,
                        width: int | None = None
                        ) -> tuple[float, float, float, float]:
    """峰时刻 = 峰顶平台区间内**横坐标的中位数**（方法3）。

    返回 ``(t_median, apex, lo, hi)``：``t_median`` 是平台内时间的中位数，
    ``apex`` 是平滑曲线的平台高度，``lo``/``hi`` 是平台区间在数组里的下标。

    为什么用中位数而不是区间中点或 argmax：

    * ``argmax`` 只是平台里随机的一点。平台越平，它越随机——实测同一段
      真机数据在平台内滑动取值点，峰时刻能差 ±0.6 s，对应的 α 差 20% 以上。
    * 区间中点 ``(t_lo+t_hi)/2`` 只在平台**对称**时才等于真峰。实测平台
      普遍右偏（升温沿陡、衰减沿缓），中点系统性偏晚。
    * 中位数只要求"平台内的点沿时间近似均匀分布"，对单侧拖尾、个别毛刺
      都不敏感：毛刺只改变区间的端点，不改变内部的分布。

    ``span`` 用于多脉冲：只在这条峰所属的窗口内找平台，防止相邻脉冲的
    峰顶被算进同一条平台。平滑始终作用在**整条**曲线上，避免窗口边界处
    的截断效应。

    ``base`` 是冷态基线（``y`` 是绝对温度时传入；``y`` 已减去基线时传 0）。

    ``width`` 直接指定平滑窗宽（点数），用于"峰很窄，固定窗宽会把峰抹平"
    的情形（见 :func:`plateau_width_points`）。不传则按 ``level`` 换算。
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.size < 5:
        i = int(np.argmax(y)) if y.size else 0
        return (float(t[i]) if t.size else 0.0), float(y[i]) if y.size else 0.0, i, i

    s = boxcar(y, width) if width is not None else smooth_series(y, level)
    i0, i1 = (0, s.size) if span is None else span
    _, apex, lo, hi = _plateau_run(s, i0, i1, base, frac)
    return float(np.median(t[lo:hi + 1])), apex, lo, hi


# --------------------------------------------------------------------------
# 峰值识别
# --------------------------------------------------------------------------

@dataclass
class Peak:
    t: float      # 相对时间零点的秒数：峰顶平台内时间的中位数（方法3）
    temp_c: float  # 峰高：平滑曲线在该时刻的值（与图上画的线同一条）
    index: int    # 在传入数组中的下标（便于回查原始数据）
    #: 该次峰值所用的平滑度（0..1）。峰高依赖它，报告里要写清楚。
    smooth_level: float = 0.0
    #: 平滑窗宽（s）。配合 ``smooth_level`` 说明"这个峰高是怎么读出来的"。
    smooth_width_s: float = 0.0
    #: 峰顶平台的起止时刻（s）。平台越宽，峰时刻越不确定——这个跨度是
    #: α 的主要误差来源，必须能显示给用户，而不是藏起来。
    plateau: tuple[float, float] = (0.0, 0.0)

    @property
    def plateau_span(self) -> float:
        return max(0.0, self.plateau[1] - self.plateau[0])


@dataclass
class Interval:
    t0: float
    t1: float
    label: str

    @property
    def duration(self) -> float:
        return self.t1 - self.t0


@dataclass
class AnalysisResult:
    ok: bool = True
    reason: str = ""
    peaks: list[Peak] = field(default_factory=list)
    intervals: list[Interval] = field(default_factory=list)
    #: 展示窗口 (t0, t1)，相对时间零点；None 表示不做截取
    window: tuple[float, float] | None = None
    #: True 表示 4:1 的 B' 落在数据之外，被钳到结束时刻，所以比例不成立
    window_clamped: bool = False
    delta_t: float = 0.0          # 平滑后的温升幅度 °C
    noise_c: float = 0.0          # 单点噪声 σ（°C）
    rise_snr: float = 0.0         # 温升相当于多少倍噪声 σ
    t_b: float = 0.0              # 结束实验时刻（人工设定，通常偏晚）
    #: 冷态基线（°C）。``Peak.temp_c`` 是**绝对温度**，要换算成峰温升
    #: 得减去它。热物性计算需要的是温升，二者不能混用。
    baseline_c: float = 0.0
    #: 配置了 n 个脉冲但只识别到 m 个峰时的差额（m < n）。多脉冲下
    #: 某炮没打出温升不再整体判异常，差额如实记在这里。
    missing_pulses: int = 0

    @property
    def truncated(self) -> bool:
        return self.window is not None


def _decimate_max(y: np.ndarray, max_points: int):
    """最大值抽稀：返回 (原下标, 抽稀值, 步长)。

    峰值识别只需要"哪里最高"，用 max 池化不会漏掉尖峰（等间隔取样会）。
    """
    n = y.size
    if n <= max_points:
        return np.arange(n), y, 1
    d = int(math.ceil(n / max_points))
    m = n // d
    yy = y[: m * d].reshape(m, d)
    off = yy.argmax(axis=1)
    idx = off + np.arange(m) * d
    return idx, y[idx], d


def _local_max(y: np.ndarray) -> np.ndarray:
    """局部极大点掩码（平台取最左端，避免同一平台报多个峰）。"""
    n = y.size
    m = np.zeros(n, dtype=bool)
    if n < 3:
        return m
    m[1:-1] = (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])
    return m


def robust_sigma(y: np.ndarray) -> float:
    """用一阶差分的 MAD 估计噪声标准差（对趋势/台阶免疫）。

    为什么不用 ``np.std(y)``：曲线上有真实的温升斜坡时，标准差几乎全部来自
    斜坡本身，估不出噪声。而相邻点的差分里斜坡只贡献一个常数偏移，MAD 会
    把它当离群值剔掉，剩下的就是噪声。
    """
    y = np.asarray(y, dtype=np.float64)
    if y.size < 8:
        return 0.0
    d = np.diff(y)
    med = np.median(d)
    mad = np.median(np.abs(d - med))
    # 1.4826 把 MAD 换算成 σ；差分使方差翻倍，故再除以 √2
    return float(1.4826 * mad / math.sqrt(2.0))


def _baseline(y: np.ndarray) -> float:
    """冷态基线：取低分位数。

    为什么不用"分桶最小值"：桶长必须远大于峰的特征宽度（衰减时间），
    否则桶内最小值紧贴峰顶，基线跟着峰一起抬高——实测桶长 2 点时
    1.5 °C 的峰只剩 0.13 °C 的"峰高"，全部被判成噪声。

    LFA 温升是"快升慢降"，一次实验里大部分时间处于冷态或衰减态，
    因此低分位天然落在冷态水平上。这也是判据"峰高 = 当前温度 − 冷态基线"
    能成立的物理前提。
    """
    y = np.asarray(y, dtype=np.float64)
    if y.size < 20:
        return float(np.min(y)) if y.size else 0.0
    return float(np.percentile(y, 3.0))


def _has_valley(y_d: np.ndarray, i: int, j: int,
                frac: float = 0.30) -> bool:
    """抽稀序列上两个候选峰之间是否存在"真正的谷"。

    这是区分"两次独立脉冲"与"同一个峰顶/衰减尾上的噪声起伏"的物理判据：
    两次脉冲之间温度必然回落，而同一脉冲的峰顶与尾部只是同一条单调衰减曲线
    上的相邻点，中间没有谷。

    实测教训：最初按"时间间隔 < 脉宽的 40%"合并，结果单脉冲的衰减尾上、
    距真峰仅 50 ms 的噪声起伏仍被当成第二个峰。脉宽是"激光开着多久"，
    不是"样品冷下来要多久"，后者通常长一个量级，用脉宽做窗口根本不够。

    判据：区间内最低点必须比两端峰都低出 ``frac × 较矮峰高``。
    """
    lo, hi = (i, j) if i < j else (j, i)
    if hi - lo < 2:
        return False
    seg = y_d[lo + 1:hi]
    if seg.size == 0:
        return False
    valley = float(seg.min())
    base = _baseline(y_d)
    h_lo = float(y_d[lo]) - base
    h_hi = float(y_d[hi]) - base
    if h_lo <= 0 or h_hi <= 0:
        return False
    return valley <= min(float(y_d[lo]), float(y_d[hi])) - frac * min(h_lo, h_hi)


def _baseline_rise(t: np.ndarray, sm: np.ndarray) -> tuple[float, float | None]:
    """以零点前基线为参照的抬升量 ``(rise, base)``，单位 °C。

    定义：``基础段中位数 → 零点后峰值``。

    为什么不是整段极差：漂移在整段极差里会累积（16 s × 0.01 °C/s ≈ 0.16 °C，
    实测可达 0.7 °C），而那并不是激光加热造成的。基线参照把这个公共抬升
    抵消掉，量出来的才是脉冲本身贡献的温升。

    基线取**零点前**那段（预采集），它本来就是为"升温了多少"提供本底
    参照而存在的。没有零点前数据（早期无触发版本）时退回"起始 10% 段的
    中位数"——那时零点就在数据起点，效果相同。
    """
    n = sm.size
    if n < 10:
        return 0.0, None

    pre = t < 0.0
    n_pre = int(pre.sum())
    # 基线至少要有一小段，且点在平滑窗之外，免得把升温沿混进基线
    if n_pre >= max(12, n // 200):
        base = float(np.median(sm[pre]))
        post = ~pre
    else:
        head = max(10, n // 10)
        base = float(np.median(sm[:head]))
        post = np.ones(n, dtype=bool)

    if not post.any():
        return 0.0, base
    peak = float(np.max(sm[post]))
    return peak - base, base


def _rise_smooth_width(t: np.ndarray, y: np.ndarray) -> int:
    """判断"有没有温升"时用的平滑宽度。

    目的只是把量化噪声压下去，让真实的抬升显出来。取约 200 ms——
    比 LFA 的升温沿（几十 ms 到百 ms）宽，但远小于一次实验的时长，
    所以不会把真实的峰抹平。同时限制在总点数的 1/40 以内，
    短数据也能用。
    """
    n = y.size
    if n < 8:
        return 1
    dur = float(t[-1] - t[0]) if n > 1 else 0.0
    if dur <= 0:
        return 1
    fs = (n - 1) / dur
    w = int(round(fs * 0.2))
    return int(max(1, min(w, max(3, n // 40))))


def find_peaks(t: np.ndarray, temp: np.ndarray, count: int,
               max_points: int = 20000,
               min_height_ratio: float = 0.30,
               noise_sigmas: float = 4.0,
               smooth_level: float = PEAK_SMOOTH_LEVEL) -> list[Peak]:
    """在整段数据里找出 ``count`` 个最显著的峰，按时间排序。

    **判据是"相对局部基线的高度"，不是 prominence。**

    最初用的是 prominence（峰与两侧最低鞍部之差）。实测发现它在噪声上会
    失效：纯噪声里一个小起伏的"两侧最低点"会被一路走低到几百点之外，
    算出的 prominence 可达 0.19 °C，而真实噪声只有 0.03 °C——于是噪声
    起伏全被当成峰，"配置 N 个脉冲就找到 N 个峰"永远成立，实验异常永远
    判不出来。

    改用峰高后判据变得物理直观：一次脉冲的温升会明显高于它之前的冷态基线，
    而噪声起伏只有基线附近 ±3σ 的抖动。

    流程：候选识别用轻微平滑（4 ms，太强的平滑会把相邻两个脉冲并成一个）
    → 分桶求局部基线 → 候选 = 高于基线的局部极大 →
    过滤掉峰高低于 ``max(min_height_ratio × 最大峰高, noise_sigmas × σ)`` 的
    → 按峰高取前 ``count`` 个（强制最小间隔，防止同一峰顶的锯齿被数两次）
    → **在 ``smooth_level`` 那条曲线上**定位顶点，取该点的 t 与温度。

    定位与取值都用同一条曲线，所以峰点必然落在界面/导出图画出的线上。
    识别窗（4 ms）与定位窗（``smooth_level``，默认约 78 ms）分开是必要的：
    识别要窄以免并峰，定位要宽以免被噪声尖带走。

    找不到足够的峰时返回已有的（调用方据此判定实验异常）。
    """
    n = temp.size
    if n < 5 or count < 1:
        return []

    raw = np.asarray(temp, dtype=np.float64)
    # 只用轻微平滑做识别：太强的平滑会把相邻两个脉冲并成一个
    fs = n / max(t[-1] - t[0], 1e-9) if n > 1 else 1.0
    light_w = max(1, int(round(fs * 0.004)))        # ≈4 ms
    s = boxcar(raw, light_w)
    # 定位与取值用的曲线：与界面滑条同一平滑度，峰点因此落在画出的线上
    s_loc = boxcar(raw, smooth_level_to_width(n, smooth_level))

    idx_d, y_d, d = _decimate_max(s, max_points)
    base = _baseline(y_d)
    height = y_d - base
    is_max = _local_max(y_d)

    # 噪声基准必须用**原始**数据：平滑把噪声压低约 √width 倍，
    # 用平滑后的 σ 会把阈值定到噪声以下。再折算回平滑后的尺度。
    sigma = robust_sigma(raw) / math.sqrt(max(1, light_w))

    peak_h = float(np.max(height)) if height.size else 0.0
    if peak_h <= 0:
        return []
    thresh = max(peak_h * min_height_ratio, noise_sigmas * sigma, 1e-9)

    cand = [(int(j), float(height[j]))
            for j in np.nonzero(is_max)[0] if height[j] >= thresh]
    if not cand:
        return []

    # 按峰高降序挑峰。两个候选能否并存，取决于它们之间有没有"真正的谷"
    # （见 :func:`_has_valley`）——峰顶/衰减尾上的噪声起伏没有谷，会被并掉；
    # 真正分开的两次脉冲之间有回落，才会各算一个峰。
    cand.sort(key=lambda kv: kv[1], reverse=True)
    picked: list[int] = []
    for j, _ in cand:
        if all(_has_valley(y_d, j, k) for k in picked):
            picked.append(j)
            if len(picked) >= count:
                break
    picked.sort()

    # 峰的定位窗口：取相邻峰间隔的一半，首尾峰向外延伸同样的量
    ts = [float(t[idx_d[j]]) for j in picked]
    gaps = [b - a for a, b in zip(ts, ts[1:])] or [0.05]

    peaks: list[Peak] = []
    for k_i, j in enumerate(picked):
        tj = ts[k_i]
        if len(ts) > 1 and k_i < len(ts) - 1:
            half = max(gaps[k_i] / 2.0, 1e-3)
        elif len(ts) > 1:
            half = max(gaps[-1] / 2.0, 1e-3)
        else:
            half = max((t[-1] - t[0]) / 2.0, 1e-3)
        lo = max(0, int(np.searchsorted(t, tj - half, "left")))
        hi = min(n, max(int(np.searchsorted(t, tj + half, "right")), lo + 1))

        # 峰时刻 = **峰顶平台内时间的中位数**（方法3）。
        #
        # 为什么不取平滑曲线的最高点：峰顶是平台，不是尖点。平台里每个点的
        # 高度都在噪声容差内相同，argmax 取到的是"平台里随机的一点"——实测
        # 同一段真机数据在平台内滑动取值点，峰时刻差 ±0.6 s，α 随之差 20%
        # 以上，而 α ∝ 1/t_peak 是线性依赖的。
        #
        # 平台窗口按"到相邻峰中点"划（``half``），防止相邻脉冲的峰顶被连成
        # 一条平台；平滑始终在整条曲线上做，避免窗口边界的截断效应。
        #
        # 找平台用的窗宽与画图用的窗宽**可以不同**：窗宽必须小于峰宽，
        # 否则平滑会把整个峰抹成缓坡、平台退化成数据尾段（峰很窄时实测
        # 峰温升会从 +1.3 °C 变成 −0.13 °C）。见 plateau_width_points。
        loc_w = smooth_level_to_width(n, smooth_level)
        pl_w = int(min(loc_w, plateau_width_points(n, fs, tj)))
        lo_r = max(0, int(np.searchsorted(t, tj - half, "left")))
        hi_r = min(n, max(int(np.searchsorted(t, tj + half, "right")),
                          lo_r + 1))
        t_apex, apex_h, p_lo, p_hi = peak_plateau_median(
            t, raw, base=base, level=smooth_level, span=(lo_r, hi_r),
            width=pl_w)

        # 峰高 = **画出的那条曲线**（``s_loc``）在峰时刻处的值（线性插值），
        # 保证标记点落在图上。取原始数据单点会被噪声尖带走（±0.6 s 内极差
        # 44%），取 ±1 s 内最大值则系统性偏高 47%（→ k 偏低 32%）。
        h = float(np.interp(t_apex, t, s_loc))
        # 顶点下标用于回查原始数据：峰时刻是中位数，未必落在采样点上，
        # 取离它最近的那个。
        k = int(np.argmin(np.abs(t - t_apex)))

        peaks.append(Peak(t=t_apex, temp_c=h, index=k,
                          smooth_level=float(smooth_level),
                          smooth_width_s=pl_w / max(fs, 1e-9),
                          plateau=(float(t[p_lo]), float(t[p_hi]))))
    return peaks


# --------------------------------------------------------------------------
# 分析与截取
# --------------------------------------------------------------------------

def analyze(t: np.ndarray, temp: np.ndarray,
            cfg: ExperimentConfig) -> AnalysisResult:
    """对一段实验数据做峰值识别 + 智能截取。

    截取规则（需求原文）：
    * 单脉冲：``A—M : M—B' = 4 : 1``，即 ``B' = M + (M - A)/4``；
    * 多脉冲：取**最后一段**峰间距为尺度，
      ``M(n-1)—Mn : Mn—B' = 4 : 1``，即 ``B' = Mn + (Mn - M(n-1))/4``。
    """
    res = AnalysisResult()
    n = temp.size
    if n < 20:
        res.ok = False
        res.reason = f"数据点太少（{n} 点），无法识别温升特征"
        return res

    t_a = float(t[0])
    t_b = float(t[-1])
    res.t_b = t_b
    # A（实验起点）取**时间零点**：接了机械遮挡后，数据起点在零点之前
    # （开火前的预采集基线），但 4:1 的比例是相对脉冲时刻定义的，
    # 基线不能算进 AM，否则 AM 里大半是平的，截出来的图看不出升温沿。
    t_a_lab = max(t_a, 0.0)

    # ---- 温升幅度：以零点前基线为参照的抬升量 ----
    # 历史教训（两步都踩过）：
    #   1. 最初用 p99.5 − p0.5 于**原始**数据。真机静止物体的 3.3 万个样本里
    #      这个差值稳定测出 0.70 °C，而曲线其实完全平坦——全是 0.1 °C 量化
    #      噪声的尾部。于是"没遮挡"也被判成有温升。
    #   2. 改为在**平滑**曲线上取同样的极差。噪声尾部被压掉了，但极差仍然
    #      是**整段**极差：16 s 内每秒约 0.01 °C 的缓慢热漂移会累积成
    #      0.2~0.7 °C，依旧不是温升。只能靠一条高阈值（0.5 °C）硬挡，
    #      结果把真实的小温升一并挡掉——铝片 0.1 s 脉冲、温升 0.322 °C 的
    #      数据被判成"实验未开始"，而人眼在图上看得一清二楚。
    #
    # 现在量的是物理上正确的那个差：**零点前基线 → 零点后峰值**。
    # 漂移在这个量上几乎不体现（它同时抬高基线两侧），零假设采样 1560 次
    # 的最大值只有 0.068 °C；真实小温升 0.322 °C 则有 4.7 倍余量。
    raw = np.asarray(temp, dtype=np.float64)
    sigma = robust_sigma(raw)                       # 单点噪声 σ
    smooth_w = _rise_smooth_width(t, raw)
    sm = boxcar(raw, smooth_w)
    rise, base_level = _baseline_rise(t, sm)
    res.delta_t = rise
    res.baseline_c = float(base_level) if base_level is not None else 0.0
    res.noise_c = float(sigma)
    # 幅度相当于多少个单点噪声 σ。这是个朴素、可解释的量：
    # 真机静止物体约 1.3σ（0.14/0.10），真实温升是几十到上百 σ。
    res.rise_snr = rise / sigma if sigma > 0 else 0.0

    # 判据只有一条硬线：以基线为参照的抬升必须超过下限。
    # 之所以不再叠加信噪比闸门——试过两种定义（÷√w 理论白噪声、
    # ÷二阶差分残余），都在真机上给出了没有物理意义的数字
    # （纯噪声也能算出"SNR 200+"），反而比单看幅度更容易误导。
    if not np.isfinite(rise) or rise < MIN_RISE_C:
        res.ok = False
        if base_level is None:
            res.reason = "数据缺少零点前的基线段，无法判断温升幅度"
        else:
            res.reason = (
                f"未检测到明显温升（相对零点前基线 {base_level:.2f} °C 的"
                f"最大抬升 {rise:.2f} °C，约 {res.rise_snr:.1f} 倍噪声 "
                f"σ={sigma:.2f} °C，阈值 {MIN_RISE_C} °C），判定实验实际未开始")
        return res

    # ---- 极性检查：必须是"升温"，不能是"下陷" ----
    # 遮挡（挡住辐射）会让读数**下陷**，这与 LFA 的"激光加热→升温"是方向相反的
    # 物理过程。若不查极性，一次纯遮挡也会被当成实验成功。
    #
    # 判据：比较曲线"向上凸出的量"与"向下凹陷的量"。
    # 正常 LFA：样品在时间零点前后处于环境温度，之后被脉冲抬高 → up >> dn；
    # 纯遮挡  ：读数只在遮挡期间被压低，其余时间贴环境温度 → dn >> up。
    #
    # 参考电平取「起始段中位数」与「全程中位数」中**较低**的那个：
    #   * 用起始段：符合 LFA 语义（零点时样品就是环境温度），单调上升的
    #     曲线（升温后不回落）也能正确判成"向上"；
    #   * 同时不准高于全程中位数：防止起始段恰好落在噪声高点而虚增 dn。
    #
    # 试过三种更细的判据，都在正常曲线上误伤，已弃用：
    #   * "峰两侧都要有更低的点"——冷却段 τ 在秒量级，峰后 ±0.4 s 仍贴着
    #     峰顶，1~3 脉冲的正常曲线全被误判成谷；
    #   * "峰点是局部窗口内最大值"——200 ms 平滑把峰顶整体后移约 w/2，
    #     峰点值必然小于窗口最大值，正常峰同样全挂；
    #   * "最低点是否在最高点之后"——末段衰减到接近起始温度时最低点常落在最后。
    count = max(1, int(cfg.pulse_count))
    peaks = find_peaks(t, temp, count)

    if sm.size > 10:
        head = sm[: max(10, sm.size // 10)]
        base = min(float(np.median(head)), float(np.median(sm)))
        up = float(np.percentile(sm, 99.5) - base)
        dn = float(base - np.percentile(sm, 0.5))
        if dn > up + POLARITY_MARGIN_C:
            dip_t = float(t[int(np.argmin(sm))])
            lowest = float(np.min(sm))
            res.ok = False
            res.peaks = peaks
            res.reason = (
                f"曲线的主要形态是**下陷**而不是升温（相对基线向上 "
                f"{up:.2f} °C、向下 {dn:.2f} °C，最低点在 {dip_t:.2f} s 处 "
                f"{lowest:.2f} °C）。被识别出的极值是谷而不是峰，这通常意味着"
                f"遮挡挡住了辐射，而不是样品被加热。LFA 需要「先升温、后冷却」。"
                f"若只是在验证遮挡是否有效，这个结果符合预期；"
                f"正式测量请让样品先被加热。")
            return res

    if not peaks:
        res.ok = False
        res.reason = (f"配置了 {count} 个脉冲，但没有识别到任何温度峰")
        return res

    # 峰数少于脉冲数：要看有没有「实际打了几炮」的记录。
    #
    #   * 逐炮记录（多脉冲新流程）：实际炮数 ≤ 识别峰数 → 正常，可能中途
    #     结束；只在两边相等时才算「都打到了」。
    #   * 没有逐炮记录（老数据、或单脉冲语义靠固件连发）：配了 N 炮却只
    #     看见 m 个峰就是异常，必须拒绝——否则「只挡住了辐射、根本没打够
    #     炮」会被当成实验成功（tools/waveform_check 的 C 组用例守着这条）。
    actual = len(cfg.pulse_zeros_rel_s) if cfg.pulse_zeros_rel_s else 0
    if count > 1 and len(peaks) < (actual or count):
        res.ok = False
        res.peaks = peaks
        res.reason = (f"配置了 {count} 个脉冲，但只识别到 {len(peaks)} 个温度峰")
        return res

    # 逐炮记录显示确实少打了几炮：如实记下差额，不整体判死。
    res.missing_pulses = max(0, count - len(peaks))

    res.peaks = peaks

    # ---- 截取窗口 ----
    # A 取**时间零点**（脉冲时刻）：4:1 的比例是相对脉冲定义的。
    # 若数据起点在零点之前（开火前基线），基线不算进 AM——否则 AM 里
    # 大半是平的，图上的升温沿会被压扁，比例也失去意义。
    if len(peaks) == 1:
        m1 = peaks[0].t
        tail = (m1 - t_a_lab) / TAIL_RATIO
        t_end = m1 + tail
    else:
        mn = peaks[-1].t
        mprev = peaks[-2].t
        tail = (mn - mprev) / TAIL_RATIO
        t_end = mn + tail

    t_end = max(t_end, peaks[-1].t)
    # 4:1 要求 B' 落在数据范围内。若峰太靠近末尾（人工结束得太早），
    # B' 会超出，只能钳到 t_b —— 此时比例不再是 4:1。
    # 早期版本静默钳位，界面上仍写着"4:1"却显示 9.3:1，属于欺骗性输出。
    # 现在显式记下 clamped，界面与结论里都会如实标注。
    if t_end > t_b + 1e-9:
        res.window_clamped = True
        t_end = t_b

    # 展示窗口的左端保留一段零点前的基线（最多占脉冲后窗口的 25%）：
    # 它让人一眼看出脉冲前的本底与噪声水平，是判断"这个峰是真的"的依据。
    # 基线太长则压缩曲线的可读性，所以按比例设上限。
    show_start = t_a
    if t_a < 0.0:
        show_start = max(t_a, -0.25 * max(t_end, 1e-3))
    res.window = (float(show_start), t_end)

    # ---- 标注区间：A→M1, M1→M2, ..., Mn→B' ----
    bounds = [t_a_lab] + [p.t for p in peaks] + [t_end]
    labels = []
    if len(peaks) == 1:
        # 需求里单脉冲写作 AM 与 MB'；这里统一成带下标的形式，与多脉冲一致
        labels = ["AM₁", "M₁B′"]
    else:
        labels.append("AM₁")
        for i in range(1, len(peaks)):
            labels.append(f"M{_sub(i)}M{_sub(i + 1)}")
        labels.append(f"M{_sub(len(peaks))}B′")

    res.intervals = [
        Interval(t0=bounds[i], t1=bounds[i + 1], label=labels[i])
        for i in range(len(bounds) - 1)
    ]
    return res


def clip_window(t: np.ndarray, temp: np.ndarray,
                res: AnalysisResult) -> tuple[np.ndarray, np.ndarray]:
    """把一段数据切到 ``res.window`` 以内（界面与导出共用）。

    多脉冲分段给出的 ``PulseSegment.t/temp`` 是**整段片段**：前面带脉冲前
    基线、后面带回温尾巴（实测第一炮长达 14.6 s）。直接拿它当某页的曲线，
    时间轴就远超 4:1 规定的读图窗口——界面上写着 4:1 却显示 5.25:1。
    ``multipulse.build()`` 里切不得（``_average()`` 要用完整片段做交集插值），
    所以只在展示/导出这一步切。
    """
    t = np.asarray(t, dtype=np.float64)
    temp = np.asarray(temp, dtype=np.float64)
    if res.window is not None:
        lo, hi = res.window
        keep = (t >= lo) & (t <= hi)
        if int(keep.sum()) > 2:
            return t[keep], temp[keep]
    return t, temp


# --------------------------------------------------------------------------
# 结论文本
# --------------------------------------------------------------------------

def build_conclusion(cfg: ExperimentConfig, res: AnalysisResult,
                     unit: str = "C", thermal=None) -> str:
    """生成 result_*/实验结论.md 的正文。

    ``thermal`` 是 :class:`lfa.theory.ThermalResult`；为 None 时跳过
    热物性一节（老结果、或模型所需输入不全时）。

    ``unit`` 决定**绝对温度**怎么写（K / °C）。早期版本收了这个参数却没用，
    结果是界面选了 K、导出的结论里仍写 °C——两处对不上，属于真实缺陷。
    温升幅度 Δθ 是温差，两种单位下数值相同，不换算。
    """
    usym = "K" if unit == "K" else "°C"
    t_off = 273.15 if unit == "K" else 0.0

    def fmt_t(x: float) -> str:
        return f"{x:.4f} s"

    lines = [
        "# LFA 变温导热系数测量 — 实验结果",
        "",
        f"- 实验开始：{cfg.started_at or '—'}",
        f"- 实验结束：{cfg.ended_at or '—'}",
        f"- 采样点：{cfg.n_samples:,}",
        f"- 平均采样率：{cfg.sample_rate_hz:,.0f} Hz",
    ]
    if cfg.start_delay_s < 0:
        lines.append(f"- 零点前基线：{-cfg.start_delay_s * 1000:.0f} ms"
                     "（脉冲之前的本底，用于判断真实温升）")
    elif cfg.start_delay_s > 0:
        lines.append(f"- 启动延迟：{cfg.start_delay_s * 1000:.0f} ms（零点至首点）")
    if cfg.trigger_uncertainty_ms:
        lines.append(f"- 时间零点：电磁铁通电时刻（板载时间戳换算），"
                     f"不确定度 ±{cfg.trigger_uncertainty_ms:.2f} ms")
        lines.append(f"- 板载时钟与电脑时钟偏差：{cfg.trigger_offset_ms:.1f} ms"
                     f"（已补偿）")
    if not cfg.trigger_ok:
        lines.append("- ⚠ 脉冲未见完整结束回报：脉宽是否真的执行存在疑问")

    lines += [
        "",
        "> 时间零点的物理含义：电磁铁通电、挡片移开、激光真正照到样品的那一刻，"
        "由单片机在动作瞬间记录的 ``micros()`` 换算得到，不是按下按钮的时刻。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 数值 |",
        "| --- | --- |",
        f"| 样品材料 | {cfg.material or '（未填写）'} |",
        f"| 比热容 | {cfg.specific_heat:g} J/(kg·K) |",
        f"| 密度 | {cfg.density:g} kg/m³ |",
        f"| 测温半径 | {cfg.radius_mm:g} mm |",
        f"| 样品厚度 | {cfg.thickness_mm:g} mm |",
        f"| 表面吸收率 | {cfg.absorptivity:g} |",
        f"| 遮挡过渡 | {cfg.shutter_rise_ms:g} ms |",
        f"| 环境温度 | {cfg.ambient_k:g} K |",
        f"| 激光功率 | {cfg.laser_power_w:g} W |",
        f"| 激光脉宽 | {cfg.pulse_width_s:g} s |",
        f"| 脉冲数 | {cfg.pulse_count} |",
    ]
    if cfg.pulse_count > 1:
        lines.append(f"| 脉冲间隔 | {cfg.pulse_gap_s:g} s（固定） |")

    lines += [
        "",
        "## 温升特征",
        "",
        f"- 最大温升：{res.delta_t:.2f} °C",
        f"- 结束实验时刻 B：{fmt_t(res.t_b)}",
    ]

    if res.ok and res.peaks:
        lines += ["", "### 峰点", "",
                  f"| 峰 | 时刻 | 温度 |", "| --- | --- | --- |"]
        for i, p in enumerate(res.peaks, 1):
            lines.append(f"| M{_sub(i)} | {fmt_t(p.t)} | {p.temp_c + t_off:.2f} {usym} |")

        lines += ["", "### 标注区间", "",
                  "| 区间 | 起点 | 终点 | 时长 |", "| --- | --- | --- | --- |"]
        for iv in res.intervals:
            lines.append(f"| {iv.label} | {fmt_t(iv.t0)} | {fmt_t(iv.t1)} "
                         f"| {iv.duration:.4f} s |")
        if res.window is not None:
            lines.append("")
            if res.window_clamped:
                lines.append(
                    f"截取窗口：{fmt_t(res.window[0])} — {fmt_t(res.window[1])}"
                    "（⚠ 峰太靠近结束时刻，B′ 被截到 B，实际不是 4:1）")
            else:
                lines.append(f"截取窗口：{fmt_t(res.window[0])} — "
                             f"{fmt_t(res.window[1])}（峰前 : 峰后 = "
                             f"{TAIL_RATIO:g} : 1）")
    else:
        lines += ["", f"> ⚠ 实验异常：{res.reason}",
                  ">", "> 曲线按完整时间窗口展示，未做截取与标注。"]

    lines += [
        "",
        "## 结论",
        "",
    ]
    if res.ok:
        lines.append(
            f"样品在 {cfg.pulse_count} 个脉冲下出现 {len(res.peaks)} 个可辨识的温度峰，"
            f"最大温升 {res.delta_t:.2f} °C。")
    else:
        lines.append("本次实验未获得可用的温升曲线，建议检查激光遮挡、"
                     "测温对准与平均时间设置后重测。")

    if thermal is not None:
        lines += _thermal_markdown(thermal, unit)
    else:
        lines += [
            "",
            "> 热导率与热扩散系数：本次未计算（缺少模型所需输入）。",
        ]

    lines.append("")
    return "\n".join(lines)


def _thermal_markdown(th, unit: str = "C") -> list[str]:
    """热物性一节。公式、数值、诊断都写进去，单独看这个 md 也能复现。"""
    usym = "K" if unit == "K" else "°C"
    t_off = 273.15 if unit == "K" else 0.0
    if not th.ok:
        return ["", "## 热物性", "", f"> ⚠ 未能计算：{th.reason}"]

    out = [
        "",
        "## 热物性（二维线源模型）",
        "",
        "模型：无限大平面、中心点源、功率 P 从 t=0 持续 t₀ 后停止。",
        "",
        "```",
        "Δθ(r,t) = P/(4πk) · [ E₁(r²/(4αt)) − E₁(r²/(4α(t−t₀)))·Θ(t−t₀) ]",
        "α = r²/(4A),  A = t_peak·(1−u)·(−ln(1−u))/u,  u = t₀/t_peak",
        "k = α · ρ · c_p",
        "```",
        "",
        "α 由峰时刻反解（只依赖 r、t_peak、t₀），k 由 α 与物性表值换算；",
        "激光功率、吸收率、样品厚度只作记录，不参与计算。",
        "",
        "| 量 | 数值 |",
        "| --- | --- |",
        ("| 热扩散系数 α | "
         f"{th.alpha_mm2_s:.3f} ± {th.alpha_err * 1e6:.3f} mm²/s |"
         if th.alpha_ok else
         "| 热扩散系数 α | 不可用（峰时刻贴近脉宽，反解发散） |"),
        ("| 导热系数 k | "
         f"{th.k_w_mk:.2f} ± {th.k_err:.2f} W/(m·K) |"
         if th.alpha_ok else
         "| 导热系数 k | 不可用（k = α·ρ·c_p，α 不可用） |"),
        f"| 峰值温升 Δθ_peak | {th.dtheta_peak:.3f} °C |",
        f"| 峰时刻 t_peak | {th.t_peak_s:.4f} s |",
        f"| 遮挡过渡 t_rise | {th.t_rise_s * 1e3:.0f} ms |",
    ]
    if th.alpha_ok and th.t_plateau[1] > th.t_plateau[0]:
        out.append(
            f"| 峰顶平台（峰值 − 2·SE 以上） | {th.t_plateau[0]:.2f}…"
            f"{th.t_plateau[1]:.2f} s（α 因此 ±"
            f"{th.alpha_plateau_err * 1e6:.3f} mm²/s） |")
    out += [
        f"| 冷态基线 | {th.baseline_c + t_off:.3f} {usym} |",
        f"| 单位厚度名义功率 P（仅记录） | {th.P_w_m:,.1f} W/m |",
        f"| 样品密度 ρ | {th.density_kg_m3:g} kg/m³ |",
        f"| 样品比热容 c_p | {th.specific_heat_j_kgk:g} J/(kg·K) |",
        f"| 形状因子 G（诊断） | {th.G:.4f} |",
    ]
    if th.fit.ok:
        out += [
            "",
            "### 曲线拟合校验（4:1 窗口内）",
            "",
            f"- 拟合 α：{th.fit.alpha * 1e6:.3f} mm²/s",
            f"- RMSE：{th.fit.rmse:.4f} °C（占峰温升 {th.fit.rel_rmse * 100:.1f}%）",
            f"- 峰时刻：模型 {th.fit.t_peak_model:.3f} s vs 实测 "
            f"{th.fit.t_peak_data:.3f} s（{th.fit.t_peak_dev * 100:+.0f}%）",
            f"- 结论：**{'模型可以描述这条曲线' if th.fit.good else '模型与曲线存在系统性偏差'}**",
        ]
    out += ["", "### 诊断", ""]
    out += [f"- {n}" for n in th.notes]
    return out


def config_to_json(cfg: ExperimentConfig, res: AnalysisResult,
                   unit: str = "C", thermal=None) -> str:
    """导出的 config.json：配置 + 分析摘要，便于将来「分析」模块直接读取。"""
    payload = {
        "format": "lfa-result/1",
        "config": cfg.to_dict(),
        "analysis": {
            "ok": res.ok,
            "reason": res.reason,
            "delta_t_c": res.delta_t,
            "t_b": res.t_b,
            "window": list(res.window) if res.window else None,
            "window_clamped": res.window_clamped,
            "peaks": [{"t": p.t, "temp_c": p.temp_c} for p in res.peaks],
            "intervals": [
                {"label": iv.label, "t0": iv.t0, "t1": iv.t1,
                 "duration": iv.duration}
                for iv in res.intervals
            ],
        },
        "display": {"temp_unit": unit},
    }
    if thermal is not None:
        payload["thermal"] = {
            "model": "2d-line-source-finite-pulse",
            "ok": thermal.ok,
            "reason": thermal.reason,
            "alpha_mm2_s": thermal.alpha_mm2_s,
            "alpha_err_mm2_s": thermal.alpha_err * 1e6,
            "k_w_mk": thermal.k_w_mk,
            "k_err_w_mk": thermal.k_err,
            "dtheta_peak_c": thermal.dtheta_peak,
            "t_peak_s": thermal.t_peak_s,
            "t_rise_s": thermal.t_rise_s,
            "noise_c": thermal.noise_c,
            "snr": thermal.snr,
            "plateau_s": list(thermal.t_plateau),
            "alpha_plateau_err_mm2_s": thermal.alpha_plateau_err * 1e6,
            "baseline_c": thermal.baseline_c,
            "P_w_m": thermal.P_w_m,
            "G": thermal.G,
            "fit": {
                "ok": thermal.fit.ok,
                "good": thermal.fit.good,
                "alpha_mm2_s": thermal.fit.alpha * 1e6,
                "rmse_c": thermal.fit.rmse,
                "rel_rmse": thermal.fit.rel_rmse,
                "t_peak_model_s": thermal.fit.t_peak_model,
                "t_peak_data_s": thermal.fit.t_peak_data,
                "t_peak_dev": thermal.fit.t_peak_dev,
            },
            "notes": list(thermal.notes),
        }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def compute_thermal(cfg: ExperimentConfig, t: np.ndarray, temp_c: np.ndarray,
                    peak: tuple[float, float] | None = None,
                    window: tuple[float, float] | None = None):
    """按配置调用二维线源模型。异常时返回带原因的失败结果，不抛给界面。

    ``peak`` 传入时用它作为峰时刻与峰温升，保证左栏的 α 与界面上标的 M 点
    是同一个峰（见 :func:`lfa.theory.analyze_thermal` 的同名参数）。

    ``window`` 是 4:1 展示窗口，拟合只用其中的数据（见
    :func:`lfa.theory.fit_curve`）。界面与导出必须传它：单脉冲整段记录里
    峰后还有数十秒回温尾段，尾段的基线漂移模型描述不了，会把拟合 α 与
    残差一起带偏。不传时退回整条曲线（只用于没有窗口概念的合成数据校验）。
    """
    from . import theory
    try:
        return theory.analyze_thermal(
            t, temp_c,
            radius_m=cfg.radius_mm / 1000.0,
            thickness_m=cfg.thickness_mm / 1000.0,
            t0=cfg.pulse_width_s,
            density_kg_m3=cfg.density,
            specific_heat_j_kgk=cfg.specific_heat,
            laser_power_w=cfg.laser_power_w,
            absorptivity=cfg.absorptivity,
            t_rise=cfg.shutter_rise_ms / 1000.0,
            peak=peak,
            fit_window=window)
    except Exception as exc:                                      # noqa: BLE001
        r = theory.ThermalResult()
        r.reason = f"热物性计算异常：{exc}"
        return r
