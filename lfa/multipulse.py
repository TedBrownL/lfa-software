"""多脉冲 = 重复实验：把一次长记录拆成若干个单脉冲，再给出平均单峰。

业务语义（2026-12 起）
-----------------------
多脉冲不再是「连续打 n 炮、间隔固定」，而是**同一个单脉冲实验重复 n 次**：

* 打完一炮后按**固定间隔**等待，再打下一炮；
* 每个单脉冲都有自己的时间零点（板载时间戳），彼此独立；
* 每个单脉冲都用**单脉冲那套**逻辑独立分析（峰值、4:1 截取、α/k）；
* 另外给出一条「平均单峰」——各单脉冲按**各自零点**对齐后逐点平均。

为什么按零点对齐而不是按峰对齐
------------------------------
α 由峰时刻反解（见 :mod:`lfa.theory`），峰时刻本身就是要测的量。若把各曲线
的峰平移到同一横坐标再平均，平均曲线的峰时刻就被构造成「零偏差」，反解出的
α 不再有物理含义。按零点对齐则保持每个峰的真实时刻，平均只是降噪。

为什么页面 1（全窗口）不给 α/k
-----------------------------
全窗口里含「回温等待」段——那里样品既没有被动加热，也不在模型的边界条件内。
二维线源模型描述的是**一次脉冲**的响应，套到含多个峰的长记录上算出来的 α
没有依据。所以全窗口只做展示与标注，数值留给各单脉冲页与平均页。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .experiment import AnalysisResult, ExperimentConfig
from .experiment import analyze as analyze_single

#: 脉冲间隔的默认值（s）。多脉冲按固定间隔执行，不判断是否回温。
DEFAULT_PULSE_GAP_S = 60.0


@dataclass
class PulseSegment:
    """一个单脉冲的数据与分析结果。"""

    index: int = 0                     # 1 起
    zero_s: float = 0.0                # 本脉冲零点，相对**第一个**零点
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    temp: np.ndarray = field(default_factory=lambda: np.zeros(0))
    res: AnalysisResult = field(default_factory=AnalysisResult)
    thermal: object = None             # theory.ThermalResult，延迟计算
    #: 与上一炮的间隔（s）。第一炮为 0。
    wait_s: float = 0.0

    @property
    def label(self) -> str:
        return f"脉冲 {self.index}"


@dataclass
class MultiResult:
    """多脉冲的整体结果：各单脉冲 + 平均单峰。"""

    ok: bool = True
    reason: str = ""
    pulses: list[PulseSegment] = field(default_factory=list)
    avg: PulseSegment | None = None
    baseline_c: float = 0.0
    #: 全窗口分析（页面 1 用）。它只作展示，不给 α/k。
    full: AnalysisResult = field(default_factory=AnalysisResult)
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.pulses)

    def page_count(self) -> int:
        """页面数 = 全窗口 1 页 + 每个单脉冲 1 页 + 平均 1 页。"""
        return 1 + self.n + (1 if self.avg is not None else 0)


def pulse_zeros(cfg: ExperimentConfig) -> list[float]:
    """配置里记录的各脉冲零点（相对第一个零点，s）。

    老 zip 没有这个字段：按「脉宽 + 最长等待」推算，保证仍能分段。
    """
    z = [float(x) for x in (cfg.pulse_zeros_rel_s or [])]
    if z:
        return z
    n = max(1, int(cfg.pulse_count))
    if n == 1:
        return [0.0]
    gap = max(float(cfg.pulse_gap_s), 1e-3)
    return [i * (float(cfg.pulse_width_s) + gap) for i in range(n)]


def baseline_level(t: np.ndarray, temp: np.ndarray) -> float:
    """第一个零点之前的基线中位数（样品真正的环境温度）。

    没有零点前数据时退回起始 10% 段——效果相同，因为那时零点就在起点。
    """
    t = np.asarray(t, dtype=np.float64)
    temp = np.asarray(temp, dtype=np.float64)
    if t.size == 0:
        return 0.0
    pre = t < 0.0
    if int(pre.sum()) >= 12:
        return float(np.median(temp[pre]))
    head = max(10, t.size // 10)
    return float(np.median(temp[:head]))


def _segment_bounds(t: np.ndarray, zeros: list[float],
                    pre_s: float) -> list[tuple[float, float]]:
    """切出每个单脉冲的 [起, 止) 时间区间（相对第一个零点）。"""
    t0 = float(t[0])
    t1 = float(t[-1])
    bounds: list[tuple[float, float]] = []
    for i, z in enumerate(zeros):
        lo = t0 if i == 0 else max(t0, z - pre_s)
        hi = zeros[i + 1] if i + 1 < len(zeros) else t1
        if hi <= lo:
            hi = lo + 1e-6
        bounds.append((lo, hi))
    return bounds


def _slice(t: np.ndarray, temp: np.ndarray, lo: float, hi: float):
    m = (t >= lo) & (t < hi)
    if int(m.sum()) < 2:
        # 末端点被 < 排掉时退回闭区间，避免最后一炮被切掉
        m = (t >= lo) & (t <= hi)
    return t[m], temp[m]


def _single_cfg(cfg: ExperimentConfig) -> ExperimentConfig:
    return replace(cfg, pulse_count=1)


def build(cfg: ExperimentConfig, t: np.ndarray, temp: np.ndarray,
          thermal_fn=None) -> MultiResult:
    """把整段记录拆成单脉冲，逐段分析，并给出平均单峰。

    ``thermal_fn(cfg, t, temp, peak, window)`` 用于算 α/k；为 None 时不算
    （UI 可以按页懒算）。``window`` 是本段自己的 4:1 展示窗口：拟合只用
    窗口内数据，不把峰后的回温尾段喂进去（见 :func:`lfa.theory.fit_curve`）。
    """
    t = np.asarray(t, dtype=np.float64)
    temp = np.asarray(temp, dtype=np.float64)
    out = MultiResult()
    n = max(1, int(cfg.pulse_count))
    if n <= 1 or t.size < 40:
        out.ok = False
        out.reason = "脉冲数为 1 或数据太短，不按多脉冲拆分"
        return out

    zeros = pulse_zeros(cfg)
    if len(zeros) < n:
        # 老 zip 或中途结束：按「脉宽 + 固定间隔」补齐缺失的零点
        step = float(cfg.pulse_width_s) + float(cfg.pulse_gap_s)
        zeros = list(zeros) + [zeros[-1] + step * k
                               for k in range(1, n - len(zeros) + 1)]
    zeros = sorted(float(z) for z in zeros[:n])

    out.baseline_c = baseline_level(t, temp)
    # 预采集基线长度：第一炮前的那段是真正的环境温度参照，其余脉冲
    # 用同样的长度向前取——固定间隔足够长时，那段同样接近环境温度。
    pre0 = max(0.0, -float(t[0]))
    pre_s = min(max(pre0, 0.0), 2.0) if pre0 > 0 else 0.2
    pre_s = max(pre_s, 0.2)

    single = _single_cfg(cfg)
    bounds = _segment_bounds(t, zeros, pre_s)
    waits = list(cfg.pulse_waits_s or [])

    for i, (lo, hi) in enumerate(bounds):
        ts, ys = _slice(t, temp, lo, hi)
        if ts.size < 40:
            out.notes.append(f"脉冲 {i + 1} 的数据只有 {ts.size} 点，无法分析")
            continue
        # 重定基准：本脉冲零点 = 0
        z = zeros[i]
        seg = PulseSegment(
            index=i + 1, zero_s=z,
            t=ts - z, temp=ys,
            wait_s=(waits[i] if i < len(waits) else 0.0))
        seg.res = analyze_single(seg.t, seg.temp, single)
        if thermal_fn is not None:
            seg.thermal = thermal_fn(single, seg.t, seg.temp,
                                     _peak_arg(seg.res),
                                     seg.res.window)
        out.pulses.append(seg)

    if not out.pulses:
        out.ok = False
        out.reason = "没有可用于分析的脉冲段"
        return out

    out.full = analyze_single(t, temp, cfg)
    out.avg = _average(out.pulses, single, thermal_fn)
    return out


def _peak_arg(res) -> tuple[float, float] | None:
    """把分析出的第一个峰转成 ``thermal_fn`` 的 ``peak`` 参数。

    单脉冲段只有一个峰。传它进去，左栏的 α 就与界面上标的 M 用同一个峰
    时刻——两者若各算各的，平台很平时能差到秒量级（实测最大 3.3 s）。
    """
    if res is None or not res.ok or not res.peaks:
        return None
    # 温度给**温升**（减基线），不是绝对温度：analyze_thermal 要的是抬升量，
    # 混用会让信噪比闸门把绝对温度当峰高（26 °C 对 0.1 °C 噪声 = 255σ）。
    p = res.peaks[0]
    return float(p.t), float(p.temp_c) - float(res.baseline_c)


def _average(pulses: list[PulseSegment], single: ExperimentConfig,
             thermal_fn=None) -> PulseSegment | None:
    """按各自零点对齐后逐点平均，得到「平均单峰」。

    各炮的单脉冲窗口左端都是零点前基线（共同起点），右端是 4:1 窗口的
    B′ = M·(1+1/4)，随该炮峰时刻 M 的散布而不同。平均曲线的右端取各窗口
    右端的**最大值**，而不是交集：

    * 取交集时右端是 min(B′)，由峰时刻最早的那一炮决定。炮数越多，某一炮
      的峰越可能偏早，min(B′) 越容易落到平均峰之前，平均曲线就只剩温升段。
      100 炮真机数据实测 min(B′)=0.684 s，而平均峰约 0.86 s，交集截断后
      平均峰被定位在 0.677 s，4:1 窗口随后被钳到 B，是假峰。
    * 取最大值后，平均曲线覆盖完整时间范围；再对平均曲线重新做单脉冲
      的峰值定位与 4:1 截取，平均页的展示窗口由平均曲线自己的峰决定。

    逐点平均时所有炮都按**统一的窗口 [lo, hi]** 计入（hi 取各炮窗口右端
    的最大值）：每条曲线在自己的完整片段上插值，只要该段数据覆盖到，分母
    就恒为炮数。旧做法越过某条曲线自己的 B′ 后就把该炮剔除，分母从炮数
    一路降到 1~2，尾部只剩下少数几炮的原始噪声，平均峰被噪声推到平台末尾
    （实测 10 炮、50 炮都把峰定到尾部），4:1 的 B′ 随之超出数据范围而被
    误判为「过早结束」。统一窗口后各时间点噪声水平一致，平均峰稳定落在
    各炮峰的中位附近。
    """
    usable = [p for p in pulses if p.t.size > 10]
    if len(usable) < 2:
        return None

    wins = []
    for p in usable:
        if p.res.window is not None:
            wins.append((float(p.res.window[0]), float(p.res.window[1])))
        else:
            wins.append((float(p.t[0]), float(p.t[-1])))

    # 左端取各窗口左端的最大值：那里每一条曲线都有数据，公共的零点前基线
    # 不会被某条缺数据的曲线拉偏。右端取各窗口右端的最大值，见文档字符串。
    lo = max(w[0] for w in wins)
    hi = max(w[1] for w in wins)
    # 统一窗口要保证每炮在该区间内都有数据（分母恒为炮数），所以把端点
    # 收到所有段都实际覆盖的范围。
    lo = max(lo, max(float(p.t[0]) for p in usable))
    hi = min(hi, min(float(p.t[-1]) for p in usable))
    if hi - lo < 1e-3:
        return None

    # 公共时间轴：取各段点距的中位数，点数按总跨度换算，不按最短那段截短
    # （右端取最大值后跨度可比最短段更长，截短会降低采样密度）。
    dts = [float(np.median(np.diff(p.t))) for p in usable if p.t.size > 2]
    dt = float(np.median(dts)) if dts else 1e-3
    n_pts = max(8, int(round((hi - lo) / dt)) + 1)
    grid = np.linspace(lo, hi, n_pts)

    acc = np.zeros_like(grid)
    count = np.zeros_like(grid)
    for p in usable:
        # 统一窗口 [lo, hi]：不按各炮自己的 B′ 截断，用完整片段插值，
        # 分母保持为炮数，避免尾部只剩少数几炮、噪声被放大。
        m = (grid >= p.t[0]) & (grid <= p.t[-1])
        if not m.any():
            continue
        acc[m] += np.interp(grid[m], p.t, p.temp)
        count[m] += 1.0
    if not np.all(count > 0):
        # 窗口连续且都含 lo，正常不会出现无覆盖的点；出现时按未覆盖区间截掉，
        # 避免把除零产生的 inf 交给分析。
        ok = count > 0
        if not ok.any():
            return None
        first = int(np.argmax(ok))
        last = ok.size - 1 - int(np.argmax(ok[::-1]))
        grid, acc, count = grid[first:last + 1], acc[first:last + 1], count[first:last + 1]
        if not np.all(count > 0):
            return None
    avg_temp = acc / count

    seg = PulseSegment(index=0, zero_s=0.0, t=grid, temp=avg_temp)
    seg.res = analyze_single(grid, avg_temp, single)
    if thermal_fn is not None:
        seg.thermal = thermal_fn(single, grid, avg_temp, _peak_arg(seg.res),
                                 seg.res.window)
    return seg
