"""多脉冲 = 重复实验：把一次长记录拆成若干个单脉冲，再给出平均单峰。

业务语义（2026-12 起）
-----------------------
多脉冲不再是「连续打 n 炮、间隔固定」，而是**同一个单脉冲实验重复 n 次**：

* 打完一炮后等样品回到环境温度并稳定，再打下一炮；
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

#: 「回到常温」的绝对判据：最近窗口内的温度中位数与基线之差（°C）。
COOL_TOL_ABS_C = 0.2
#: 「稳定」的判据：最近窗口内的温度极差（°C）。只看绝对值不够——
#: 样品可能停在比基线高 0.5 °C 的地方不再变化，那时再打一炮就会叠加升温。
COOL_TOL_SPAN_C = 0.05
#: 判稳用的观察窗口长度（s）。
COOL_WINDOW_S = 1.0
#: 打完一炮后至少等这么久才允许判稳。脉宽内温度还在上升，若不等，
#: 「极差小」会在升温沿的某个瞬间被误判成稳定。
MIN_SETTLE_FACTOR = 2.0


@dataclass
class PulseSegment:
    """一个单脉冲的数据与分析结果。"""

    index: int = 0                     # 1 起
    zero_s: float = 0.0                # 本脉冲零点，相对**第一个**零点
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    temp: np.ndarray = field(default_factory=lambda: np.zeros(0))
    res: AnalysisResult = field(default_factory=AnalysisResult)
    thermal: object = None             # theory.ThermalResult，延迟计算
    #: 开炮前是否判定已回温。False 表示等超时了被强制开炮，
    #: 此时基线可能仍偏高，温升会被低估——必须让用户看到。
    stable: bool = True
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
    gap = max(float(cfg.max_cool_wait_s), 1e-3)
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


def cooling_stable(t: np.ndarray, temp: np.ndarray, baseline_c: float,
                   tol_abs: float = COOL_TOL_ABS_C,
                   tol_span: float = COOL_TOL_SPAN_C,
                   window_s: float = COOL_WINDOW_S) -> tuple[bool, str]:
    """最近 ``window_s`` 内是否已回到基线并稳住。

    两条同时成立才算稳定：

    * **绝对值**：窗口内中位数与基线的差在 ``tol_abs`` 内 —— 排除「还热着」；
    * **稳定性**：窗口内极差在 ``tol_span`` 内 —— 排除「正在快速变温中」。

    只用其中一条都不够：只看绝对值会在降温途中某次恰好穿过基线时误判；
    只看稳定性会在「停在高于基线处不再变化」时误判。
    """
    t = np.asarray(t, dtype=np.float64)
    temp = np.asarray(temp, dtype=np.float64)
    if t.size < 20:
        return False, "数据不足，尚不能判稳"
    t_end = float(t[-1])
    m = t >= t_end - float(window_s)
    n = int(m.sum())
    if n < 10:
        return False, f"最近 {window_s:g} s 内只有 {n} 点，尚不能判稳"
    seg = temp[m]
    span = float(np.max(seg) - np.min(seg))
    level = float(np.median(seg))
    dev = level - float(baseline_c)
    ok = (span <= tol_span) and (abs(dev) <= tol_abs)
    msg = (f"最近 {window_s:g} s：极差 {span:.3f} °C"
           f"（需 ≤{tol_span:g}），相对基线 {dev:+.2f} °C"
           f"（需 |·|≤{tol_abs:g}）")
    return ok, msg


def min_settle_s(pulse_width_s: float) -> float:
    """打完一炮后至少等这么久才允许判稳。"""
    return max(MIN_SETTLE_FACTOR * float(pulse_width_s), 0.5)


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

    ``thermal_fn(cfg, t, temp)`` 用于算 α/k；为 None 时不算（UI 可以按页懒算）。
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
        zeros = list(zeros) + [
            zeros[-1] + (float(cfg.pulse_width_s) + float(cfg.max_cool_wait_s))
            * (i + 1) for i in range(n - len(zeros))]
    zeros = sorted(float(z) for z in zeros[:n])

    out.baseline_c = baseline_level(t, temp)
    # 预采集基线长度：第一炮前的那段是真正的环境温度参照，其余脉冲
    # 用同样的长度向前取——此时样品已被判定回温，那段同样接近环境温度。
    pre0 = max(0.0, -float(t[0]))
    pre_s = min(max(pre0, 0.0), 2.0) if pre0 > 0 else 0.2
    pre_s = max(pre_s, 0.2)

    single = _single_cfg(cfg)
    bounds = _segment_bounds(t, zeros, pre_s)
    flags = list(cfg.pulse_stable_flags or [])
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
            stable=(flags[i] if i < len(flags) else True),
            wait_s=(waits[i] if i < len(waits) else 0.0))
        seg.res = analyze_single(seg.t, seg.temp, single)
        if thermal_fn is not None:
            seg.thermal = thermal_fn(single, seg.t, seg.temp)
        out.pulses.append(seg)

    if not out.pulses:
        out.ok = False
        out.reason = "没有可用于分析的脉冲段"
        return out

    out.full = analyze_single(t, temp, cfg)
    out.avg = _average(out.pulses, single, thermal_fn)
    return out


def _average(pulses: list[PulseSegment], single: ExperimentConfig,
             thermal_fn=None) -> PulseSegment | None:
    """按各自零点对齐后逐点平均，得到「平均单峰」。

    平均区间取各单脉冲**分析窗口**的交集：交集之外并非所有曲线都有数据，
    硬凑会把某一条的尾巴当成平均值的一部分。交集为空时退回最短的那条。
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
    lo = max(w[0] for w in wins)
    hi = min(w[1] for w in wins)
    if hi - lo < 1e-3:
        k = int(np.argmin([w[1] - w[0] for w in wins]))
        lo, hi = wins[k]
        usable = [usable[k]]
        if len(usable) < 2:
            return None

    # 公共时间轴：取各段点距的中位数，点数取最短那条的长度，避免插值后
    # 凭空造出比原始数据更密的点（那只是把噪声抹匀，不增加信息）。
    dts = [float(np.median(np.diff(p.t))) for p in usable if p.t.size > 2]
    dt = float(np.median(dts)) if dts else 1e-3
    n_pts = max(8, min(int((hi - lo) / dt) + 1,
                       min(p.t.size for p in usable)))
    grid = np.linspace(lo, hi, n_pts)

    acc = np.zeros_like(grid)
    for p in usable:
        acc += np.interp(grid, p.t, p.temp)
    avg_temp = acc / len(usable)

    seg = PulseSegment(index=0, zero_s=0.0, t=grid, temp=avg_temp)
    seg.res = analyze_single(grid, avg_temp, single)
    if thermal_fn is not None:
        seg.thermal = thermal_fn(single, grid, avg_temp)
    return seg
