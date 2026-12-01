"""二维线源模型：由一次温升曲线算出热扩散系数与导热系数。

模型来源
--------
无限大平面、中心点源、功率 ``P``（W/m，即"二维线源"的截面功率）从 t=0
持续加热到 ``t₀`` 后停止。热方程为

    ρc ∂T/∂t = k ∇²T + P·δ²(r)

先写瞬时脉冲解，再对时间卷积，得到（Δθ = T − T_∞，ρc = k/α）：

    Δθ(r,t) = P/(4πk) · [ E₁(r²/(4αt)) − E₁(r²/(4α(t−t₀)))·Θ(t−t₀) ]

``E₁`` 是指数积分。``r`` 是测温点到光斑中心的距离（界面上的"测温半径"）。

峰时刻
------
对 t 求导并令其为零，得到

    ln(t/(t−t₀)) = A·t₀/(t(t−t₀)),     A ≡ r²/(4α)

图片里说这是"关于 t_peak 的单变量超越方程，无初等闭式解"——**正着解确实
只能数值求根**。但反过来解 α 是可显式写出的：

    u = t₀/t_peak
    A = t_peak·(1−u)·(−ln(1−u))/u          （u→0 时用 log1p 保精度）
    α = r²/(4A)

这也是本模块估计 α 的主路径：它只依赖 t_peak、t₀、r 三个量，
不需要知道功率、吸收率、发射率，因此鲁棒。

导热系数
--------
由峰值温升 Δθ_peak 反解 k：

    k = P·G / (4π·Δθ_peak),   G = E₁(A/t_peak) − E₁(A/(t_peak−t₀))

``P`` 是**单位厚度**吸收的功率（W/m）：P = 激光功率 × 吸收率 / 样品厚度。
吸收率与厚度都是易错的量，所以本模块把它们显式暴露，并把它们的相对误差
直接传递到 k 的相对误差上（两者是线性关系，见 :func:`k_uncertainty`）。

为什么必须做吻合度诊断
----------------------
峰值点能对上，不代表模型描述了整条曲线——这正是实测数据里出现过的情况：
反算出的 α 落在不锈钢的典型值上（4.0 mm²/s），但把 α 代回模型后，
曲线在上升段与衰减段都系统性偏离。**只有峰点是"对"的时候，α 与 k 都可以
是巧合。** 因此本模块额外给出 ``fit_alpha/amp/t0``、RMSE 与峰时刻偏差，
界面必须把这些一起显示，不能用单一数字冒充结论。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import exp1

#: 吻合度判据：归一化 RMSE 超过这个比例就提示"模型不能描述这条曲线"
FIT_RMSE_WARN = 0.05

#: 峰时刻相对偏差超过这个比例也提示
FIT_TPEAK_WARN = 0.10

#: 峰时刻与脉宽之比低于这个值时，α 的反解是病态的。
#:
#: 推导：A = t_peak·(1−u)·(−ln(1−u))/u，u = t₀/t_peak。u→1 时
#: (1−u)(−ln(1−u)) → 0，A 迅速趋于 0，而 α = r²/(4A) 随之发散。
#: 物理上这意味着"峰出现得太早，几乎和脉冲同时"——此时曲线几乎不含
#: 扩散信息，任何 α 都能凑出类似形状。实测里一旦 t_peak < 1.5·t₀，
#: α 就会跳到几百 mm²/s 这种没有对应材料的数值。
TPEAK_OVER_T0_MIN = 1.5

#: 常见固体的热扩散系数上限（m²/s）。金刚石约 1.2e-3，是已知最高的；
#: 超过这个量级只能说明反解本身失效，而不是"找到了超导材料"。
ALPHA_MAX = 1.5e-3

#: 峰值温升 / 单点噪声 σ 的下限。低于此值时"峰"与噪声起伏无法区分，
#: 反解出的 α、k 全是噪声的形状，必须拒绝（实测出现过 SNR=1.5 却算出
#: α=2.66 与 3.72 两个相差 40% 的结果）。
MIN_PEAK_SNR = 5.0


# --------------------------------------------------------------------------
# 基本函数
# --------------------------------------------------------------------------

def _e1(z):
    """E₁(z)，z>0。z 极小时 exp1 仍可算；这里只做下限保护。"""
    return exp1(np.maximum(z, 1e-300))


def shape(t, A: float, t0: float, t_rise: float = 0.0) -> np.ndarray:
    """无量纲形状因子：E₁(A/t) − E₁(A/(t−t₀))·Θ(t−t₀)。

    乘上 ``P/(4πk)`` 就是温升。抽出来是因为拟合时它只与 A、t₀ 有关，
    幅度是另一个线性参数（可分离，拟合更稳）。

    ``t_rise``：**机械遮挡的通光过渡时间**。挡片不是瞬间移开的，中间必然
    经过"挡一半光斑"的时刻，那段时间的实际功率是斜坡而不是阶跃。这里用
    "功率在 t_rise 内线性上升"等效，于是形状因子是上式的滑动平均：

        shape_rise(t) = (1/t_rise)·∫_{t−t_rise}^{t} shape_0(τ) dτ

    为什么不能忽略：挡片走完全程约几毫秒到几十毫秒，而 t₀ 只有 100 ms。
    若过渡占 t₀ 的 20%，相当于实际脉宽偏短且起始沿变缓——α 由峰时刻定，
    起始沿变缓会把峰往后推，直接变成 α 的系统偏差。
    """
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros_like(t)
    m = t > 0
    out[m] = _e1(A / t[m])
    m2 = t > t0
    out[m2] -= _e1(A / (t[m2] - t0))

    if t_rise > 0:
        if t.size > 50 and np.all(np.diff(t) > 0):
            # 密集且递增：累积梯形积分，O(n)，6 万点也很快
            dt = np.diff(t)
            cum = np.concatenate(
                ([0.0], np.cumsum(0.5 * (out[1:] + out[:-1]) * dt)))
            left = np.interp(t - t_rise, t, cum)
            total = cum - left
            out = total / t_rise
        else:
            # 稀疏/单点（peak_gain 就只传一个 t_peak）：逐点求积，
            # 否则累积积分的横坐标退化成一点，结果全成 0。
            out = np.array([
                _rise_mean(float(x), A, t0, t_rise) for x in t
            ])
    return out


def _rise_mean(tq: float, A: float, t0: float, t_rise: float,
               n: int = 400) -> float:
    """单点求 (1/t_rise)·∫_{tq−t_rise}^{tq} shape_0(τ)dτ（功率线性上升的等效）。"""
    tau = np.linspace(0.0, t_rise, n)
    v = np.zeros(n)
    m = (tq - tau) > 0
    v[m] = _e1(A / (tq - tau[m]))
    m2 = (tq - tau) > t0
    v[m2] -= _e1(A / (tq - tau[m2] - t0))
    return float(np.trapezoid(v, tau) / t_rise)


def theta(t, A: float, t0: float, amp: float,
          t_rise: float = 0.0) -> np.ndarray:
    """温升 Δθ(t) = amp · shape(t)，amp = P/(4πk)。"""
    return amp * shape(t, A, t0, t_rise)


def peak_time(r: float, alpha: float, t0: float,
              t_rise: float = 0.0) -> float:
    """由 α 正算峰时刻。

    ``t_rise=0``：解析式数值求根（t→t₀⁺ 时 f→−∞，t→∞ 时 f→0⁺，中间单调）。
    ``t_rise>0``：解析式不再成立（过渡是滑动平均，求导没有闭式），改为
    直接在形状因子上找极大——粗网格定位后黄金分割细化。只在需要时才走
    这条路，因为调用次数很少（每次分析两三次）。
    """
    A = r * r / (4.0 * alpha)
    if t_rise <= 0:
        f = lambda t: np.log(t / (t - t0)) - A * t0 / (t * (t - t0))  # noqa: E731
        lo, hi = t0 * (1.0 + 1e-9), max(1e3 * t0, 1e3)
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # 过渡会把峰往后推约 t_rise/2，搜索上界按"扩散时间 + 过渡"给足
    hi_t = max(4.0 * A, 50.0 * t0) + t0 + 4.0 * t_rise
    grid = np.linspace(t0 * (1.0 + 1e-6), hi_t, 600)
    vals = shape(grid, A, t0, t_rise)
    i = int(np.argmax(vals))
    lo = float(grid[max(0, i - 1)])
    hi = float(grid[min(grid.size - 1, i + 1)])
    # 黄金分割：单峰区间内收敛
    g = 0.6180339887
    for _ in range(120):
        m1 = hi - g * (hi - lo)
        m2 = lo + g * (hi - lo)
        if float(shape(np.array([m1]), A, t0, t_rise)[0]) < \
                float(shape(np.array([m2]), A, t0, t_rise)[0]):
            lo = m1
        else:
            hi = m2
        if hi - lo < 1e-9:
            break
    return 0.5 * (lo + hi)


def alpha_from_tpeak(r: float, t_peak: float, t0: float,
                     t_rise: float = 0.0) -> tuple[float, float]:
    """由峰时刻反解 (α, A)。见模块文档里的闭式表达。

    ``t_rise>0`` 时闭式不再成立（它假设阶跃加热），改为对 A 二分：峰时刻
    随 A 单调增，所以二分稳定。若不做这一步，有过渡的数据会被**系统性地**
    解出偏低的 α（实测 r=2 mm、50 ms 过渡时偏低 11%），而且从结果里看不出
    来——这正是它必须修的原因。
    """
    if not (t_peak > t0 > 0):
        raise ValueError(f"峰时刻 {t_peak} 必须大于脉宽 {t0}")
    if t_rise <= 0:
        u = t0 / t_peak
        A = t_peak * (1.0 - u) * (-np.log1p(-u)) / u
        return r * r / (4.0 * A), A

    lo, hi = 1e-6, 1e6
    for _ in range(200):
        mid = np.sqrt(lo * hi)          # A 跨数个量级，用几何中点
        tp = peak_time(r, r * r / (4.0 * mid), t0, t_rise)
        if tp < t_peak:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.0 + 1e-9:
            break
    A = float(np.sqrt(lo * hi))
    return r * r / (4.0 * A), A


def peak_gain(A: float, t_peak: float, t0: float,
              t_rise: float = 0.0) -> float:
    """G = 峰时刻的无量纲形状因子，用于由幅度反解 k。"""
    return float(shape(np.array([t_peak]), A, t0, t_rise)[0])


def k_from_peak(P: float, dtheta_peak: float, A: float,
                t_peak: float, t0: float,
                t_rise: float = 0.0) -> tuple[float, float]:
    """由峰值温升反解 (k, G)。``P`` 为单位厚度吸收功率 W/m。"""
    G = peak_gain(A, t_peak, t0, t_rise)
    if G <= 0 or dtheta_peak <= 0:
        return float("nan"), G
    return P * G / (4.0 * np.pi * dtheta_peak), G


# --------------------------------------------------------------------------
# 不确定性
# --------------------------------------------------------------------------

def alpha_uncertainty(r: float, t_peak: float, alpha: float,
                      dr: float = 0.0, dt: float = 0.0) -> float:
    """α 的相对误差：α ∝ r²，且 α ∝ 1/A，A 主要由 t_peak 决定。

    在 t_peak ≫ t₀ 的工况下 A ≈ t_peak，于是 δα/α ≈ 2δr/r + δt/t。
    """
    rel = 0.0
    if r > 0:
        rel += 2.0 * (dr / r) ** 2
    if t_peak > 0:
        rel += (dt / t_peak) ** 2
    return float(alpha * np.sqrt(rel))


def k_uncertainty(k: float, P: float, dtheta: float,
                  dP: float = 0.0, dtheta_err: float = 0.0,
                  alpha: float = 0.0, dalpha: float = 0.0) -> float:
    """k 的相对误差。k ∝ P/Δθ_peak，且 Δθ_peak ∝ 1/α（α 大则峰低），故 k ∝ P·α。

    所以 α 的相对误差会**放大** k 的误差，而 P 里包含了吸收率与厚度两个
    易错量，它们的相对误差直接就是 k 的相对误差。
    """
    rel2 = 0.0
    if P > 0 and dP:
        rel2 += (dP / P) ** 2
    if dtheta > 0 and dtheta_err:
        rel2 += (dtheta_err / dtheta) ** 2
    if alpha > 0 and dalpha:
        rel2 += (dalpha / alpha) ** 2
    return float(abs(k) * np.sqrt(rel2))


# --------------------------------------------------------------------------
# 拟合（整条曲线）
# --------------------------------------------------------------------------

@dataclass
class CurveFit:
    """整条曲线的拟合结果，用来判断"模型能不能描述这次测量"。"""

    ok: bool = False
    reason: str = ""
    A: float = 0.0
    alpha: float = 0.0
    t0: float = 0.0
    amp: float = 0.0
    rmse: float = 0.0           # 绝对残差（°C）
    rel_rmse: float = 0.0       # RMSE / 峰温升
    t_peak_model: float = 0.0
    t_peak_data: float = 0.0
    t_peak_dev: float = 0.0     # 相对偏差
    n_points: int = 0
    #: 拟合时固定使用的遮挡过渡时间（s），只作记录，不参与优化
    t_rise: float = 0.0
    #: 拟合得到的 k（需要 P；P 未知时为 nan）
    k: float = 0.0

    @property
    def good(self) -> bool:
        """模型是否真的描述了这条曲线（不只是峰点对上）。"""
        return (self.ok and self.rel_rmse <= FIT_RMSE_WARN
                and abs(self.t_peak_dev) <= FIT_TPEAK_WARN)


@dataclass
class ThermalResult:
    """一次实验的热物性结论。全部字段都可能是"算不出来"，用 ok 区分。"""

    ok: bool = False
    reason: str = ""
    # 输入
    radius_m: float = 0.0
    thickness_m: float = 0.0
    t0_s: float = 0.0
    laser_power_w: float = 0.0
    absorptivity: float = 1.0
    dtheta_peak: float = 0.0
    t_peak_s: float = 0.0
    t_rise_s: float = 0.0           # 遮挡过渡时间（0 = 阶跃）
    baseline_c: float = 0.0
    noise_c: float = 0.0            # 单点噪声 σ（°C）
    snr: float = 0.0                # 峰值温升相当于多少倍噪声
    # 结果
    alpha_m2_s: float = 0.0          # 热扩散系数
    alpha_mm2_s: float = 0.0
    k_w_mk: float = 0.0              # 导热系数
    P_w_m: float = 0.0               # 单位厚度吸收功率
    G: float = 0.0
    alpha_err: float = 0.0
    #: 峰顶平台本身带来的 α 不确定度（m²/s）。峰顶是平的，locate_peak
    #: 给的只是平台里的一点，α ∝ 1/t_peak 对这一点很敏感；这个分量
    #: 无法靠多采数据降低，只能靠加大测温半径/降低峰顶平坦度。
    alpha_plateau_err: float = 0.0
    #: 峰顶平台的时间范围 (t_lo, t_hi)，温度在峰值 2% 以内的那段
    t_plateau: tuple[float, float] = (0.0, 0.0)
    k_err: float = 0.0
    fit: CurveFit = field(default_factory=CurveFit)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------

def peak_plateau(t: np.ndarray, d: np.ndarray, t_peak: float,
                 dtheta_peak: float, sigma: float = 0.0,
                 half_frac: float = 0.02) -> tuple[float, float]:
    """峰顶"平台"的时间跨度：温度落在峰值附近（不低于最低门槛）的那段。

    为什么需要它：二维线源的峰顶非常平——峰附近温度对时间的二阶导很小，
    实测里出现过 6.5 s 到 12 s 全落在同一个 0.1 °C 量化台阶上的情况。
    这时 ``locate_peak`` 给出的那一个时刻其实只是平台里随机的一点，
    而 α ∝ 1/t_peak 直接线性地依赖它：

        实测 t_peak 在 8.0…11.0 s 之间，α 就在 2.9…2.1 mm²/s 之间。

    也就是说 **α 的真实不确定度由平台宽度决定，不是由噪声决定**。

    门槛怎么取：``dtheta_peak·(1−half_frac)`` 与 ``dtheta_peak − 0.5σ``
    取**更宽松**的那个（即离峰顶更远的边界）。只用百分比不行——实测
    峰 1.06 °C、量化台阶 0.1 °C（= 9.5%），2% 的门槛根本找不到平台，
    会报出"平台宽度为 0"这种明显不实的结论。噪声项保证阈值不严于
    数据本身的分辨力。

    返回 ``(t_lo, t_hi)``，平台左右边界；无平台时返回 (t_peak, t_peak)。
    """
    thr = dtheta_peak * (1.0 - half_frac)
    if sigma > 0:
        thr = min(thr, dtheta_peak - 0.5 * sigma)
    # 先把曲线平滑再判边界：σ 与阈值只差几个百分点，逐点判会被噪声
    # 立刻打断（实测峰 1.06 °C、σ=0.105 °C，阈值比峰低 5%，噪声一步就
    # 掉下去）。平滑窗取采样点数的 0.5%，约等于 100 ms 量级。
    from .experiment import boxcar
    w = max(3, int(d.size * 0.005))
    ds = boxcar(np.asarray(d, dtype=np.float64), w)
    m = ds >= thr
    if m.sum() < 3:
        return t_peak, t_peak
    # 只保留峰附近连续的一段，避免把别处的异常值算进来
    i = int(np.argmin(np.abs(t - t_peak)))
    lo = i
    while lo > 0 and m[lo - 1]:
        lo -= 1
    hi = i
    while hi < m.size - 1 and m[hi + 1]:
        hi += 1
    return float(t[lo]), float(t[hi])


def _noise_sigma(d: np.ndarray) -> float:
    """单点噪声 σ，用一阶差分的 MAD 估（复用 :mod:`lfa.experiment` 的实现）。

    为什么不用 ``np.std``：曲线本身有真实温升，标准差几乎全部来自斜率。
    差分里斜率只贡献一个常数偏移，MAD 会把它当离群值剔掉。
    """
    from .experiment import robust_sigma
    return robust_sigma(d)


def _baseline(t: np.ndarray, y: np.ndarray) -> float:
    """冷态基线：取零点之前的中位数；没有零点前数据就取首 0.2 s。"""
    pre = t < 0.0
    if pre.sum() > 30:
        return float(np.median(y[pre]))
    n = max(30, int(0.2 * (t.size / max(t[-1] - t[0], 1e-9))))
    return float(np.median(y[: min(n, y.size)]))


def locate_peak(t: np.ndarray, d: np.ndarray,
                smooth_s: float = 0.08) -> tuple[float, float]:
    """找峰的 (t_peak, 峰温升)。

    为什么不能直接 ``argmax``：二维线源的峰顶非常平（在峰附近温度对时间的
    二阶导很小），0.05 °C 的量化噪声就能把 argmax 挪开好几秒。实测中
    1.3 °C 的峰在峰顶 ±1 s 内的起伏只有几 mK，直接 argmax 会随机取到某个
    噪声极大点上，导致 α 偏差 20% 以上。

    做法：先按 ``smooth_s`` 做滑动平均再取极大，然后用抛物线拟合峰顶邻域
    得到亚采样精度的峰时刻。峰温升仍取**原始**数据在该时刻邻域内的均值，
    避免平滑把峰值削低。
    """
    from .experiment import boxcar

    d = np.asarray(d, dtype=np.float64)
    n = d.size
    if n < 50:
        i = int(np.argmax(d))
        return float(t[i]), float(d[i])

    fs = (n - 1) / max(float(t[-1] - t[0]), 1e-9)
    w = max(1, int(round(fs * smooth_s)))
    s = boxcar(d, min(w, max(3, n // 8)))
    i = int(np.argmax(s))

    # 峰顶抛物线拟合：取顶点两侧各 k 点，拟合 y = a τ² + b τ + c
    k = max(3, min(int(0.15 * w) + 3, n // 10))
    lo, hi = max(0, i - k), min(n, i + k + 1)
    if hi - lo >= 5:
        xs = t[lo:hi] - t[i]
        try:
            c2, c1, _ = np.polyfit(xs, s[lo:hi], 2)
            if c2 < 0:
                dt = -c1 / (2.0 * c2)
                if abs(dt) <= abs(xs[-1]):
                    t_pk = float(t[i] + dt)
                else:
                    t_pk = float(t[i])
            else:
                t_pk = float(t[i])
        except Exception:                                         # noqa: BLE001
            t_pk = float(t[i])
    else:
        t_pk = float(t[i])

    # 峰温升取原始数据在峰时刻附近的均值（平滑会把尖顶削低）
    j = int(np.argmin(np.abs(t - t_pk)))
    half = max(1, min(w, 50) // 2)
    seg = d[max(0, j - half): j + half + 1]
    return t_pk, float(np.mean(seg))


def fit_curve(t: np.ndarray, y: np.ndarray, radius_m: float,
              t0: float, baseline: float,
              t_rise: float = 0.0) -> CurveFit:
    """把整条（零点后的）曲线拟合成二维线源模型。

    拟合顺序有讲究：先用峰值点给出 A 的初值（解析反解），再放开 A、t₀、amp。
    直接给常数初值在 t_peak 跨度大的数据上容易落到局部极小。

    ``t_rise`` 按配置**固定**参与拟合，不作为自由参数。原因：遮挡过渡时间
    与 A、amp 在峰高上是退化的（过渡长 → 峰低，amp 正好可以补偿），放开它
    会让拟合在"过渡长一点、幅度大一点"和"过渡短、幅度小"之间自由滑动，
    把系统偏差吸收进参数里，诊断就失效了。
    """
    cf = CurveFit()
    d = np.asarray(y, dtype=np.float64) - baseline
    ok = (t > max(0.02, 0.2 * t0)) & (d > 0.02 * float(np.max(d)))
    if ok.sum() < 200:
        cf.reason = f"可用于拟合的点太少（{int(ok.sum())}）"
        return cf

    tf, yf = t[ok], d[ok]
    cf.t_peak_data, _ = locate_peak(tf, yf)
    cf.n_points = int(tf.size)

    try:
        a0, _ = alpha_from_tpeak(radius_m, cf.t_peak_data, t0, t_rise)
        A0 = radius_m ** 2 / (4.0 * a0)
    except ValueError:
        A0 = max(cf.t_peak_data, 1e-3)

    p0 = [A0, t0, float(np.max(yf) * 1.3)]
    bounds = ([1e-4, t0 * 0.5, 0.0], [1e5, t0 * 1.5, np.inf])
    try:
        popt, _ = curve_fit(
            lambda tt, A, t0f, amp: theta(tt, A, t0f, amp, t_rise),
            tf, yf, p0=p0, bounds=bounds, maxfev=40000)
    except Exception as exc:                                      # noqa: BLE001
        cf.reason = f"拟合失败：{exc}"
        return cf

    A, t0f, amp = (float(v) for v in popt)
    res = yf - theta(tf, A, t0f, amp, t_rise)
    cf.ok = True
    cf.A = A
    cf.t0 = t0f
    cf.amp = amp
    cf.t_rise = t_rise
    cf.alpha = radius_m ** 2 / (4.0 * A)
    cf.rmse = float(np.sqrt(np.mean(res ** 2)))
    cf.rel_rmse = cf.rmse / max(float(np.max(yf)), 1e-9)
    cf.t_peak_model = peak_time(radius_m, cf.alpha, t0f, t_rise)
    cf.t_peak_dev = (cf.t_peak_model - cf.t_peak_data) / cf.t_peak_data
    return cf


def analyze_thermal(t: np.ndarray, y: np.ndarray,
                    radius_m: float, thickness_m: float,
                    t0: float, laser_power_w: float,
                    absorptivity: float = 1.0,
                    t_rise: float = 0.0,
                    rtol_r: float = 0.05,
                    rtol_abs: float = 0.10,
                    rtol_thick: float = 0.02) -> ThermalResult:
    """由一次实验的 (t, T) 算出 α 与 k。

    参数
    ----
    t, y            相对时间零点的秒数与摄氏温度（原始数据，不做平滑）
    radius_m        测温点到光斑中心的距离
    thickness_m     样品厚度（P 按单位厚度折算，见模块文档）
    t0              激光脉宽 s
    laser_power_w   激光功率 W。**注意**：本实验里激光是连续光被机械遮挡切断，
                    实际落到样品上的功率与"标称 10 W"未必相等，吸收率也不确定。
                    因此 k 的绝对值只在这个前提下有意义。
    absorptivity    样品表面对 1064 nm 的吸收率（0~1）
    t_rise          挡片移开时的通光过渡时间 s（0 = 理想阶跃）。它会压低
                    峰温升（因而压低 k），但几乎不改峰时刻（因而几乎不改 α）。
    rtol_*          相对误差估计，用于给出不确定度
    """
    res = ThermalResult()
    res.radius_m = radius_m
    res.thickness_m = thickness_m
    res.t0_s = t0
    res.laser_power_w = laser_power_w
    res.absorptivity = absorptivity
    res.t_rise_s = t_rise

    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t.size < 500:
        res.reason = f"数据点太少（{t.size}），无法提取温升特征"
        return res
    if radius_m <= 0 or thickness_m <= 0 or t0 <= 0:
        res.reason = ("测温半径、样品厚度、激光脉宽都必须大于 0"
                      "（厚度在实验配置里填）")
        return res

    res.baseline_c = _baseline(t, y)
    d = y - res.baseline_c
    res.t_peak_s, res.dtheta_peak = locate_peak(t, d)

    if res.dtheta_peak <= 0 or res.t_peak_s <= t0:
        res.reason = (f"没有可用的温度峰（峰温升 {res.dtheta_peak:.3f} °C，"
                      f"峰时刻 {res.t_peak_s:.3f} s，脉宽 {t0:g} s）")
        return res

    # 信噪比闸门：峰温升必须**明显**高于噪声，否则算出来的 α 只是把噪声
    # 当成峰去反解。真机上出现过峰温升 0.12 °C、噪声 σ=0.10 °C 的情形，
    # 峰点法给出 α=2.66 mm²/s、曲线法 3.72，两者相差 40%——数字看着很正经，
    # 其实全是噪声。这种情况必须拒绝，而不是给一个"看起来能交差"的结果。
    sigma = _noise_sigma(d)
    res.noise_c = sigma
    snr = res.dtheta_peak / sigma if sigma > 0 else float("inf")
    res.snr = snr
    if snr < MIN_PEAK_SNR:
        res.reason = (
            f"峰值温升只有 {res.dtheta_peak:.3f} °C，是噪声 σ={sigma:.3f} °C 的 "
            f"{snr:.1f} 倍（需要 > {MIN_PEAK_SNR:g} 倍）。这样的峰与噪声起伏"
            f"无法区分，反解出的 α/k 没有意义。请检查激光是否真的打到样品、"
            f"测温点是否对准、以及遮挡是否真的放开了光路。")
        return res

    # ---- α：由峰时刻解析反解 ----
    try:
        res.alpha_m2_s, A = alpha_from_tpeak(radius_m, res.t_peak_s, t0, t_rise)
    except ValueError as exc:
        res.reason = str(exc)
        return res
    res.alpha_mm2_s = res.alpha_m2_s * 1e6
    res.G = peak_gain(A, res.t_peak_s, t0, t_rise)

    # ---- 峰顶平台：α 真正的误差来源 ----
    # 峰顶是平的，locate_peak 给的只是平台里一点。平台越宽，α 越不确定，
    # 而这个不确定度**不可能**通过多采点降低。必须显式算出来告诉用户。
    t_lo, t_hi = peak_plateau(t, d, res.t_peak_s, res.dtheta_peak, sigma)
    res.t_plateau = (t_lo, t_hi)
    if t_hi > t_lo:
        a_lo, _ = alpha_from_tpeak(radius_m, max(t_hi, t0 * 1.01), t0, t_rise)
        a_hi, _ = alpha_from_tpeak(radius_m, max(t_lo, t0 * 1.01), t0, t_rise)
        res.alpha_plateau_err = abs(a_hi - a_lo) / 2.0
    else:
        res.alpha_plateau_err = 0.0

    # 病态区：峰几乎贴在脉宽末尾时，(1−u)·(−ln(1−u)) → 0 而 α 发散。
    # 这时公式会给出一个"算术上正确、物理上无意义"的数（实测见过 929 mm²/s，
    # 比金刚石还高），必须拒绝，而不是让界面显示一个漂亮但假的结论。
    ratio = res.t_peak_s / t0
    if ratio < TPEAK_OVER_T0_MIN:
        res.reason = (
            f"峰时刻 {res.t_peak_s:.3f} s 只比脉宽 {t0:g} s 大 "
            f"{ratio:.2f} 倍（需要 > {TPEAK_OVER_T0_MIN:g} 倍）。此时曲线"
            f"几乎没有扩散信息，α 的反解会发散——算出来的 "
            f"{res.alpha_mm2_s:.1f} mm²/s 没有物理意义。"
            f"请加大测温半径 r，或让样品升温更慢（更厚的样品、更低的功率）。")
        res.alpha_m2_s = 0.0
        res.alpha_mm2_s = 0.0
        return res
    if res.alpha_m2_s > ALPHA_MAX:
        res.reason = (
            f"反解出的 α={res.alpha_mm2_s:.1f} mm²/s 超过已知最高值"
            f"（金刚石约 1200 mm²/s），说明输入参数或曲线不匹配："
            f"请核对测温半径 r={radius_m * 1000:g} mm、脉宽 {t0:g} s、"
            f"以及峰时刻 {res.t_peak_s:.3f} s 是否可信。")
        res.alpha_m2_s = 0.0
        res.alpha_mm2_s = 0.0
        return res

    # ---- k：P 按单位厚度折算 ----
    res.P_w_m = laser_power_w * absorptivity / thickness_m
    res.k_w_mk, _ = k_from_peak(res.P_w_m, res.dtheta_peak, A,
                                res.t_peak_s, t0, t_rise)

    # ---- 不确定度 ----
    res.alpha_err = alpha_uncertainty(
        radius_m, res.t_peak_s, res.alpha_m2_s,
        dr=radius_m * rtol_r, dt=res.t_peak_s * 0.01)
    # 平台分量与传播分量按平方和合成：前者来自"峰顶是平的"，后者来自
    # "r、t 读得准不准"，是两件互不相干的事，不能简单相加。
    res.alpha_err = float(np.hypot(res.alpha_err, res.alpha_plateau_err))
    dP = res.P_w_m * float(np.hypot(rtol_abs, rtol_thick))
    res.k_err = k_uncertainty(
        res.k_w_mk, res.P_w_m, res.dtheta_peak, dP=dP,
        dtheta_err=0.05, alpha=res.alpha_m2_s, dalpha=res.alpha_err)

    # ---- 整条曲线的拟合：判断模型是否真的成立 ----
    res.fit = fit_curve(t, y, radius_m, t0, res.baseline_c, t_rise)
    if res.fit.ok:
        res.fit.k = res.fit.amp * 0.0        # 幅度对应的 k 由 P 决定，见下
        if res.P_w_m > 0:
            res.fit.k = res.P_w_m / (4.0 * np.pi * res.fit.amp)

    res.ok = True
    res.notes = _diagnose(res)
    return res


def _diagnose(res: ThermalResult) -> list[str]:
    """把"该不该信这个数"的判断写成给人看的话。"""
    notes: list[str] = []
    f = res.fit
    if not f.ok:
        notes.append(f"整条曲线拟合未完成：{f.reason}")
        notes.append("α 与 k 仅由峰点给出，未经曲线校验。")
    else:
        notes.append(
            f"曲线拟合：α={f.alpha * 1e6:.3f} mm²/s，"
            f"RMSE={f.rmse:.3f} °C（占峰温升 {f.rel_rmse * 100:.1f}%），"
            f"峰时刻 {f.t_peak_model:.2f} s vs 实测 {f.t_peak_data:.2f} s")
        if f.rel_rmse > FIT_RMSE_WARN:
            notes.append(
                f"⚠ 模型对整条曲线的残差达 {f.rel_rmse * 100:.0f}%，"
                "超过 " f"{FIT_RMSE_WARN * 100:.0f}%：这说明实际传热过程与"
                "「二维无限平面 + 中心点源」的假设有系统性差别"
                "（样品有限大、光斑有尺寸、存在散热与轴向导热）。"
                "此时 α 与 k 只能当作量级估计，不能当作测量值。")
        if abs(f.t_peak_dev) > FIT_TPEAK_WARN:
            # 只说方向，不说"晚"：dev 为负时模型峰比实测**早**，
            # 早期版本把符号和措辞写死成"比实测晚 −1.12 s"，自相矛盾。
            side = "晚" if f.t_peak_model > f.t_peak_data else "早"
            notes.append(
                f"⚠ 模型峰时刻比实测{side} "
                f"{abs(f.t_peak_model - f.t_peak_data):.2f} s"
                f"（{abs(f.t_peak_dev) * 100:.0f}%），说明升温段的形状对不上。")
        d_a = abs(f.alpha - res.alpha_m2_s) / max(res.alpha_m2_s, 1e-12)
        if d_a > 0.15:
            notes.append(
                f"峰点法与曲线法的 α 相差 {d_a * 100:.0f}%"
                "（峰点法只用一个点，曲线法用了整条曲线，两者不一致说明"
                "曲线本身不完全是这个模型的样子）。")
    if res.t_plateau[1] > res.t_plateau[0]:
        rel = res.alpha_plateau_err / max(res.alpha_m2_s, 1e-12)
        notes.append(
            f"峰顶是平的：{res.t_plateau[0]:.2f}…{res.t_plateau[1]:.2f} s 内"
            f"温度都贴着峰值（相差不到 0.5σ），而 α ∝ 1/t_peak，"
            f"所以仅这一项就让 α 有 ±{rel * 100:.0f}% 的不确定度"
            f"（已并入上面给出的 ±{res.alpha_err * 1e6:.2f} mm²/s）。"
            "这个误差不能靠多采数据消除：峰顶太平说明测温半径偏小，"
            "加大 r 能让峰更尖。")
    notes.append(
        f"k 的绝对值依赖 P={res.P_w_m:,.0f} W/m，其中吸收率 "
        f"{res.absorptivity:g}、厚度 {res.thickness_m * 1e3:.2f} mm 是估计值；"
        "这两项错多少，k 就错多少。相对比较（同一样品不同温度）比绝对值可靠。")
    if res.t_rise_s > 0:
        # 把"过渡折算成多少等效降幅"直接说出来：这是本次 k 里已经扣掉的
        # 一部分系统误差，用户需要知道扣了多少、凭什么扣的。
        A_res = res.radius_m ** 2 / (4.0 * max(res.alpha_m2_s, 1e-12))
        g0 = peak_gain(A_res, res.t_peak_s, res.t0_s)
        g1 = peak_gain(A_res, res.t_peak_s, res.t0_s, res.t_rise_s)
        rel = (f"（峰高按 {g1 / g0:.0%} 计，即过渡已压低 "
               f"{(1 - g1 / g0) * 100:.0f}%）") if g0 > 0 else ""
        notes.append(
            f"已按遮挡过渡 {res.t_rise_s * 1e3:.0f} ms 修正模型{rel}。"
            f"过渡占脉宽 {res.t0_s:g} s 的 "
            f"{res.t_rise_s / res.t0_s * 100:.0f}%——这个比例是估计值，"
            "它只影响 k，几乎不影响 α。")
    return notes
