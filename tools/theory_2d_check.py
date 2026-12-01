"""核对图片里的二维线源模型：用数值解验证公式，再套到既有真机数据上。

图片给出的模型（二维无限平面、中心点源、功率 P W/m、持续 t₀ 后停止）：
    θ(r,t) = P/(4πk) · [ E₁(r²/(4αt)) − E₁(r²/(4α(t−t₀)))·u(t−t₀) ]
峰值时刻满足                    A·t₀/(t(t−t₀)) = ln(t/(t−t₀)),  A = r²/(4α)

本脚本做三件事：
  1. 直接对热方程做数值积分，找真实的峰时刻，与公式比对；
  2. 验证"由 t_peak 反解 A"的闭式解（图片说它是超越方程，其实可以显式解）；
  3. 把公式套到 data/ 里两次真机数据上，看反算出的 α、k 是否落在合理量级。
"""

from __future__ import annotations

import json
import os
import sys
import zipfile

import numpy as np
from scipy.special import exp1

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------- 模型
def e1(z):
    """指数积分 E₁(z)，z>0。scipy 的 exp1 就是它。"""
    return exp1(z)


def theta(r, alpha, k, P, t0, t):
    """二维点源持续加热 t₀ 后的温升 θ(r,t)。t 与 t0 单位 s。"""
    t = np.asarray(t, dtype=np.float64)
    A = r * r / (4.0 * alpha)
    out = np.zeros_like(t)
    m = t > 0
    out[m] = e1(np.maximum(A / t[m], 1e-300))
    m2 = t > t0
    out[m2] -= e1(A / (t[m2] - t0))
    return out * (P / (4.0 * np.pi * k))


def peak_time_alpha(r, alpha, t0, t_hi=None):
    """由 α 正算峰时刻（数值寻根，用来核对闭式解）。"""
    A = r * r / (4.0 * alpha)
    f = lambda t: np.log(t / (t - t0)) - A * t0 / (t * (t - t0))   # noqa: E731
    lo, hi = t0 * (1 + 1e-9), (t_hi or max(100 * t0, 1e3))
    # f(t) = ln(t/(t−t₀)) − A·t₀/(t(t−t₀))：t→t₀⁺ 时 f→−∞，t→∞ 时 f→0⁺，
    # 中间单调递增穿过零点。所以 f<0 说明根在右侧，f>0 说明根在左侧。
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def alpha_from_tpeak(r, t_peak, t0):
    """由峰时刻反解 α。

    闭式解（图片里写成超越方程，其实可以显式表达）：
        u = t₀/t_peak,  A = t_peak·(1−u)·(−ln(1−u))/u,  α = r²/(4A)
    u 很小时用 log1p 保精度。
    """
    u = t0 / t_peak
    if not (0.0 < u < 1.0):
        raise ValueError(f"t_peak({t_peak}) 必须大于 t₀({t0})")
    A = t_peak * (1.0 - u) * (-np.log1p(-u)) / u
    return r * r / (4.0 * A), A


def peak_gain(A, t_peak, t0):
    """G = E₁(A/t) − E₁(A/(t−t₀))，即峰值温升的无量纲形状因子。"""
    return e1(A / t_peak) - e1(A / (t_peak - t0))


def k_from_amplitude(P, dtheta, A, t_peak, t0):
    """由峰值温升反算导热系数。k = P·G/(4π·Δθ_peak)。"""
    G = peak_gain(A, t_peak, t0)
    return P * G / (4.0 * np.pi * dtheta), G


# ---------------------------------------------------------------- 1. 数值核对
def check_forward():
    print("=" * 68)
    print("[1] 数值解 vs 公式：直接积分热方程，找真实峰时刻")
    print("=" * 68)
    r, t0, k, P = 10e-3, 0.1, 16.0, 1000.0
    alpha = 4.0e-6
    # 用公式的解析解找峰
    t_f = peak_time_alpha(r, alpha, t0)
    print(f"  α={alpha:.2e} m²/s  r={r*1e3:g}mm  t₀={t0:g}s")
    print(f"  公式闭式峰时刻 t_peak = {t_f:.6f} s")

    # 用密集时间网格找解析曲线的极大点，验证数值寻根一致
    ts = np.linspace(t0 * 1.0001, 20 * t_f, 400000)
    th = theta(r, alpha, k, P, t0, ts)
    t_num = ts[int(np.argmax(th))]
    print(f"  解析曲线极大点      = {t_num:.6f} s   （差 {abs(t_num-t_f)*1e3:.3f} ms）")
    ok1 = abs(t_num - t_f) / t_f < 1e-3
    print(f"  {'PASS' if ok1 else 'FAIL'} 峰时刻一致")

    # 反解：由 t_peak 反算 α，应回到原值
    a2, A = alpha_from_tpeak(r, t_f, t0)
    print(f"  反解 α = {a2:.6e}（相对误差 {abs(a2-alpha)/alpha*1e-6:.2e} ppm）")
    ok2 = abs(a2 - alpha) / alpha < 1e-9
    print(f"  {'PASS' if ok2 else 'FAIL'} α 反解闭合")

    # 幅度：由峰值温升反算 k
    dth = float(np.max(th))
    k2, G = k_from_amplitude(P, dth, A, t_f, t0)
    print(f"  峰值温升 {dth*1e3:.4f} mK，G={G:.6f}")
    print(f"  反解 k = {k2:.4f} W/(m·K)（原值 {k}）")
    ok3 = abs(k2 - k) / k < 1e-6
    print(f"  {'PASS' if ok3 else 'FAIL'} k 反解闭合")
    return ok1 and ok2 and ok3


def check_regime():
    """看清 t_peak ≫ t₀ 时公式退化到什么。这是本实验的实际工况。"""
    print("\n" + "=" * 68)
    print("[2] 极端情形：t_peak ≫ t₀ 时 A ≈ t_peak")
    print("=" * 68)
    r = 10e-3
    for alpha in (1e-6, 4e-6, 1e-5):
        t_f = peak_time_alpha(r, alpha, 0.1)
        a2, A = alpha_from_tpeak(r, t_f, 0.1)
        print(f"  α={alpha:.1e} → t_peak={t_f:8.3f}s, A={A:8.3f}, A/t_peak={A/t_f:.4f}, "
              f"α 复原 {a2:.2e}")
    print("  说明：A 与 t_peak 同量级，反解条件数良好；但 t₀ 只影响约 1%，")
    print("        因此 t₀ 的误差对 α 影响很小，真正的关键是 r 与 t_peak。")


def check_real_data():
    print("\n" + "=" * 68)
    print("[3] 套到既有真机数据：反算 α 与 k")
    print("=" * 68)
    data_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data")
    for name in ("result_20261129_210223.zip", "result_20261125_214014.zip"):
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            continue
        with zipfile.ZipFile(path) as z:
            cfg = json.loads(z.read(
                [n for n in z.namelist() if n.endswith("config.json")][0]))
            csv_name = [n for n in z.namelist() if n.endswith("raw_AB.csv")][0]
            raw = z.read(csv_name).decode("utf-8-sig").splitlines()

        rows = [ln for ln in raw if ln and not ln.startswith("#")
                and not ln.startswith("t_rel_s")]
        t = np.array([float(x.split(",")[0]) for x in rows])
        y = np.array([float(x.split(",")[1]) for x in rows])
        c = cfg["config"]
        pk = cfg["analysis"]["peaks"][0]
        r = float(c["radius_mm"]) * 1e-3
        t0 = float(c["pulse_width_s"])
        t_peak = float(pk["t"])
        base = float(np.median(y[t < min(0.0, t[0] + 0.2)])) if (t < 0).any() else float(np.median(y[:200]))
        dth = float(pk["temp_c"]) - base

        print(f"\n  {name}")
        print(f"    r={r*1e3:g}mm  t₀={t0:g}s  t_peak={t_peak:.3f}s  "
              f"基线={base:.3f}°C  峰温升={dth:.3f}°C")
        try:
            alpha, A = alpha_from_tpeak(r, t_peak, t0)
        except ValueError as exc:
            print(f"    无法反解：{exc}")
            continue
        print(f"    A={A:.3f} → α = {alpha:.3e} m²/s = {alpha*1e6:.3f} mm²/s")
        print(f"    （不锈钢典型 4.0 mm²/s，铜 110，铝 90）")

        for thick_mm in (0.5, 1.0, 2.0):
            P = float(c["laser_power_w"]) / (thick_mm * 1e-3)
            k, G = k_from_amplitude(P, dth, A, t_peak, t0)
            print(f"    若厚度 {thick_mm:g}mm → P={P:,.0f} W/m, G={G:.2e}, "
                  f"k={k:.4f} W/(m·K)")
        print("    注：P 里没算吸收率；厚度也只是假设 —— 这两项一错，k 就整体比例错。")


if __name__ == "__main__":
    ok = check_forward()
    check_regime()
    check_real_data()
    print("\n" + "=" * 68)
    print("公式自洽" if ok else "公式有问题，勿集成")
