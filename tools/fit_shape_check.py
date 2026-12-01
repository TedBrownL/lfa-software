"""看既有真机数据与二维线源模型的整体吻合度。

峰值点能对上不代表模型对——要看整条曲线。这里画出（文本形式）
归一化后的实测曲线与模型预测，并给出拟合残差。
"""

from __future__ import annotations

import json
import os
import sys
import zipfile

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import exp1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def model(t, amp, A, t0):
    """归一化模型：amp × [E₁(A/t) − E₁(A/(t−t₀))]，返回温升。"""
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros_like(t)
    m = t > 0
    out[m] = exp1(np.maximum(A / t[m], 1e-300))
    m2 = t > t0
    out[m2] -= exp1(A / (t[m2] - t0))
    return amp * out


def load(name):
    path = os.path.join(ROOT, "data", name)
    with zipfile.ZipFile(path) as z:
        cfg = json.loads(z.read(
            [n for n in z.namelist() if n.endswith("config.json")][0]))
        rows = z.read([n for n in z.namelist()
                       if n.endswith("raw_AB.csv")][0]).decode("utf-8-sig").splitlines()
    rows = [ln for ln in rows if ln and not ln.startswith("#")
            and not ln.startswith("t_rel_s")]
    t = np.array([float(x.split(",")[0]) for x in rows])
    y = np.array([float(x.split(",")[1]) for x in rows])
    return t, y, cfg


def show(name):
    t, y, cfg = load(name)
    c = cfg["config"]
    t0 = float(c["pulse_width_s"])
    r = float(c["radius_mm"]) * 1e-3
    print("=" * 70)
    print(name)
    print(f"  t₀={t0:g}s  r={r*1e3:g}mm  点数={t.size}  时长={t[-1]-t[0]:.2f}s")

    # 基线：零点前 0.3 s（若有）或首 0.3 s
    pre = t < 0
    base = float(np.median(y[pre])) if pre.sum() > 50 else float(np.median(y[t < t[0] + 0.3]))
    d = y - base
    print(f"  基线 {base:.3f}°C, 温升范围 {d.min():+.2f} … {d.max():+.2f} °C")

    # 只看 t>0.02 且温升还大于 5% 峰值的区间
    ok = (t > max(0.02, t0 * 0.2)) & (d > 0.05 * d.max())
    tf, yf = t[ok], d[ok]
    print(f"  拟合用点数 {tf.size}（{tf[0]:.3f}…{tf[-1]:.3f} s）")

    try:
        p0 = [d.max() * 1.5, 5.0, t0]
        popt, _ = curve_fit(model, tf, yf, p0=p0,
                            bounds=([0, 1e-3, t0 * 0.5], [np.inf, 2e3, t0 * 1.5]),
                            maxfev=20000)
        amp, A, t0f = popt
        res = yf - model(tf, *popt)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        alpha = r * r / (4 * A)
        print(f"  拟合: A={A:.3f}  α={alpha*1e6:.3f} mm²/s  t₀={t0f:.4f}s  "
              f"幅度={amp:.3f}°C")
        print(f"  RMSE={rmse:.4f}°C  峰温升={d.max():.3f}°C  "
              f"相对残差={rmse/d.max()*100:.1f}%")
        # 峰时刻
        ts = np.linspace(t0f * 1.001, tf[-1], 20000)
        tp = ts[np.argmax(model(ts, *popt))]
        print(f"  模型峰时刻 {tp:.3f}s（实测 {t[np.argmax(d)]:.3f}s）")
    except Exception as exc:                                    # noqa: BLE001
        print(f"  拟合失败: {exc}")


def show_shape():
    """把实测与模型各自归一化后放到同一把尺子上比。"""
    t, y, cfg = load("result_20261125_214014.zip")
    t0 = float(cfg["config"]["pulse_width_s"])
    base = float(np.median(y[t < t[0] + 0.3]))
    d = y - base
    pk = int(np.argmax(d))
    tp, yp = t[pk], d[pk]
    print("\n" + "=" * 70)
    print("归一化曲线对比（τ=t/t_peak，θ=ΔT/ΔT_peak）")
    print("=" * 70)
    print(f"  {'τ':>6} {'实测θ':>9} {'模型θ':>9}")
    A = 5.995          # 上一轮由 t_peak 反解的值
    for tau in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
        tt = tau * tp
        i = int(np.searchsorted(t, tt))
        i = min(i, t.size - 1)
        obs = d[i] / yp
        mod = float(model(np.array([tt]), 1.0, A, t0)[0])
        mod_peak = float(model(np.array([tp]), 1.0, A, t0)[0])
        print(f"  {tau:6.2f} {obs:9.3f} {mod/mod_peak:9.3f}")


if __name__ == "__main__":
    for n in ("result_20261125_214014.zip", "result_20261129_210223.zip"):
        if os.path.exists(os.path.join(ROOT, "data", n)):
            show(n)
    show_shape()
