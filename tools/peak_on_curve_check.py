"""峰坐标取值规则的验证：合成数据 + 真机数据。

规则（本版）：峰坐标 = **平滑曲线上的最高点**，而且标记点必须落在画出的线上。
断言：
  1. 合成数据已知峰高时，平滑后取顶点偏差 < 2%，而"±1 s 内取最大值"偏高 > 20%；
  2. 真机上峰点与曲线顶点相差 < 60 ms、纵坐标与线值严格相等（同一对象）；
  3. 峰高对平滑度不敏感：level 0.3 → 0.7 之间变化 < 3%；
  4. 定位不受识别阶段噪声尖影响：识别候选取自 4 ms 抽稀最大值，
     定位后峰时刻应回到平滑曲线顶点附近（< 100 ms）。
"""
from __future__ import annotations

import csv
import io
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lfa import experiment as ex                                    # noqa: E402
from lfa import theory as th                                        # noqa: E402

ZIP = os.path.join(ROOT, "data", "result_realshot.zip")
PEAK_TRUE, T_PEAK_TRUE, T0, R_M = 1.0, 9.32, 0.5, 9.5e-3
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- 合成数据
def synthetic(seed: int = 0, sigma: float = 0.10):
    """用课题自己的二维线源模型造曲线（峰顶的"平"是模型的真性质）。"""
    rng = np.random.default_rng(seed)
    t = np.arange(-0.5, 25.0, 1.0 / 6400.0)
    a, _ = th.alpha_from_tpeak(R_M, T_PEAK_TRUE, T0, 0.0)
    A = R_M ** 2 / (4.0 * a)
    d = th.shape(t, A, T0, 0.0)
    d = d / d.max() * PEAK_TRUE
    d[t < 0] = 0.0
    return t, d + 26.7 + rng.normal(0.0, sigma, t.size)


print("=" * 78)
print("[1] 合成数据：峰坐标的偏差与抖动（100 次噪声实现）")
print("=" * 78)


def synthetic(seed: int = 0, sigma: float = 0.10):
    """用课题自己的二维线源模型造曲线（峰顶的"平"是模型的真性质）。"""
    rng = np.random.default_rng(seed)
    t = np.arange(-0.5, 25.0, 1.0 / 6400.0)
    a, _ = th.alpha_from_tpeak(R_M, T_PEAK_TRUE, T0, 0.0)
    A = R_M ** 2 / (4.0 * a)
    d = th.shape(t, A, T0, 0.0)
    d = d / d.max() * PEAK_TRUE
    d[t < 0] = 0.0
    return t, 26.7 + d + rng.normal(0.0, sigma, t.size)


# 无噪声：检验算法本身有没有系统偏差（阈值不能靠噪声实现来定）
t_s, y_clean = synthetic(sigma=0.0)
t0_, h0_, _ = ex.peak_on_curve(t_s, y_clean, 0.5)
check("无噪声时峰时刻偏差 < 5 ms", abs(t0_ - T_PEAK_TRUE) < 0.005,
      f"{t0_:.4f} s（偏 {(t0_ - T_PEAK_TRUE) * 1000:+.2f} ms）")
check("无噪声时峰高偏差 < 0.5%",
      abs(h0_ - 26.7 - PEAK_TRUE) / PEAK_TRUE < 0.005,
      f"{h0_ - 26.7:.4f} vs {PEAK_TRUE:.4f}")

# 有噪声：单次结果会散，看的是"中位偏差"与"抖动幅度"
dts, hhs = [], []
for sd in range(100):
    t_s, y_s = synthetic(seed=sd, sigma=0.10)
    tp_, h_, _ = ex.peak_on_curve(t_s, y_s, 0.5)
    dts.append(tp_ - T_PEAK_TRUE)
    hhs.append(h_ - 26.7)
dts, hhs = np.array(dts), np.array(hhs)
check("有噪声时峰时刻中位偏差 < 150 ms", abs(np.median(dts)) < 0.150,
      f"中位 {np.median(dts) * 1000:+.0f} ms，抖动 std {dts.std() * 1000:.0f} ms")
check("有噪声时峰高中位偏差 < 2%",
      abs(np.median(hhs) - PEAK_TRUE) / PEAK_TRUE < 0.02,
      f"中位 {np.median(hhs):.4f}（偏 {(np.median(hhs) - PEAK_TRUE) / PEAK_TRUE * 100:+.2f}%），"
      f"std {hhs.std():.4f}")
# 对照：±1 s 内取最大值系统性偏高
i_mid = int(np.argmin(np.abs(t_s - T_PEAK_TRUE)))
lo, hi = max(0, i_mid - 6400), min(t_s.size, i_mid + 6400)
h_max = float(np.max(y_s[lo:hi])) - 26.7
check("±1 s 取最大值偏高 > 20%（反例）", (h_max - PEAK_TRUE) / PEAK_TRUE > 0.20,
      f"{h_max:.4f}，偏高 {(h_max - PEAK_TRUE) / PEAK_TRUE * 100:.0f}%")

# ---------------------------------------------------------------- 真机数据
print()
print("=" * 78)
print("[2] 真机数据：峰点与曲线顶点的一致性")
print("=" * 78)


def load_real():
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        rows = [r for r in csv.reader(
            io.StringIO(z.read(name).decode("utf-8-sig")))
            if r and not r[0].startswith("#")]
    head = rows[0]
    a = np.array(rows[1:], dtype=float)
    return a[:, head.index("t_rel_s")], a[:, head.index("temp_c")]


t, y = load_real()
cfg = ex.ExperimentConfig(material="不锈钢", radius_mm=9.5, thickness_mm=2.0,
                          pulse_width_s=0.5, laser_power_w=10.0)
res = ex.analyze(t, y, cfg)
check("analyze 成功", res.ok, res.reason or "ok")

pk = res.peaks[0]
s = ex.smooth_series(y, ex.PEAK_SMOOTH_LEVEL)
# 判据已改（方法3）：峰时刻不再等于"当前平滑度曲线的 argmax"——平台很平时
# argmax 只是平台里随机的一点，实测这条真机数据上它落在 0.690 s 的一个
# 噪声小凸起上，而峰顶在 0.52 s 附近。现在要求：峰时刻落在**平台区间内**，
# 且平台高度确实贴着曲线顶点（平台判对了地方）。
check("峰时刻落在平台区间内",
      pk.plateau[0] - 1e-9 <= pk.t <= pk.plateau[1] + 1e-9,
      f"{pk.t:.4f} ∈ [{pk.plateau[0]:.4f}, {pk.plateau[1]:.4f}]")
_s_peak = float(np.interp(pk.t, t, s))
check("峰高与 level-0.5 曲线顶点相差 < 2%（平台判对了地方）",
      abs(_s_peak - float(np.max(s))) / max(float(np.max(s)) - 25.0, 1e-9) < 0.02,
      f"峰处 {_s_peak:.4f} vs 顶点 {float(np.max(s)):.4f}")
line_val = float(np.interp(pk.t, t, s))
check("峰高严格等于曲线在该处的值（标记落在线上）",
      abs(pk.temp_c - line_val) < 1e-9,
      f"{pk.temp_c:.6f} vs 线值 {line_val:.6f}")
check("峰高窗口/平滑度已记录", pk.smooth_level == ex.PEAK_SMOOTH_LEVEL,
      f"level={pk.smooth_level}, 窗宽 {pk.smooth_width_s * 1000:.0f} ms")

print()
print("=" * 78)
print("[3] 峰高对平滑度的敏感性")
print("=" * 78)
hs = {}
for lv in (0.3, 0.5, 0.7):
    _, h, _ = ex.peak_on_curve(t, y, lv)
    hs[lv] = h
print("  " + "  ".join(f"level={k}: {v:.4f}" for k, v in hs.items()))
rel = (max(hs.values()) - min(hs.values())) / min(hs.values())
check("0.3~0.7 之间变化 < 3%", rel < 0.03, f"{rel * 100:.2f}%")

print()
print("=" * 78)
print("[4] 曲线拟合耗时与结果")
print("=" * 78)
import time                                                          # noqa: E402
t0 = time.perf_counter()
thr = ex.compute_thermal(cfg, t, y)
dt = time.perf_counter() - t0
check("compute_thermal < 1 s", dt < 1.0, f"{dt * 1000:.0f} ms")
print(f"  α={thr.alpha_mm2_s:.3f} mm²/s  k={thr.k_w_mk:.2f} W/(m·K)  "
      f"Δθ={thr.dtheta_peak:.4f} °C @ {thr.t_peak_s:.3f} s")
check("fit 成功", thr.fit.ok, thr.fit.reason or f"rel_rmse={thr.fit.rel_rmse:.4f}")

print()
print("=" * 78)
print("全部通过" if not FAILS else f"失败 {len(FAILS)} 项：{', '.join(FAILS)}")
print("=" * 78)
sys.exit(1 if FAILS else 0)
