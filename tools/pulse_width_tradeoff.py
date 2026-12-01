"""延长脉宽能换来多少温升、代价是什么。

用户提出：功率可能没到 10 W，所以延长照射时间可以摆脱噪声。
但延长是有边界的——二维线源在无限平面上"温度按 ln t 增长"，真实样品
有限大，久了就会饱和，模型本身也失效。所以要把账算清楚再定脉宽。

这个脚本对给定 r、α、k 扫一遍脉宽，打印：
  * 峰时刻 t_peak 与 t_peak/t₀（< 1.5 就是病态区，必须拒绝）
  * 形状因子 G 与峰温升 Δθ_peak（正比于信噪比）
  * 峰时刻在实验窗口里的位置（太靠后就采不到完整衰减段）
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lfa import theory as th      # noqa: E402

R_MM = 9.5
ALPHA = 4.0e-6            # 不锈钢典型值
K = 16.0                   # W/(m·K)
P_W = 10.0                 # 标称激光功率
THICK = 1.0e-3

print(f"r={R_MM} mm  α={ALPHA * 1e6:.1f} mm²/s  k={K:g}  P={P_W:g} W  "
      f"厚度={THICK * 1e3:g} mm")
print(f"A = r²/(4α) = {R_MM ** 2 * 1e-6 / (4 * ALPHA):.3f} s"
      "   ← 扩散的特征时间，脉宽超过它就谈不上「脉冲」了")
print()
print(f"{'t₀(s)':>6} {'t_peak(s)':>10} {'t_peak/t₀':>10} "
      f"{'G':>9} {'Δθ_peak(°C)':>12} {'相对0.1s':>9}")
print("-" * 62)

P_thick = P_W / THICK
base = None
for t0 in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0):
    try:
        tp = th.peak_time(R_MM * 1e-3, ALPHA, t0)
        A = R_MM ** 2 * 1e-6 / (4 * ALPHA)
        G = th.peak_gain(A, tp, t0)
        dth = P_thick * G / (4 * np.pi * K)
    except Exception as exc:                                   # noqa: BLE001
        print(f"{t0:6.2f}  失败 {exc}")
        continue
    if base is None:
        base = dth
    ratio = tp / t0
    flag = ""
    if ratio < th.TPEAK_OVER_T0_MIN:
        flag = "  ← 病态区，会被拒绝"
    print(f"{t0:6.2f} {tp:10.3f} {ratio:10.1f} {G:9.5f} {dth:12.4f} "
          f"{dth / base:8.2f}×{flag}")

print()
print("读法：")
print("  · Δθ_peak 与信噪比成正比——想从 0.16 °C 提到 1 °C，需要约 6 倍；")
print("  · t_peak 对 t₀ 其实不敏感（扩散时间 A 由 r 和 α 定），所以延长脉宽")
print("    几乎不改变峰的位置，只是把峰抬高；")
print("  · 但 t₀ 越接近 A，'脉冲'就越像'持续加热'，二维无限平面假设越勉强。")
print()
print("若功率只有 5 W（用户怀疑），上表所有 Δθ 减半。")
