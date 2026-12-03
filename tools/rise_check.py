"""遮挡过渡（t_rise）是否真的端到端生效。

为什么要单独测：``t_rise`` 很容易变成"只写进 JSON、实际没参与计算"的
装饰参数——界面上多一个输入框、导出里多一行，看起来功能齐了，模型却
仍是阶跃。

物理先算清楚（见 tools/shutter_transition_check.py）：
  * 真实挡片开/关对称，能量守恒 → t_rise **不改峰高**；
  * 它只把峰时刻往后推，推的幅度约为 tr/(2·A) 量级：
        r=9.5 mm (A=5.6 s)：50 ms 只推 0.44%（可忽略）
        r=2.0 mm (A=0.25 s)：50 ms 推 8.7%（α 因此偏低 8.7%）
  * α ∝ 1/A 由峰时刻定 → t_rise 通过"峰时刻反解"影响 α；
    k = α·ρ·c_p 与 α 绑定 → t_rise 对 k 的影响与对 α 完全同比例。

所以在 r=9.5 上根本测不出 t_rise 是否生效（差别在小数点后四位）。
本脚本用 r=2 mm：那里影响足够大、方向可预期，能明确指认。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/rise_check.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lfa import theory as th                                        # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


def main() -> int:
    print("=" * 70)
    print("A. 正算与反解是否自洽（带 t_rise 时解析闭式不再成立，走二分）")
    print("=" * 70)
    r, alpha0, t0 = 2.0e-3, 4.0e-6, 0.1
    for tr in (0.0, 0.02, 0.05):
        tp = th.peak_time(r, alpha0, t0, tr)
        back, _ = th.alpha_from_tpeak(r, tp, t0, tr)
        check(abs(back / alpha0 - 1.0) < 1e-4,
              f"t_rise={tr * 1e3:.0f} ms 正算→反解回到原值",
              f"峰 {tp:.4f} s → α={back * 1e6:.4f} mm²/s")

    print()
    print("=" * 70)
    print("B. 能量守恒：对称过渡不该改峰高（本实验工况 r=9.5 mm）")
    print("=" * 70)
    rr = 9.5e-3
    A9 = rr * rr / (4.0 * alpha0)
    tt = np.arange(-0.1, 40.0, 2e-5)
    ref = th.shape(tt, A9, t0)
    pk0 = float(ref.max())
    for tr in (0.01, 0.05, 0.1):
        y = th.shape(tt, A9, t0, tr)
        check(abs(float(y.max()) / pk0 - 1.0) < 2e-3,
              f"t_rise={tr * 1e3:.0f} ms 峰高不变",
              f"{float(y.max()) / pk0:.4f}")

    print()
    print("=" * 70)
    print("C. 端到端：数据真的带 50 ms 过渡，看分析能否还原 α")
    print("=" * 70)
    k, thick, tr_true = 16.0, 1e-3, 0.05
    A0 = r * r / (4.0 * alpha0)
    tp_true = th.peak_time(r, alpha0, t0, tr_true)
    amp = 2.0 / th.peak_gain(A0, tp_true, t0, tr_true)
    laser = amp * 4.0 * np.pi * k * thick

    fs = 8000.0
    t = np.arange(0.0, 6.0, 1.0 / fs)
    y = 26.5 + th.theta(t, A0, t0, amp, tr_true)
    y = y + np.random.default_rng(11).normal(0, 0.02, y.size)

    print(f"  r={r * 1e3:g} mm  α={alpha0 * 1e6:.2f} mm²/s  t₀={t0:g} s  "
          f"生成时加了 {tr_true * 1e3:.0f} ms 过渡")
    print()
    print(f"  {'分析用 t_rise':>14} {'α(mm²/s)':>10} {'α 偏差':>9} {'峰时刻':>9}")
    print("  " + "-" * 46)
    rows = {}
    for tr in (0.0, tr_true):
        res = th.analyze_thermal(t, y, radius_m=r, thickness_m=thick,
                                 t0=t0, density_kg_m3=7900.0,
                                 specific_heat_j_kgk=500.0,
                                 laser_power_w=laser, t_rise=tr)
        if not res.ok:
            check(False, f"t_rise={tr * 1e3:g} ms 分析失败", res.reason)
            return 1
        rows[tr] = res
        print(f"  {tr * 1e3:11.0f} ms {res.alpha_mm2_s:10.3f} "
              f"{res.alpha_m2_s / alpha0 - 1:9.2%} {res.t_peak_s:9.4f}")
    print()

    d0 = rows[0.0].alpha_m2_s / alpha0 - 1.0
    d1 = rows[tr_true].alpha_m2_s / alpha0 - 1.0
    # 忽略过渡 → 峰被后推 → α ∝ 1/t_peak 偏低
    check(d0 < -0.05, "忽略 50 ms 过渡会让 α 明显偏低", f"{d0:+.2%}")
    check(abs(d1) < abs(d0) / 4.0, "带正确 t_rise 后 α 偏差至少小 4 倍",
          f"{d1:+.2%} vs {d0:+.2%}")
    # 剩余 ~2% 来自 locate_peak 的固定 80 ms 平滑窗（峰在 0.33 s 时
    # 那相当于抹掉四分之一），与 t_rise 无关，见文件末尾说明。
    check(abs(d1) < 0.03, "带正确 t_rise 后 α 恢复到 3% 内", f"{d1:+.2%}")
    check(abs(rows[tr_true].t_rise_s - tr_true) < 1e-12,
          "结果里记录了实际使用的 t_rise",
          f"{rows[tr_true].t_rise_s * 1e3:.0f} ms")

    print()
    print("说明：r=2 mm 时峰在 0.33 s，而 locate_peak 固定用 80 ms 平滑窗")
    print("（= 峰时刻的 24%），平滑本身就把峰挪了约 1.4%。这是既有实现")
    print("在小半径下的精度限制，与 t_rise 无关；本实验 r=9.5 mm、峰在 5.7 s，")
    print("80 ms 只占 1.4%，不受影响。")

    print()
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
