"""lfa/theory.py 的单元测试 + 合成数据端到端校验。

分两部分：
  A. 合成数据（已知 α、k）→ 看能不能算回来。这是唯一能验证"公式用对了"的方式；
  B. 真实数据（data/ 里的两次实测）→ 只做量级与诊断信息的合理性检查。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/theory_check.py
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


def synth(r, alpha, k, P, t0, dur=12.0, fs=6500.0, noise=0.0, seed=5):
    """按模型生成一条理想曲线（含少量噪声）。"""
    t = np.arange(0.0, dur, 1.0 / fs)
    t = t[t > t0 * 1.5]              # 只取加热结束之后，模拟只看衰减段
    amp = P / (4.0 * np.pi * k)
    y = 25.0 + th.theta(t, r * r / (4 * alpha), t0, amp)
    if noise:
        y = y + np.random.default_rng(seed).normal(0, noise, y.size)
    return t, y


def main() -> int:
    print("=" * 68)
    print("A. 合成数据：已知 α、k，看能不能算回来")
    print("=" * 68)

    # P 取 40000 W/m（不是最初的 2000）：二维线源模型的峰值温升与 P 成正比，
    # P=2000 时峰温升只有 0.059 °C，低于 MIN_PEAK_RISE_C（0.10 °C）的绝对下限，
    # 会被闸门正确地拒绝——那是"信号太弱"，不是代码有问题。合成数据要检验的是
    # 算法，所以必须给足信号，与下面 P_noisy 的处理一致。
    r, alpha, k, P, t0 = 10e-3, 4.0e-6, 16.0, 40000.0, 0.1
    t, y = synth(r, alpha, k, P, t0)
    print(f"  真值：r={r*1e3:g}mm α={alpha*1e6:.2f} mm²/s k={k:g} W/(m·K) "
          f"P={P:g} W/m t₀={t0:g}s")
    print(f"  合成曲线 {t.size} 点，{t[0]:.2f}…{t[-1]:.2f} s")

    # 主路径：analyze_thermal 需要 thickness 与 laser_power 来还原 P
    thick = 2e-3
    laser = P * thick            # 令 P = laser/thick
    res = th.analyze_thermal(t, y, radius_m=r, thickness_m=thick,
                             t0=t0, laser_power_w=laser)
    check(res.ok, "分析成功", res.reason)
    check(abs(res.alpha_m2_s - alpha) / alpha < 0.01,
          "α 复原（误差 <1%）",
          f"{res.alpha_mm2_s:.4f} vs {alpha*1e6:.4f} mm²/s")
    check(abs(res.k_w_mk - k) / k < 0.02,
          "k 复原（误差 <2%）", f"{res.k_w_mk:.4f} vs {k:.4f}")
    check(res.fit.ok, "曲线拟合完成", res.fit.reason)
    check(res.fit.good, "吻合度判据通过（合成数据本应通过）",
          f"rel_rmse={res.fit.rel_rmse * 100:.2f}% "
          f"t_peak_dev={res.fit.t_peak_dev * 100:.1f}%")
    check(abs(res.fit.alpha - alpha) / alpha < 0.02,
          "曲线法 α 也复原",
          f"{res.fit.alpha*1e6:.4f} mm²/s")

    print("\n  加噪声（σ=0.05 °C；改用与真机相当的信噪比）")
    # 关键：上一版这里直接沿用 P=2000，峰值温升只有 0.06 °C，而噪声 0.05 °C，
    # 信噪比约 1 —— 这种数据任何方法都算不准，不能用来检验代码。
    # 真机是 1~1.6 °C 的峰配 0.05 °C 噪声，这里按同样信噪比构造。
    P_noisy = 40000.0                       # 峰值温升 ≈ 1.2 °C
    t2, y2 = synth(r, alpha, k, P_noisy, t0, noise=0.05)
    res2 = th.analyze_thermal(t2, y2, r, thick, t0, P_noisy * thick)
    check(res2.ok and abs(res2.alpha_m2_s - alpha) / alpha < 0.05,
          "带噪 α 误差 <5%",
          f"{res2.alpha_mm2_s:.3f} mm²/s（峰温升 {res2.dtheta_peak:.2f} °C）")

    print("\n  微峰（信噪比约 1）：必须拒绝，不能拿噪声反解出漂亮的 α")
    # 这里必须用**弱**信号：P=2000 W/m 时峰温升约 0.059 °C，配 σ=0.05 的
    # 噪声，SNR≈1.2，两条闸门都该拒绝。不能沿用上面的 P（已提到 40000）。
    P_weak = 2000.0
    t3, y3 = synth(r, alpha, k, P_weak, t0, noise=0.05)
    res3 = th.analyze_thermal(t3, y3, r, thick, t0, P_weak * thick)
    check(not res3.ok, "拒绝计算", res3.reason[:56])
    check(res3.alpha_m2_s == 0.0 and res3.k_w_mk == 0.0,
          "拒绝时不留下假的 α/k",
          f"α={res3.alpha_m2_s}, k={res3.k_w_mk}")
    check(res3.snr < th.MIN_PEAK_SNR, "记录的 SNR 低于门槛",
          f"SNR={res3.snr:.2f} < {th.MIN_PEAK_SNR:g}")

    print("\n  边界：峰时刻早于脉宽、厚度为零")
    bad = th.analyze_thermal(t, y, r, 0.0, t0, laser)
    check(not bad.ok, "厚度为 0 时拒绝计算", bad.reason[:40])
    bad2 = th.analyze_thermal(t, y, r, thick, t0, 0.0)
    check(bad2.ok, "激光功率为 0 仍能给出 α（k 为 0）",
          f"α={bad2.alpha_mm2_s:.3f}")
    check(bad2.k_w_mk == 0.0, "k 为 0 而不是 nan/inf", str(bad2.k_w_mk))

    print("\n  病态区：峰几乎贴着脉宽末尾时，α 反解必须被拒绝"
          "（但 k 仍要给出）")
    # 极快的升温（峰在脉宽结束附近）→ (1−u)(−ln(1−u))→0 → α 发散。
    # 实测里见过 929 mm²/s 这种比金刚石还高的数，必须判为不可用。
    fast = np.full(40000, 25.0)
    tp = np.arange(fast.size) / 6500.0
    fast += 2.0 * np.minimum(1.0, tp / 0.105) * np.exp(-tp / 0.3)
    bad3 = th.analyze_thermal(tp, fast, r, thick, t0, 2000.0)
    # 语义变更（2026-12-02）：以前整条结果判失败，现在只废掉 α、k 照常给出——
    # k 只依赖峰值温升与形状因子，不依赖 α 的数值。
    check(bad3.ok, "整体仍给出结果（不再整体拒绝）", bad3.reason[:48])
    check(not bad3.alpha_ok, "α 被标记为不可用")
    check(bad3.alpha_mm2_s == 0.0, "不留下假的 α 值", str(bad3.alpha_mm2_s))
    check(np.isfinite(bad3.k_w_mk) and bad3.k_w_mk > 0,
          "k 仍被算出", f"k={bad3.k_w_mk:.2f}")
    check(not bad3.trusted, "trusted=False（不显示为可信）")

    print("\n" + "=" * 68)
    print("B. 真实数据：量级与诊断信息")
    print("=" * 68)
    for name in ("result_20261125_214014.zip", "result_20261129_210223.zip"):
        path = os.path.join(ROOT, "data", name)
        if not os.path.exists(path):
            continue
        import json
        import zipfile

        with zipfile.ZipFile(path) as z:
            cfg = json.loads(z.read(
                [n for n in z.namelist() if n.endswith("config.json")][0]))["config"]
            rows = z.read([n for n in z.namelist()
                           if n.endswith("raw_AB.csv")][0]).decode(
                               "utf-8-sig").splitlines()
        rows = [x for x in rows if x and not x.startswith("#")
                and not x.startswith("t_rel_s")]
        tt = np.array([float(x.split(",")[0]) for x in rows])
        yy = np.array([float(x.split(",")[1]) for x in rows])

        res = th.analyze_thermal(
            tt, yy, radius_m=float(cfg["radius_mm"]) * 1e-3,
            thickness_m=1.0e-3, t0=float(cfg["pulse_width_s"]),
            laser_power_w=float(cfg["laser_power_w"]))
        print(f"\n  {name}")
        check(res.ok, "分析成功", res.reason)
        print(f"    α = {res.alpha_mm2_s:.3f} mm²/s "
              f"± {res.alpha_err*1e6:.3f}，峰时刻 {res.t_peak_s:.2f} s")
        check(0.1 < res.alpha_mm2_s < 200.0, "α 落在固体材料的量级内",
              f"{res.alpha_mm2_s:.2f} mm²/s")
        print(f"    k = {res.k_w_mk:.3f} ± {res.k_err:.3f} W/(m·K)"
              f"（P={res.P_w_m:,.0f} W/m）")
        print("    诊断：")
        for n in res.notes:
            print("      - " + n)
        check(any("模型" in n or "拟合" in n for n in res.notes),
              "给出了模型-曲线一致性诊断")

    print("\n" + "=" * 68)
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
