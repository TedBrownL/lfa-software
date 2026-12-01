"""分析本次真机数据（500 ms 脉宽）：峰为什么在 9.3 s，而模型说应该在 8.2 s。

真机结果：α(峰点法)=2.49 mm²/s、实测峰 9.32 s；曲线拟合 α=2.85、模型峰 8.21 s。
两者差 12%。问题在于：到底该信哪一个？这里把曲线按不同时间段分别看，
判断"峰被推到 9.3 s"是真实的物理（散热/有限尺寸）还是拟合把尾巴拉偏了。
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

from lfa import theory as th                                        # noqa: E402

ZIP = os.path.join(ROOT, "data", "result_realshot.zip")


def load():
    with zipfile.ZipFile(ZIP) as z:
        name = [n for n in z.namelist() if n.endswith("raw_AB.csv")][0]
        text = z.read(name).decode("utf-8-sig")
    r = csv.reader(io.StringIO(text))
    rows = [row for row in r if row and not row[0].startswith("#")]
    hdr = rows[0]
    i_t = hdr.index("t_rel_s")
    i_T = hdr.index("temp_c")
    t, y = [], []
    for row in rows[1:]:
        try:
            t.append(float(row[i_t]))
            y.append(float(row[i_T]))
        except (ValueError, IndexError):
            continue
    return hdr, np.array(t), np.array(y)


def main() -> int:
    hdr, t, y = load()
    print(f"列：{hdr}")
    print(f"{t.size:,} 点  {t[0]:+.3f} … {t[-1]:+.3f} s  "
          f"{(t.size - 1) / (t[-1] - t[0]):,.0f} Hz")

    pre = t < 0
    base = float(np.median(y[pre])) if pre.sum() > 30 else float(np.median(y[:500]))
    d = y - base
    print(f"基线 {base:.3f} °C   ΔT 范围 {d.min():+.3f} … {d.max():+.3f} °C")

    # 每 0.5 s 的中位数：看峰的形状与尾部是否还在涨
    print()
    print("  t(s)    中位ΔT    均值ΔT   该段σ")
    step = 0.5
    for lo in np.arange(0.0, min(t[-1], 20.0), step):
        m = (t >= lo) & (t < lo + step)
        if m.sum() < 10:
            continue
        print(f"  {lo:5.1f}  {np.median(d[m]):+9.4f}  {np.mean(d[m]):+9.4f}  "
              f"{np.std(d[m]):7.4f}")

    tpk, dpk = th.locate_peak(t, d)
    print()
    print(f"locate_peak：峰 {dpk:+.4f} °C @ {tpk:.3f} s")

    sigma = th._noise_sigma(d)
    print(f"噪声 σ={sigma:.4f} °C   SNR={dpk / sigma:.2f}")

    # 分区间拟合：只看前 8 s / 前 12 s / 全程，看 α 会不会被尾巴带跑
    print()
    print("  拟合区间            α(mm²/s)   t_peak模型  残差%")
    for tmax in (6.0, 8.0, 10.0, 12.0, 16.0, float(t[-1])):
        m = (t > 0.2) & (t <= tmax)
        if m.sum() < 300:
            continue
        cf = th.fit_curve(t[m], y[m], 9.5e-3, 0.5, base)
        if not cf.ok:
            print(f"  0–{tmax:4.1f} s          失败：{cf.reason}")
            continue
        print(f"  0–{tmax:4.1f} s        {cf.alpha * 1e6:9.3f}  "
              f"{cf.t_peak_model:9.3f}  {cf.rel_rmse * 100:5.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
