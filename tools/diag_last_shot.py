"""诊断上一次真机数据：0.16 °C 的抬升是不是真的、升温沿有多宽。

不猜，只看数：
1. 分段中位数（每 0.5 s 一段）——看是否真有缓慢抬升，还是只有噪声在漂；
2. 用「已知形状」做匹配：把模型波形和实测做最小二乘，看幅度与误差；
3. 升温沿的宽度：从噪声里找"从基线抬起来"的第一个时刻，以及抬升到一半
   用了多久——这就是机械遮挡过渡时间在数据上的投影。

用法::

    python -X utf8 tools/diag_last_shot.py [zip路径]
"""

from __future__ import annotations

import csv
import glob
import io
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lfa import experiment as ex                       # noqa: E402
from lfa import theory as th                           # noqa: E402


def load(path: str):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("raw_AB.csv"))
        text = z.read(name).decode("utf-8-sig")
        cn = next(n for n in z.namelist() if n.endswith("config.json"))
        cfg = json.loads(z.read(cn).decode("utf-8"))["config"]
    rows = [ln for ln in text.splitlines()
            if ln and not ln.startswith("#") and not ln.startswith("t_rel_s")]
    t = np.empty(len(rows))
    y = np.empty(len(rows))
    for i, r in enumerate(csv.reader(io.StringIO("\n".join(rows)))):
        t[i] = float(r[0])
        y[i] = float(r[1])
    return t, y, cfg


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path is None:
        cand = sorted(glob.glob(os.path.join(root, "data", "result_*.zip")))
        path = cand[-1]
    print(f"数据：{os.path.basename(path)}")
    t, y, cfg = load(path)
    r = float(cfg.get("radius_mm", 10.0)) * 1e-3
    t0 = float(cfg.get("pulse_width_s", 0.1))
    fs = (len(t) - 1) / (t[-1] - t[0])
    print(f"  {len(t):,} 点  {t[0]:.3f}…{t[-1]:.3f} s  {fs:,.0f} Hz  "
          f"r={r * 1e3:g} mm  t₀={t0:g} s")

    # ---------- 1. 分段中位数：看趋势而不是逐点 ----------
    print("\n[1] 每 0.5 s 的温度中位数（°C）与段内标准差")
    binw = 0.5
    edges = np.arange(t[0], t[-1] + binw, binw)
    med, sd = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        if m.sum() < 50:
            med.append(np.nan)
            sd.append(np.nan)
            continue
        med.append(float(np.median(y[m])))
        sd.append(float(np.std(y[m])))
    med = np.array(med)
    sd = np.array(sd)
    base = float(np.median(y[t < 0])) if (t < 0).sum() > 100 else med[0]
    for a, m_, s_ in zip(edges[:-1], med, sd):
        if np.isnan(m_):
            continue
        lift = m_ - base
        bar = "#" * max(0, int(round(lift / 0.02)))
        print(f"   t={a:7.2f}s  T={m_:8.3f}  Δ={lift:+7.3f}  σ={s_:.3f}  {bar}")
    print(f"  基线（零点前中位数）= {base:.3f} °C")

    # ---------- 2. 匹配滤波：已知形状下能测到多小的幅度 ----------
    print("\n[2] 用模型波形做最小二乘（幅度自由），看幅度与它的误差")
    # 在 α 的合理范围里扫一遍，看哪个 α 给出最好的拟合——这本身也是 α 的估计
    best = None
    for a_try in np.geomspace(0.5e-6, 1e-3, 120):
        A = r * r / (4 * a_try)
        sh = th.shape(t, A, t0)
        # 只拟合 t>0 的部分，避免零点前的 0 段把斜率压平
        m = t > max(0.02, 3 * t0)
        if m.sum() < 500:
            continue
        X = sh[m]
        denom = float(X @ X)
        if denom <= 0:
            continue
        amp = float(X @ (y[m] - base)) / denom
        res = (y[m] - base) - amp * X
        rmse = float(np.sqrt(np.mean(res ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, a_try, amp)
    if best is None:
        print("  无法拟合")
    else:
        rmse, a_best, amp = best
        sig = th._noise_sigma(y - base)
        peak = amp * th.peak_gain(r * r / (4 * a_best),
                                  th.peak_time(r, a_best, t0), t0)
        print(f"  最佳 α={a_best * 1e6:.3f} mm²/s  幅度 amp={amp:.4f}"
              f"  → 峰温升 {peak:.4f} °C")
        print(f"  残差 RMSE={rmse:.4f} °C（噪声 σ={sig:.4f}）")
        # 注意：不能拿"幅度参数 / 它的形式误差"当信噪比——那样会算出 183
        # 这种离谱值，因为模板很长、点数把它撑大了。真正该问的是
        # **峰温升**够不够高，所以用峰温升 / 单点噪声。
        print(f"  信噪比 = 峰温升/σ = {peak / max(sig, 1e-12):.2f}")
        if rmse >= sig:
            print("  ⚠ 残差并未小于噪声：模型没有解释掉任何东西，"
                  "这条拟合结果不可用。")

    # ---------- 3. 升温沿宽度 ----------
    print("\n[3] 从数据里量'抬升用了多久'")
    # 用较长的滑动平均把噪声压到 0.01 °C 以下
    w = max(5, int(fs * 0.25))          # 250 ms
    sm = ex.boxcar(y, w)
    post = t > 0
    if post.sum() < 1000:
        print("  零点后数据太少")
        return 0
    sm_post = sm[post]
    t_post = t[post]
    lo = float(np.percentile(sm_post, 5))
    hi = float(np.percentile(sm_post, 99))
    span = hi - lo
    print(f"  零点后：p5={lo:.3f}  p99={hi:.3f}  跨度={span:.4f} °C"
          f"（250 ms 平滑后）")
    if span < 3 * th._noise_sigma(sm_post):
        print("  → 平滑后的跨度仍在噪声量级，没有可辨识的升温沿。")
        print("    这意味着：要么光没打到样品，要么温升远小于本底漂移。")
    else:
        lv = lo + 0.1 * span
        hv = lo + 0.9 * span
        i_lv = int(np.argmax(sm_post >= lv))
        i_hv = int(np.argmax(sm_post >= hv))
        print(f"  10% 处 t={t_post[i_lv]:.3f} s，90% 处 t={t_post[i_hv]:.3f} s"
              f"  → 上升沿 {t_post[i_hv] - t_post[i_lv]:.3f} s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
