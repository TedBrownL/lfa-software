"""多脉冲 = 重复单脉冲：分段、回温判稳、平均、导出。

为什么要单独测：多脉冲的语义在 2026-12 整体改过——从「固件连发 n 炮、
间隔固定」改成「软件逐炮发、判稳后再发下一炮」。旧路径的每一处假设都要
重新验一遍，尤其是：

  * 每个单脉冲是否真的用自己的零点重新定基准（而不是共用第一个零点）；
  * 回温判据是否真的"两条同时成立"，只看一条都会出错；
  * 平均单峰是否按**零点**对齐（按峰对齐会抹掉峰时刻的散布 → α 失真）；
  * 导出的页面数、文件名、CSV 行数是否与页面一一对应。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/multipulse_check.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lfa import experiment as ex          # noqa: E402
from lfa import multipulse as mp          # noqa: E402
from lfa import theory as th              # noqa: E402
from lfa.experiment import ExperimentConfig   # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


# --------------------------------------------------------------------------
# 合成一段 2 脉冲数据：两炮各有一个升温峰，中间是回温段
# --------------------------------------------------------------------------
ALPHA = 40.0e-6       # m²/s（铝量级）
R = 9.5e-3
T0 = 0.1
RHO, CP = 2700.0, 900.0


def synth_pulse(tt: np.ndarray, t_zero: float, peak_c: float = 1.4) -> np.ndarray:
    """在 tt 上叠加一次脉冲响应（以 t_zero 为脉冲起点）。

    幅度由目标峰值反推：``θ = amp·shape``，峰值 = ``amp·G``，
    所以 ``amp = peak_c / G``。直接给 amp 会让峰值随 α、r 变化，
    合成数据的"温升够不够判据"就变成了碰运气（实测给 amp=1.4 时
    峰值只有 0.09 °C，被温升闸门判成噪声）。
    """
    u = tt - t_zero
    a = R * R / (4.0 * ALPHA)
    tp = th.peak_time(R, ALPHA, T0)
    g = th.peak_gain(a, tp, T0)
    amp = peak_c / g if g > 0 else peak_c
    y = np.zeros_like(tt)
    m = u > 0
    if m.any():
        y[m] = th.theta(u[m], a, T0, amp)
    return y


def build_data(n_pulses: int = 2, gap_s: float = 8.0,
               fs: float = 1000.0):
    """造一段 n 炮的完整记录，零点放在 t = 0, gap, 2gap …"""
    zeros = [i * gap_s for i in range(n_pulses)]
    t_end = zeros[-1] + 4.0
    t = np.arange(-0.6, t_end, 1.0 / fs)
    y = np.full_like(t, 26.5)
    for z in zeros:
        y += synth_pulse(t, z)
    rng = np.random.default_rng(7)
    y += rng.normal(0.0, 0.01, y.size)
    return t, y, zeros


def cfg_for(n: int, zeros: list[float]) -> ExperimentConfig:
    return ExperimentConfig(
        pulse_count=n, pulse_width_s=T0, radius_mm=R * 1000,
        thickness_mm=0.5, density=RHO, specific_heat=CP,
        material="铝", pulse_gap_s=8.0,
        pulse_zeros_rel_s=list(zeros),
        pulse_waits_s=[0.0] + [zeros[i] - zeros[i - 1] for i in range(1, n)],
    )


print("=" * 72)
print("[1] 分段：每个单脉冲以自己的零点为 0")
print("=" * 72)
t, y, zeros = build_data(2)
cfg = cfg_for(2, zeros)
mr = mp.build(cfg, t, y, thermal_fn=ex.compute_thermal)
check(mr.ok and mr.n == 2, "拆出 2 个单脉冲", f"n={mr.n}")
check(mr.avg is not None, "给出了平均单峰")
if mr.n == 2:
    p1, p2 = mr.pulses
    check(abs(float(p1.t[0])) < 0.7, "脉冲 1 起点接近 -0.6 s",
          f"{p1.t[0]:.3f}")
    check(abs(float(p2.t[0]) + 0.6) < 0.7, "脉冲 2 也带一段自身基线",
          f"{p2.t[0]:.3f}")
    # 关键：第二炮的峰也应落在自己的 ~t_peak 处，而不是 (gap + t_peak)
    check(p2.res.ok and abs(p2.res.peaks[0].t - p1.res.peaks[0].t) < 0.35,
          "两炮的峰在各自坐标系里位置一致",
          f"{p1.res.peaks[0].t:.3f} vs {p2.res.peaks[0].t:.3f}"
          if p1.res.ok and p2.res.ok else "分析失败")

print()
print("=" * 72)
print("[2] 各炮 α 都能复原到 40 mm²/s 量级")
print("=" * 72)
for p in mr.pulses:
    a = p.thermal.alpha_mm2_s if p.thermal is not None else float("nan")
    ok = p.thermal is not None and p.thermal.alpha_ok and abs(a / 40.0 - 1) < 0.25
    check(ok, f"脉冲 {p.index} 的 α 复原到 25% 内", f"{a:.2f} mm²/s")

print()
print("=" * 72)
print("[3] 平均单峰按零点对齐：峰时刻不被抹平")
print("=" * 72)
avg = mr.avg
check(avg is not None and avg.res.ok, "平均曲线可分析")
if avg is not None and avg.res.ok and mr.n == 2:
    t1 = mr.pulses[0].res.peaks[0].t
    t2 = mr.pulses[1].res.peaks[0].t
    ta = avg.res.peaks[0].t
    lo, hi = min(t1, t2), max(t1, t2)
    check(lo - 0.05 <= ta <= hi + 0.05,
          "平均峰落在两炮峰时刻之间（不是被构造成某一边）",
          f"avg={ta:.3f}, 区间 [{lo:.3f}, {hi:.3f}]")
    # 按峰对齐时平均峰会等于两者共同值；这里两炮峰几乎相同，
    # 所以真正能区分的是"平均峰 ≈ 各自峰"而不是"平均峰 = 峰值平移后"
    check(abs(ta - (t1 + t2) / 2) < 0.15, "平均峰接近两炮峰的中点",
          f"{ta:.3f} vs {(t1 + t2) / 2:.3f}")

print()
print("=" * 72)
print("[4] 全窗口页不给 α/k")
print("=" * 72)
check(mr.full.ok, "全窗口分析成功")
from lfa.result_window import ResultWindow            # noqa: E402
from PySide6.QtWidgets import QApplication             # noqa: E402
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
app = QApplication.instance() or QApplication(sys.argv)
w = ResultWindow(t, y, cfg, mr.full, unit="C")
w.show()
app.processEvents()
check(len(w.pages) == 5,
      "2 炮 → 5 页（全窗口 + 2 炮 + 平均 + 叠加）",
      f"{len(w.pages)}")
check(w.pages[0].thermal is None, "第 1 页（全窗口）不计算 α/k")
check(all(p.thermal is not None for p in w.pages[1:]), "后续页都有 α/k")
check(w.pages[-1].is_overlay and w.pages[-2].is_avg,
      "最后一页是叠加页，倒数第二页是平均单峰",
      f"{w.pages[-1].title} / {w.pages[-2].title}")
check(len(getattr(w.pages[-1], "overlay", []) or []) == 2,
      "叠加页含 2 条单脉冲曲线",
      f"{len(getattr(w.pages[-1], 'overlay', []) or [])}")
check("不计算 α/k" in w.lbl_thermal.text(), "全窗口页左栏写明了原因",
      w.lbl_thermal.text()[:40].replace("\n", " "))

# 切页：左栏与数据都要跟着变
w._apply_page(2)
app.processEvents()
check(w.page_idx == 2, "切到第 3 页（脉冲 2）")
check(abs(float(w.t[0])) < 0.3, "第 3 页的时间轴以自己的零点为 0",
      f"{w.t[0]:.3f}")
check("脉冲" in w.cb_page.currentText(), "下拉框标题同步",
      w.cb_page.currentText())

# 每一页展示的数据范围必须等于该页自己的 res.window。
# 旧缺陷：分段给出的是整段片段（含脉冲前基线与回温段，脉冲 1 那条长达
# 14.6 s），单脉冲页直接用它当数据，于是时间轴远长于 4:1 规定的窗口，
# 界面上写着 4:1 却显示 5.25:1。
for _i in range(len(w.pages)):
    w._apply_page(_i)
    app.processEvents()
    _pg = w.pages[_i]
    _lo, _hi = _pg.res.window
    # window 是按公式解析算出的时刻，不一定正好落在采样点上，容差取两个采样间隔
    _dt = float(np.median(np.diff(w.t))) if w.t.size > 2 else 1e-3
    check(abs(float(w.t[0]) - _lo) <= 2 * _dt
          and abs(float(w.t[-1]) - _hi) <= 2 * _dt,
          f"第 {_i + 1} 页时间轴 == res.window",
          f"[{w.t[0]:.4f},{w.t[-1]:.4f}] vs [{_lo:.4f},{_hi:.4f}]")
    if _pg.full_view or len(_pg.res.intervals) != 2:
        continue
    _a, _b = _pg.res.intervals
    _da, _db = _a.t1 - _a.t0, _b.t1 - _b.t0
    # B′ 落在数据之外时被钳到结束时刻，比例本来就不是 4:1（界面与结论里
    # 都显式标注了"⚠ B′ 被截到 B，非 4:1"）。这种情况只能要求 MB′ > 0。
    if _pg.res.window_clamped:
        check(_db > 0, f"第 {_i + 1} 页 B′ 被截断时仍给出正尾段",
              f"{_da:.4f}:{_db:.4f}")
        continue
    check(_db > 0 and abs(_da / _db - 4.0) < 0.02,
          f"第 {_i + 1} 页标注区间 AM₁:M₁B′ = 4:1",
          f"{_da:.4f}:{_db:.4f} = {_da / _db:.3f}:1")
w._apply_page(0)
app.processEvents()
w.close()
app.processEvents()

print()
print("=" * 72)
print("[5] 导出：页面文件与页面数一一对应")
print("=" * 72)
from lfa.result_export import export_multi            # noqa: E402
out = os.path.join(tempfile.gettempdir(), "_lfa_multi_check.zip")
if os.path.exists(out):
    os.remove(out)
export_multi(out, cfg, mr.pulses, mr.avg, mr.full, t, y, "C",
             smooth_level=0.5, baseline_c=mr.baseline_c)
with zipfile.ZipFile(out) as z:
    names = [n.split("/")[-1] for n in z.namelist()]
    cfgj = json.loads(next(z.read(n) for n in z.namelist()
                           if n.endswith("config.json")))
    md = next(z.read(n).decode("utf-8") for n in z.namelist()
              if n.endswith("实验结论.md"))
    pcs = {n.split("/")[-1]: z.read(n) for n in z.namelist()
           if n.endswith(".csv")}
print("  包内：", sorted(names))
for want in ("page1_full.png", "page1_full.csv",
             "page2_pulse1.png", "page2_pulse1.csv",
             "page3_pulse2.png", "page3_pulse2.csv",
             "page4_average.png", "page4_average.csv",
             "page5_overlay.png", "page5_overlay.csv",
             "config.json", "实验结论.md"):
    check(want in names, f"包含 {want}")

check(cfgj["format"] == "lfa-result-multi/1", "config.json 有格式标识")
# 各页 CSV 的数据范围必须等于该页 res.window：导出与界面必须是同一个窗口，
# 否则结论里写 4:1、导出的 csv 却是 14.6 s 的整段片段。
for _i, _p in enumerate(mr.pulses, 2):
    _raw = pcs[f"page{_i}_pulse{_i - 1}.csv"]
    _tv = []
    for _ln in _raw.decode("utf-8").splitlines():
        _f = _ln.split(",")[0].strip().lstrip("\ufeff")
        try:
            _tv.append(float(_f))
        except ValueError:
            continue                      # 注释行与列名行
    _t0, _t1 = _tv[0], _tv[-1]
    _lo, _hi = _p.res.window
    check(abs(_t0 - _lo) < 0.01 and abs(_t1 - _hi) < 0.01,
          f"page{_i} 的 CSV 是窗口内数据（不是整段片段）",
          f"[{_t0:.4f},{_t1:.4f}] vs [{_lo:.4f},{_hi:.4f}]")
check(cfgj["multipulse"]["n_pulses"] == 2, "config 记了炮数")
check(cfgj["pages"]["full"]["thermal"] is None, "config 里全窗口页无 thermal")
check(len(cfgj["pages"]["pulses"]) == 2, "config 里有两炮的记录")
check("## 各炮时序" in md and "## 平均单峰" in md, "结论含时序与平均两节")
check("按**各自零点**对齐" in md, "结论说明了平均的对齐方式")
check("不计算 α/k" in md, "结论写明全窗口不算 α/k")

print()
print("=" * 72)
print("[6] 大炮数（13 炮）：页数、下标标注、导出不截断")
print("=" * 72)
# 只测 2 炮是不够的：多位数下标与"标注条数上限"这两类缺陷，炮数小的时候
# 根本走不到。13 炮是最坏情形里最小的一个（M₁₀ 起就是两位数下标）。
from lfa.result_export import _label_tex, export_multi as _export_multi  # noqa: E402

check(_label_tex("M₉M₁₀") == "$M_9M_{10}$",
      "两位数下标一次收齐（原来逐字符转会得到 M_1_0 双重下标）",
      _label_tex("M₉M₁₀"))
check(_label_tex("M₁₀B′") == "$M_{10}B'$", "两位数下标 + 撇号",
      _label_tex("M₁₀B′"))
check(_label_tex("AM₁₃") == "$A M_{13}$", "两位数下标在段首", _label_tex("AM₁₃"))

t13, y13, z13 = build_data(13)
cfg13 = cfg_for(13, z13)
mr13 = mp.build(cfg13, t13, y13, thermal_fn=ex.compute_thermal)
check(mr13.ok and mr13.n == 13, "拆出 13 个单脉冲", f"n={mr13.n}")
check(all(p.res.ok for p in mr13.pulses), "13 炮每炮都识别到峰",
      f"{sum(p.res.ok for p in mr13.pulses)}/13")
check(mr13.full.ok and len(mr13.full.intervals) == 14,
      "全窗口 14 个区间（AM₁ + M₁M₂…M₁₂M₁₃ + M₁₃B′）",
      f"{len(mr13.full.intervals)}")

w13 = ResultWindow(t13, y13, cfg13, mr13.full, unit="C")
w13.show()
app.processEvents()
check(len(w13.pages) == 16,
      "13 炮 → 16 页（全窗口 + 13 炮 + 平均 + 叠加）",
      f"{len(w13.pages)}")
check(w13.cb_page.count() == 16, "下拉框 16 条")
w13.close()
app.processEvents()

# 关键：导出时喂给 band_layout 的条数必须等于真实区间数。
# 旧代码在这里 min(len, 12)，13 炮的图少画两段横线，而 CSV/结论是全的。
_seen: list[int] = []
_orig_band = ex.band_layout


def _spy(lo, hi, n_rows):
    _seen.append(int(n_rows))
    return _orig_band(lo, hi, n_rows)


out13 = os.path.join(tempfile.gettempdir(), "_lfa_multi13_check.zip")
if os.path.exists(out13):
    os.remove(out13)
ex.band_layout = _spy
try:
    _export_multi(out13, cfg13, mr13.pulses, mr13.avg, mr13.full, t13, y13,
                  "C", smooth_level=0.5, baseline_c=mr13.baseline_c)
finally:
    ex.band_layout = _orig_band

check(max(_seen) == 14, "导出图按 14 段画横线（不截断到 12）", f"max={max(_seen)}")
with zipfile.ZipFile(out13) as z:
    n13 = [n.split("/")[-1] for n in z.namelist()]
    png13 = [n for n in n13 if n.endswith(".png")]
    cfgj13 = json.loads(next(z.read(n) for n in z.namelist()
                             if n.endswith("config.json")))
check(len(png13) == 16, "13 炮导出 16 张 png", f"{len(png13)}")
check("page15_average.png" in n13, "平均页是 page15_average.png")
check("page14_pulse13.png" in n13, "脉冲 13 页是 page14_pulse13.png")
check("page16_overlay.png" in n13, "最后一页是叠加页 page16_overlay.png")
check(len(cfgj13["pages"]["pulses"]) == 13, "config 里 13 炮的记录",
      f"{len(cfgj13['pages']['pulses'])}")
check(len(cfgj13["pages"]["full"]["analysis"]["intervals"]) == 14,
      "config 全窗口页 14 个区间")

# GUI 的标注也不能压叠：这是用户实际盯着看的那张图。
# 13 炮时 13 个 M 文字加 14 个区间标签，在 1680 px 宽的窗口里挤在一起，
# 曾经压了 28 对（旧办法按序号奇偶抬两档，被峰高差抵消）。
w13b = ResultWindow(t13, y13, cfg13, mr13.full, unit="C")
w13b.resize(1680, 950)
w13b.show()
app.processEvents()
w13b._redraw()
app.processEvents()
_txt = [it for it in w13b._markers + w13b._bands
        if type(it).__name__ == "TextItem"]
_rects = [(it.toPlainText(), it.mapRectToScene(it.boundingRect()))
          for it in _txt]
_hits = 0
for _i in range(len(_rects)):
    for _j in range(_i + 1, len(_rects)):
        _inter = _rects[_i][1].intersected(_rects[_j][1])
        if _inter.width() > 2 and _inter.height() > 2:
            _hits += 1
check(len(_txt) == 27, "GUI 全窗口页 27 个文字（13 峰 + 14 段）", f"{len(_txt)}")
check(_hits == 0, "GUI 13 炮的标注文字互不压叠", f"{_hits} 对")
_vb13 = w13b.plot.getViewBox()
_axr13 = _vb13.sceneBoundingRect()
_out13 = sum(1 for _t, _r in _rects
             if (_r.top() < _axr13.top() - 2 or _r.bottom() > _axr13.bottom() + 2
                 or _r.left() < _axr13.left() - 2 or _r.right() > _axr13.right() + 2))
check(_out13 == 0, "GUI 13 炮的标注都在视图内", f"{_out13} 个越界")
w13b.close()
app.processEvents()
os.remove(out13)


print()
print("=" * 72)
print("[7] 大炮数：平均曲线右端取 max(B′)，重定位峰后按 4:1 截取，不再被过早截断")
print("=" * 72)
# 100 炮真机数据：峰时刻 0.547~1.154 s，min(B′)=0.684 s 落在平均峰（~0.86 s）
# 之前。旧实现取交集 → 平均曲线只到 0.684 s，平均峰被定位在 0.677 s 并被钳位。
# 这里用 40 炮、峰时刻散布 0.56~1.14 s 的合成数据复现该格局。
_alphas = np.linspace(160e-6, 60e-6, 40)
_ps = []
_rng = np.random.default_rng(11)
for _a in _alphas:
    _tt = np.arange(-0.4, 2.5, 1.0 / 500.0)
    _aa = R * R / (4.0 * _a)
    _tp = th.peak_time(R, _a, T0)
    _g = th.peak_gain(_aa, _tp, T0)
    _amp = 1.0 / _g if _g > 0 else 1.0
    _yy = np.full_like(_tt, 19.0)
    _m = _tt > 0
    _yy[_m] = 19.0 + th.theta(_tt[_m], _aa, T0, _amp)
    _yy += _rng.normal(0.0, 0.015, _yy.size)
    _cfg1 = ExperimentConfig(pulse_count=1, pulse_width_s=T0,
                             radius_mm=R * 1000, thickness_mm=0.5,
                             density=RHO, specific_heat=CP)
    _res = ex.analyze(_tt, _yy, _cfg1)
    check(_res.ok, "合成炮分析成功", f"{_res.reason}")
    _ps.append(mp.PulseSegment(index=len(_ps) + 1, zero_s=0.0,
                               t=_tt, temp=_yy, res=_res))
_pk = np.array([q.res.peaks[0].t for q in _ps])
_bp = np.array([q.res.window[1] for q in _ps])
check(_bp.min() < float(np.median(_pk)),
      "前提成立：min(B′) 落在中位峰之前（旧实现必截断）",
      f"min B′={_bp.min():.3f}, 中位峰={np.median(_pk):.3f}")
_avg7 = mp._average(_ps, ExperimentConfig(pulse_count=1, pulse_width_s=T0,
                                           radius_mm=R * 1000,
                                           thickness_mm=0.5,
                                           density=RHO, specific_heat=CP))
check(_avg7 is not None and _avg7.res.ok, "平均曲线可分析")
if _avg7 is not None and _avg7.res.ok:
    check(abs(float(_avg7.t[-1]) - float(_bp.max())) < 0.01,
          "平均曲线右端 = max(B′)", f"{_avg7.t[-1]:.3f} vs {_bp.max():.3f}")
    _ap = _avg7.res.peaks[0].t
    check(_ap > float(_bp.min()), "平均峰落在 min(B′) 之后",
          f"{_ap:.3f} > {_bp.min():.3f}")
    check(not _avg7.res.window_clamped, "平均页窗口未被钳位",
          f"clamped={_avg7.res.window_clamped}")
    _iv = _avg7.res.intervals
    check(len(_iv) == 2 and abs(_iv[0].duration / _iv[1].duration - 4.0) < 0.05,
          "平均页标注区间 AM₁:M₁B′ = 4:1",
          f"{_iv[0].duration:.3f}:{_iv[1].duration:.3f}")
    _wl, _wh = _avg7.res.window
    check(_wh > _ap and _wh <= float(_avg7.t[-1]) + 1e-6,
          "平均页展示窗口覆盖峰并落在平均数据范围内",
          f"window=[{_wl:.3f},{_wh:.3f}], peak={_ap:.3f}")

# 统一窗口：所有炮在 [lo, hi] 内都参与平均，分母恒为炮数。
# 旧做法越过短窗口后剔除该炮，分母从 2 降到 1，尾部噪声被放大，
# 平均峰被推到尾部、4:1 的 B′ 超出数据范围（多脉冲误报「过早结束」）。
_tw = np.arange(-0.2, 1.0, 0.001)
_r1 = ex.AnalysisResult(ok=True, t_b=1.0, window=(-0.2, 0.5))
_r2 = ex.AnalysisResult(ok=True, t_b=1.0, window=(-0.2, 1.0))
_q1 = mp.PulseSegment(index=1, t=_tw, temp=np.full_like(_tw, 1.0), res=_r1)
_q2 = mp.PulseSegment(index=2, t=_tw, temp=np.full_like(_tw, 3.0), res=_r2)
_a2 = mp._average([_q1, _q2], ExperimentConfig(pulse_count=1,
                                               pulse_width_s=T0,
                                               radius_mm=R * 1000,
                                               density=RHO, specific_heat=CP))
check(_a2 is not None, "两炮平均有输出")
if _a2 is not None:
    _left = float(np.interp(0.4, _a2.t, _a2.temp))
    _right = float(np.interp(0.8, _a2.t, _a2.temp))
    check(abs(_left - 2.0) < 1e-6, "公共段内分母为 2（两炮都在）",
          f"{_left:.4f}")
    check(abs(_right - 2.0) < 1e-6, "越过短窗口后分母仍为 2（统一窗口）",
          f"{_right:.4f}")
    check(abs(float(_a2.t[-1]) - 0.999) < 1e-3,
          "右端取各炮窗口右端的最大值（受段数据端点约束到 0.999）",
          f"{_a2.t[-1]:.4f}")

print()
if _fail:
    print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
    sys.exit(1)
print("全部通过")
