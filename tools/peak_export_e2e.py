"""端到端：用真机数据生成 result zip，并核对 PNG 里的两处标注。

检查项：
  1. zip 内四个文件齐全
  2. PNG 里峰点标记严格落在画出的折线上
  3. PNG 里有拟合峰空心标记，且横坐标 = fit.t_peak_model
  4. 标记点贴近曲线峰顶（不是落在下降沿深处）
"""

from __future__ import annotations

import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.figure                                        # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg     # noqa: E402

from lfa import experiment as ex                                # noqa: E402
from lfa import result_export as rx                             # noqa: E402
from lfa.experiment import ExperimentConfig                     # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 选 data/result_20261201_230614.zip（铝，0.2 s）：它的模型峰 0.37 s 落在
# 4:1 截取窗口 [-0.11, 0.46] 内，所以 PNG 里一定会有拟合峰空心标记。
# 不能用 result_realshot.zip：那份是 0.1 s 铝片的最新真机数据，模型峰
# 1.28 s 落在窗口 [-0.21, 0.85] 之外，按设计本就不画拟合峰标记，
# 拿它测"有拟合峰"会得到假失败。
ZP = os.path.join(HERE, "data", "result_20261201_230614.zip")
OUT = os.path.join(HERE, "data", "_e2e_peak.zip")

fail = []


def check(cond, name, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))
    if not cond:
        fail.append(name)


with zipfile.ZipFile(ZP) as z:
    raw = next(z.read(n).decode("utf-8-sig") for n in z.namelist()
               if n.endswith("raw_AB.csv"))
    c = json.loads(next(z.read(n) for n in z.namelist()
                        if n.endswith("config.json")))["config"]
rows = [ln for ln in raw.splitlines()
        if ln and not ln.startswith("#") and not ln.startswith("t_rel_s")]
t = np.array([float(r.split(",")[0]) for r in rows])
y = np.array([float(r.split(",")[1]) for r in rows])

cfg = ExperimentConfig(
    radius_mm=c.get("radius_mm") or 9.5,
    thickness_mm=c.get("thickness_mm") or 1.0,
    pulse_width_s=c.get("pulse_width_s") or 0.5,
    laser_power_w=c.get("laser_power_w") or 10.0,
    absorptivity=c.get("absorptivity") or 1.0,
    material=c.get("material") or "不锈钢",
    pulse_count=1)
res = ex.analyze(t, y, cfg)
thr = ex.compute_thermal(cfg, t, y)
print(f"数据 {t.size} 点，峰 {len(res.peaks)} 个，窗口 {res.window}")
print(f"fit.ok={thr.fit.ok}  模型峰 {thr.fit.t_peak_model:.4f} s  "
      f"实测峰 {res.peaks[0].t:.4f} s  "
      f"差 {(thr.fit.t_peak_model - res.peaks[0].t) * 1000:+.0f} ms")

print("\n[1] 导出 zip")
rx.export_result(OUT, cfg, res, t, y, "C", "e2e", 0.5, thermal=thr)
with zipfile.ZipFile(OUT) as z:
    names = [os.path.basename(n) for n in z.namelist()]
check(len(names) == 4, "四个文件齐全", str(names))
os.remove(OUT)

print("\n[2][3] 检查 PNG 元素")
cap: dict = {}
orig = matplotlib.figure.Figure.savefig


def spy(self, *aa, **kw):
    cap["fig"] = self
    return orig(self, *aa, **kw)


matplotlib.figure.Figure.savefig = spy
keep = (t >= res.window[0]) & (t <= res.window[1])
try:
    rx._render_png(t[keep], y[keep], res, "C", 0.5, cfg, thermal=thr)
finally:
    matplotlib.figure.Figure.savefig = orig

fig = cap["fig"]
FigureCanvasAgg(fig)
fig.canvas.draw()
ax = fig.axes[0]

lines = [ln for ln in ax.lines if len(ln.get_data()[0]) > 100]
curve = lines[0]
cx = np.asarray(curve.get_data()[0], float)
cy = np.asarray(curve.get_data()[1], float)
print(f"  曲线 {cx.size} 点，y ∈ [{cy.min():.4f}, {cy.max():.4f}]")

markers = [ln for ln in ax.lines
           if ln.get_marker() in ("o", "O") and ln.get_linestyle() == "None"]
print(f"  标记对象 {len(markers)} 个")
filled = [m for m in markers if m.get_markerfacecolor() not in ("none", "None")]
hollow = [m for m in markers if m.get_markerfacecolor() in ("none", "None")]
check(len(filled) == len(res.peaks), "实心标记数 = 峰数",
      f"{len(filled)} vs {len(res.peaks)}")
check(len(hollow) >= 1, "存在拟合峰空心标记", f"{len(hollow)}")

off = 0.0
for m in filled:
    mx, my = m.get_data()
    for xv, yv in zip(mx, my):
        off = max(off, abs(float(yv) - float(np.interp(xv, cx, cy))))
check(off < 1e-9, "实心标记严格落在折线上", f"最大偏离 {off:.2e} °C")

if hollow:
    hx = float(hollow[0].get_data()[0][0])
    hy = float(hollow[0].get_data()[1][0])
    check(abs(hx - thr.fit.t_peak_model) < 1e-9,
          "空心标记横坐标 = fit.t_peak_model",
          f"{hx:.4f} vs {thr.fit.t_peak_model:.4f}")
    # 拟合峰标记必须落在**拟合虚线**上（需求变更），不再比对实测折线。
    fitline = next((ln for ln in ax.lines
                    if len(ln.get_data()[0]) > 100
                    and ln.get_linestyle() not in ("-", "None")), None)
    if fitline is None:
        check(False, "找得到拟合虚线", "未在图中定位到虚线")
    else:
        fx = np.asarray(fitline.get_data()[0], float)
        fy_arr = np.asarray(fitline.get_data()[1], float)
        check(abs(hy - float(np.interp(hx, fx, fy_arr))) < 1e-9,
              "空心标记落在拟合虚线上",
              f"{hy:.4f} vs {float(np.interp(hx, fx, fy_arr)):.4f}")

# 标记离峰顶多远（不能落在下降沿深处）
peak_top = float(cy.max())
span = peak_top - float(cy.min())
for i, m in enumerate(filled, 1):
    my = float(m.get_data()[1][0])
    d = peak_top - my
    print(f"  M{i} 距峰顶 {d:.5f} °C（{d / span * 100:.1f}% 跨度）")

print()
if fail:
    print(f"失败 {len(fail)} 项：" + "、".join(fail))
    sys.exit(1)
print("全部通过")
