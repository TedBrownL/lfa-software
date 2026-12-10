"""验证「k 与 α 绑定」与「黄色提醒暂时关闭」这两个行为。

语义变更（2026-12-03）：k 由 k = α·ρ·c_p 换算，**不再**由峰值温升反解。
因此 α 不可用时 k 一并不可用，"α 发散但 k 仍能算出"这一旧行为已被删除。

检查项：
  1. α 发散（t_peak/t0 < 1.5）时，α 标记为不可用，且 k 随之为 0
  2. 此时 ThermalResult.trusted 为 False（不能显示绿色）
  3. α 可用时 k 严格等于 α·ρ·c_p
  4. 信噪比不足时仍整体拒绝（用户明确要求保持红色）
  5. UI：残差超标的结果不再着黄色；红色（无法计算）仍是红
  6. 真实 zip 里凡 α 可用的，k 都给出且等于 α·ρ·c_p
"""

from __future__ import annotations

import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lfa import experiment as ex                                # noqa: E402
from lfa import theory as th                                    # noqa: E402
from lfa.experiment import ExperimentConfig                     # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fail: list[str] = []


def check(cond, name, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))
    if not cond:
        fail.append(name)


def load(zp):
    """读原始数据段。单脉冲包叫 raw_AB.csv，多脉冲包叫 page1_full.csv。"""
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        cand = [n for n in names if n.endswith("raw_AB.csv")] or                [n for n in names if n.endswith("page1_full.csv")]
        if not cand:
            raise RuntimeError(f"{os.path.basename(zp)} 里没有原始数据 csv")
        raw = z.read(cand[0]).decode("utf-8-sig")
        c = json.loads(next(z.read(n) for n in z.namelist()
                            if n.endswith("config.json")))["config"]
    rows = [ln for ln in raw.splitlines()
            if ln and not ln.startswith("#") and not ln.startswith("t_rel_s")]
    t = np.array([float(r.split(",")[0]) for r in rows])
    y = np.array([float(r.split(",")[1]) for r in rows])
    return t, y, c


def cfg_of(c, **kw):
    d = dict(radius_mm=c.get("radius_mm") or 9.5,
             thickness_mm=c.get("thickness_mm") or 1.0,
             pulse_width_s=c.get("pulse_width_s") or 0.5,
             laser_power_w=c.get("laser_power_w") or 10.0,
             absorptivity=c.get("absorptivity") or 1.0,
             material=c.get("material") or "",
             density=c.get("density") or 7900.0,
             specific_heat=c.get("specific_heat") or 500.0,
             pulse_count=1)
    d.update(kw)
    return ExperimentConfig(**d)


print("=" * 78)
print("[1][2] α 发散时 k 随之不可用（绑定）")
print("=" * 78)
# 230731 实测 t_peak/t0 = 1.48 < 1.5，α 反解发散
t, y, c = load(os.path.join(HERE, "data", "result_20261201_230731.zip"))
r = ex.compute_thermal(cfg_of(c), t, y)
print(f"  t_peak={r.t_peak_s:.3f} s, t0={r.t0_s:g} s, "
      f"比值 {r.t_peak_s / r.t0_s:.2f}")
check(r.ok, "整体仍算成功（不再整体拒绝）", r.reason or "ok")
check(not r.alpha_ok, "α 被标记为不可用")
check(r.k_w_mk == 0.0, "k 随 α 一起不可用", f"k={r.k_w_mk:.2f} W/(m·K)")
check(not r.trusted, "trusted=False（不能显示绿色）")
check(any("α" in n and "弃用" in n for n in r.notes),
      "诊断里说明了 α 已弃用")

print()
print("=" * 78)
print("[3] 残差超标但 α 可用：k 照给，trusted=False")
print("=" * 78)
t, y, c = load(os.path.join(HERE, "data", "result_realshot.zip"))
r = ex.compute_thermal(cfg_of(c), t, y)
print(f"  α={r.alpha_mm2_s:.3f} mm²/s  k={r.k_w_mk:.2f}  "
      f"RMSE={r.fit.rel_rmse * 100:.1f}%  good={r.fit.good}")
check(r.ok and r.alpha_ok, "α 可用")
check(np.isfinite(r.k_w_mk) and r.k_w_mk > 0, "k 给出", f"{r.k_w_mk:.2f}")
_rho = float(c.get("density", 7900.0))
_cp = float(c.get("specific_heat", 500.0))
check(abs(r.k_w_mk - r.alpha_m2_s * _rho * _cp) < 1e-9,
      "k 严格等于 α·ρ·c_p",
      f"{r.k_w_mk:.6f} vs {r.alpha_m2_s * _rho * _cp:.6f}")
check(not r.fit.good, "残差确实超标（本用例的前提）")
check(not r.trusted, "trusted=False")

print()
print("=" * 78)
print("[4] 信噪比不足：仍整体拒绝（用户要求保留）")
print("=" * 78)
t, y, c = load(os.path.join(HERE, "data", "result_20261201_230021.zip"))
r = ex.compute_thermal(cfg_of(c), t, y)
check(not r.ok, "仍然拒绝", r.reason[:60])
check(r.k_w_mk == 0.0, "不给出 k")

print()
print("=" * 78)
print("[5] 全部真实数据的可信度分布")
print("=" * 78)
n_ok = n_k = n_trust = n_alpha_off = 0
for f in sorted(os.listdir(os.path.join(HERE, "data"))):
    if not f.endswith(".zip") or f.startswith("_"):
        continue
    t, y, c = load(os.path.join(HERE, "data", f))
    r = ex.compute_thermal(cfg_of(c), t, y)
    n_ok += int(r.ok)
    n_k += int(r.ok and r.alpha_ok and r.k_w_mk > 0)
    n_trust += int(r.trusted)
    n_alpha_off += int(r.ok and not r.alpha_ok)
    print(f"  {f:32s} ok={str(r.ok):5s} "
          f"α_ok={str(r.alpha_ok) if r.ok else ' n/a ':5s} "
          f"k={r.k_w_mk:7.2f} trusted={str(r.trusted):5s}")
print(f"\n  α 可用的 {n_ok - n_alpha_off} 次里，给出 k 的 {n_k} 次")
check(n_k == n_ok - n_alpha_off, "α 可用时 k 都给出", f"{n_k}/{n_ok - n_alpha_off}")
check(n_alpha_off >= 1, "确实存在 α 不可用的用例（且 k 为 0）",
      str(n_alpha_off))

print()
print("=" * 78)
print("[6] UI 配色：黄色关闭、红色保留")
print("=" * 78)
os.environ.setdefault("QT_QPA_PLATFORM", "windows")
from PySide6.QtWidgets import QApplication                        # noqa: E402
from lfa import result_window as rw_mod                           # noqa: E402
from lfa.result_window import ResultWindow                        # noqa: E402

check(rw_mod.SHOW_YELLOW_WARN is False, "SHOW_YELLOW_WARN 默认关闭")

app = QApplication.instance() or QApplication(sys.argv)

t, y, c = load(os.path.join(HERE, "data", "result_realshot.zip"))
cfg = cfg_of(c)
res = ex.analyze(t, y, cfg)
w = ResultWindow(t, y, cfg, res, unit="C")
w.show()
app.processEvents()
ss = w.lbl_thermal.styleSheet()
print(f"  残差超标结果的样式：{ss!r}")
check("#b8860b" not in ss, "不再着黄色")
check("#1a7f37" not in ss, "也不谎称绿色")
w.close()
app.processEvents()

# 红色：信噪比不足
t, y, c = load(os.path.join(HERE, "data", "result_20261201_230021.zip"))
cfg = cfg_of(c)
res = ex.analyze(t, y, cfg)
w = ResultWindow(t, y, cfg, res, unit="C")
w.show()
app.processEvents()
ss = w.lbl_thermal.styleSheet()
print(f"  算不出来结果的样式：{ss!r}")
check("#c0392b" in ss, "红色保留")
w.close()
app.processEvents()

print()
if fail:
    print(f"失败 {len(fail)} 项：" + "、".join(fail))
    sys.exit(1)
print("全部通过")
