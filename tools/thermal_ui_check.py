"""结果窗口的「热物性」组：用真实 result zip 的数据渲染，检查显示内容。

这些是 2026-11-25 / 11-29 两次手动遮挡实验的实测数据，模型对它们的
残差分别是 8% 与 14%——正是"必须一起显示诊断"的场合，所以拿它们做
界面检查比合成数据更有意义。

用法::

    set PYTHONIOENCODING=utf-8
    set QT_QPA_PLATFORM=offscreen
    python -X utf8 tools/thermal_ui_check.py
"""

from __future__ import annotations

import csv
import glob
import io
import os
import sys
import zipfile

import numpy as np
from PySide6.QtWidgets import QApplication

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lfa import experiment as ex                          # noqa: E402
from lfa.experiment import ExperimentConfig, analyze      # noqa: E402
from lfa.result_window import ResultWindow                # noqa: E402

FAILS: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def load_zip(path: str):
    """从 result zip 读回 (t, temp_c, cfg)。"""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("raw_AB.csv"))
        text = z.read(name).decode("utf-8-sig")
        rows = [ln for ln in text.splitlines() if not ln.startswith("#")]
    t, y = [], []
    for r in csv.DictReader(io.StringIO("\n".join(rows))):
        t.append(float(r["t_rel_s"]))
        y.append(float(r["temp_c"]))
    import json
    with zipfile.ZipFile(path) as z:
        cfg_d = json.loads(z.read(
            next(n for n in z.namelist() if n.endswith("config.json"))
        ).decode("utf-8"))["config"]
    return np.array(t), np.array(y), ExperimentConfig.from_dict(cfg_d)


def pick_usable(paths: list[str]) -> list[str]:
    """只保留能真正算出热物性的 result（信噪比够的那些）。

    数据目录里会有"开了激光但没采到温升"的失败结果，它们**故意**不给 α/k；
    拿它们去检验界面会把正确的行为报成 bug。
    """
    out = []
    for p in paths:
        try:
            t, y, cfg = load_zip(p)
            cfg.thickness_mm = getattr(cfg, "thickness_mm", 1.0) or 1.0
            cfg.absorptivity = getattr(cfg, "absorptivity", 1.0)
            if ex.compute_thermal(cfg, t, y).ok:
                out.append(p)
        except Exception as exc:                                   # noqa: BLE001
            # 静默跳过会让"所有文件都读不了"表现成"没有可用数据"，
            # 上一版就是这样把一个 ImportError 藏了起来。
            print(f"  （跳过 {os.path.basename(p)}：{type(exc).__name__}: {exc}）")
            continue
    return out


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    all_zips = sorted(glob.glob(os.path.join(root, "data", "result_*.zip")))
    if not all_zips:
        print("没有 result zip，跳过")
        return 0
    zips = pick_usable(all_zips)
    if not zips:
        print(f"data/ 下有 {len(all_zips)} 个 result zip，但都算不出热物性"
              "（信噪比不足）。先跑一次有效实验再来。")
        return 1

    for path in zips[-2:]:
        print(f"\n[{os.path.basename(path)}]")
        t, y, cfg = load_zip(path)
        # 老 zip 里没有这两个字段，补成默认值（1 mm / 吸收率 1）
        cfg.thickness_mm = getattr(cfg, "thickness_mm", 1.0) or 1.0
        cfg.absorptivity = getattr(cfg, "absorptivity", 1.0)
        res = analyze(t, y, cfg)
        rw = ResultWindow(t, y, cfg, res, unit="C")

        txt = rw.lbl_thermal.text()
        print("  —— 左栏热物性 ——")
        for ln in txt.splitlines():
            print("   ", ln)

        th = rw.thermal
        check(th.ok, "热物性计算成功",
              "" if not th.ok else f"α={th.alpha_mm2_s:.3f} mm²/s")
        if th.ok:
            check(0.1 < th.alpha_mm2_s < 500.0, "α 在合理量级",
                  f"{th.alpha_mm2_s:.3f} mm²/s")
            check("α =" in txt and "k =" in txt, "左栏同时给出 α 与 k")
            check(len(th.notes) >= 1, "给出了诊断说明", f"{len(th.notes)} 条")
            check(rw.chk_fit.isEnabled() == th.fit.ok,
                  "模型曲线开关状态与拟合成败一致")

            # 模型曲线：打开开关后应当真的画上去，且与实测同量级
            rw.chk_fit.setChecked(True)
            yfit = rw._fit_curve.yData
            check(yfit is not None and len(yfit) > 100,
                  "模型曲线已绘制",
                  f"{0 if yfit is None else len(yfit)} 点")
            if yfit is not None and len(yfit):
                peak_y = float(np.max(rw._curve.yData))
                peak_f = float(np.max(yfit))
                rel = abs(peak_f - peak_y) / max(abs(peak_y), 1e-9)
                check(rel < 0.6, "模型与实测峰值同量级", f"相差 {rel * 100:.0f}%")
            rw.chk_fit.setChecked(False)
            check(len(rw._fit_curve.yData or []) == 0, "关闭后模型曲线消失")
        rw.close()

    print("\n" + ("全部通过" if not FAILS else f"{len(FAILS)} 项失败: {FAILS}"))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
