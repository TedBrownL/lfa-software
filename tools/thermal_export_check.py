"""检查导出的 zip 里热物性结论是否完整（md 表、json 字段、png 结论框）。

这个脚本补的是 :mod:`lfa.theory` 与界面之间的最后一环：算出来的 α/k
必须原样出现在用户手里那份文件里，且诊断不能被吞掉。

用法::

    set PYTHONIOENCODING=utf-8
    python -X utf8 tools/thermal_export_check.py
"""

from __future__ import annotations

import glob
import json
import os
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lfa import experiment as ex                        # noqa: E402
from lfa.result_export import export_result, load_result  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def load_zip(path: str):
    import csv
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("raw_AB.csv"))
        text = z.read(name).decode("utf-8-sig")
        cn = next(n for n in z.namelist() if n.endswith("config.json"))
        cfg = ex.ExperimentConfig.from_dict(
            json.loads(z.read(cn).decode("utf-8"))["config"])
    t, y = [], []
    for row in csv.reader(__import__("io").StringIO(text)):
        if not row or row[0].startswith("#") or row[0] == "t_rel_s":
            continue
        t.append(float(row[0]))
        y.append(float(row[1]))
    return np.array(t), np.array(y), cfg


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand = sorted(glob.glob(os.path.join(root, "data", "result_*.zip")))
    if not cand:
        print("没有 result zip，跳过")
        return 0
    # 只挑能真正算出热物性的（失败实验故意不给 α/k）
    picked = None
    for p in reversed(cand):
        tt, yy, cc = load_zip(p)
        cc.thickness_mm = getattr(cc, "thickness_mm", 1.0) or 1.0
        cc.absorptivity = getattr(cc, "absorptivity", 1.0)
        if ex.compute_thermal(cc, tt, yy).ok:
            picked = p
            break
    if picked is None:
        print("data/ 里没有能算出热物性的 result，跳过")
        return 1
    t, y, cfg = load_zip(picked)
    cfg.thickness_mm = getattr(cfg, "thickness_mm", 1.0) or 1.0
    cfg.absorptivity = getattr(cfg, "absorptivity", 1.0)
    res = ex.analyze(t, y, cfg)
    th = ex.compute_thermal(cfg, t, y)
    print(f"[{os.path.basename(picked)}] α={th.alpha_mm2_s:.3f} "
          f"k={th.k_w_mk:.2f}")

    out = os.path.join(tempfile.gettempdir(), "_lfa_thermal_export.zip")
    if os.path.exists(out):
        os.remove(out)
    export_result(out, cfg, res, t, y, "C", "check", 0.5, thermal=th)

    print("[1] 包内文件齐全")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    for want in ("raw_AB.csv", "config.json", "curve.png", "实验结论.md"):
        check(any(n.endswith(want) for n in names), f"包内含 {want}")

    data = load_result(out)
    print("[2] 实验结论.md")
    md = data.get("md", "")
    check("## 热物性（二维线源模型）" in md, "有热物性一节")
    check("Δθ(r,t) = P/(4πk)" in md, "写入了模型公式")
    check(f"{th.alpha_mm2_s:.3f}" in md, "α 数值已写入")
    check(f"{th.k_w_mk:.2f}" in md, "k 数值已写入")
    check("### 诊断" in md, "诊断一节存在")
    check("k = α · ρ · c_p" in md, "写明了 k 的换算式")
    check("只作记录，不参与计算" in md, "说明了功率/吸收率/厚度只作记录")
    for n in th.notes:
        head = n[:18]
        check(head in md, f"诊断未被吞掉：{head}…")

    print("[3] config.json")
    thj = data.get("config", {}).get("thermal")
    check(thj is not None, "含 thermal 段")
    if thj:
        check(abs(thj["alpha_mm2_s"] - th.alpha_mm2_s) < 1e-9, "α 一致")
        check(abs(thj["k_w_mk"] - th.k_w_mk) < 1e-9, "k 一致")
        check(thj["model"] == "2d-line-source-finite-pulse", "模型标识已写")
        check(isinstance(thj.get("notes"), list) and thj["notes"],
              "json 里也有诊断")
        check("fit" in thj and "rel_rmse" in thj["fit"], "含拟合残差")

    print("[4] curve.png")
    png = data.get("png")
    check(png is not None and len(png) > 50000, "PNG 存在且足够大",
          f"{0 if png is None else len(png) / 1024:.0f} KB")

    print("[5] 缺字段的老配置也不应崩")
    cfg2 = ex.ExperimentConfig()
    cfg2.material = ""
    r2 = ex.analyze(t, y, cfg2)
    out2 = out.replace(".zip", "_old.zip")
    export_result(out2, cfg2, r2, t, y, "C")
    check(os.path.exists(out2), "默认配置也能导出")
    md2 = load_result(out2).get("md", "")
    check("热物性" in md2, "默认配置的 md 也有热物性一节")
    os.remove(out2)
    os.remove(out)

    print("\n" + ("全部通过" if not FAILS else f"{len(FAILS)} 项失败: {FAILS}"))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
