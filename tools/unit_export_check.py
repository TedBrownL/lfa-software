"""验证温度单位（°C / K）贯穿全链路：结论 md、导出图、界面。

为什么需要它：``build_conclusion`` 曾经收下 ``unit`` 参数却完全没用，
于是界面选了 K、导出的「实验结论.md」里仍写 °C——两处对不上，而且
只看界面发现不了（要打开 zip 才看得见）。这条检查把「单位真的传到底」
变成可执行的断言。

判据：
  1. 两种单位下，峰点表与冷态基线的单位符号与所选一致；
  2. K 的数值 = °C 的数值 + 273.15（容差 0.01，来自两位小数舍入）；
  3. 温升幅度 Δθ 是温差，**两种单位下数值必须相同**。
"""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lfa import experiment as ex
from lfa.experiment import ExperimentConfig
from lfa.result_export import export_result

_fail: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(("  PASS  " if ok else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not ok:
        _fail.append(name)


def synth():
    """两个尖峰，峰温升约 1.7 °C —— 足够过判据，又便于人眼核对。"""
    fs = 6500.0
    t = np.arange(int(10 * fs)) / fs - 0.5
    y = np.full(t.size, 25.0)
    for k in range(2):
        t0 = 2.0 + k * 2.5
        m = t >= t0
        y[m] += 1.8 * np.exp(-(t[m] - t0) / 0.6)
    return t, y + np.random.default_rng(3).normal(0, 0.05, t.size)


def read_md(zip_path: str) -> str:
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.endswith(".md")][0]
        return z.read(name).decode("utf-8")


def table_row(md: str, key: str) -> str | None:
    for ln in md.splitlines():
        if ln.startswith(f"| {key}") and ln.count("|") >= 3:
            return ln
    return None


def number_in(row: str) -> float:
    """取该行最后一个纯数字（跳过 | 与单位）。"""
    for tok in reversed(row.strip().strip("|").split("|")):
        tok = tok.strip()
        try:
            return float(tok.split()[0])
        except (ValueError, IndexError):
            continue
    raise ValueError(f"该行取不到数字：{row}")


def main() -> int:
    print("=" * 72)
    print("温度单位全链路：°C / K")
    print("=" * 72)

    t, y = synth()
    cfg = ExperimentConfig(pulse_count=2, pulse_width_s=0.1, material="不锈钢",
                           radius_mm=10.0, thickness_mm=0.5, laser_power_w=10.0)
    res = ex.analyze(t, y, cfg)
    check(res.ok, "合成数据能分析出峰", res.reason if not res.ok else "")

    md = {}
    for unit in ("C", "K"):
        out = os.path.join(tempfile.gettempdir(), f"lfa_unit_{unit}.zip")
        export_result(out, cfg, res, t, y, unit, smooth_level=0.5,
                      thermal=ex.compute_thermal(cfg, t, y))
        md[unit] = read_md(out)
        print(f"  ── unit={unit} ──")
        for ln in md[unit].splitlines():
            if ln.startswith("| M") or "冷态基线" in ln or "峰值温升" in ln:
                print("     " + ln)

    # 1) 单位符号
    for unit, want in (("C", "°C"), ("K", "K")):
        rows = [ln for ln in md[unit].splitlines()
                if ln.startswith("| M") and ln.count("|") == 4]
        check(bool(rows), f"{want}：峰点表存在")
        check(all(r.rstrip().endswith(f"{want} |") for r in rows),
              f"{want}：峰点单位正确")
        base = table_row(md[unit], "冷态基线")
        check(base is not None and base.rstrip().endswith(f"{want} |"),
              f"{want}：冷态基线单位正确", (base or "").strip())

    # 2) 数值换算
    pc = number_in(table_row(md["C"], "冷态基线") or "")
    pk = number_in(table_row(md["K"], "冷态基线") or "")
    check(abs((pk - pc) - 273.15) < 0.02, "K = °C + 273.15",
          f"{pc:.3f} -> {pk:.3f}（差 {pk - pc:.3f}）")

    peak_c = [number_in(r) for r in md["C"].splitlines()
              if r.startswith("| M") and r.count("|") == 4]
    peak_k = [number_in(r) for r in md["K"].splitlines()
              if r.startswith("| M") and r.count("|") == 4]
    if peak_c and len(peak_c) == len(peak_k):
        diffs = [b - a for a, b in zip(peak_c, peak_k)]
        check(all(abs(d - 273.15) < 0.02 for d in diffs),
              "各峰点温度 K = °C + 273.15",
              "、".join(f"{d:.2f}" for d in diffs))
    else:
        check(False, "两侧峰点数一致")

    # 3) 温升幅度是温差，不换算
    dc = number_in(table_row(md["C"], "峰值温升") or "")
    dk = number_in(table_row(md["K"], "峰值温升") or "")
    check(abs(dc - dk) < 1e-9, "温升幅度 Δθ 不随单位变化",
          f"{dc:.3f} vs {dk:.3f}")

    print()
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
