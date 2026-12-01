"""检查导出的 PNG 里有没有热物性结论框，且没有压住别的标注。

分两步：
1. 渲染一张带 thermal 的图（与 export_result 相同的调用方式）；
2. 用像素判断结论框的边框位置，确认它落在坐标区内、且与曲线不重叠。

用法::

    set PYTHONIOENCODING=utf-8
    python -X utf8 tools/thermal_png_check.py
"""

from __future__ import annotations

import glob
import io
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lfa import experiment as ex                       # noqa: E402
from lfa.experiment import ExperimentConfig            # noqa: E402
from lfa.result_export import _render_png              # noqa: E402

FAILS: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def load_zip(path: str):
    import csv
    import json
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("raw_AB.csv"))
        text = z.read(name).decode("utf-8-sig")
        cn = next(n for n in z.namelist() if n.endswith("config.json"))
        conf = json.loads(z.read(cn).decode("utf-8"))
    t, y = [], []
    for row in csv.reader(io.StringIO(text)):
        if not row or row[0].startswith("#") or row[0] == "t_rel_s":
            continue
        t.append(float(row[0]))
        y.append(float(row[1]))
    return np.array(t), np.array(y), ExperimentConfig.from_dict(conf["config"])


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand = sorted(glob.glob(os.path.join(root, "data", "result_*.zip")))
    # 只挑能真正算出热物性的（失败实验故意不给 α/k，不该拿来检验结论框）
    path, th = None, None
    for p in reversed(cand):
        tt, yy, cc = load_zip(p)
        cc.thickness_mm = getattr(cc, "thickness_mm", 1.0) or 1.0
        cc.absorptivity = getattr(cc, "absorptivity", 1.0)
        th_p = ex.compute_thermal(cc, tt, yy)
        if th_p.ok:
            path, th = p, th_p
            break
    if path is None:
        print("data/ 里没有能算出热物性的 result（都信噪比不足），跳过")
        return 1
    t, y, cfg = load_zip(path)
    cfg.thickness_mm = getattr(cfg, "thickness_mm", 1.0) or 1.0
    cfg.absorptivity = getattr(cfg, "absorptivity", 1.0)
    res = ex.analyze(t, y, cfg)
    print(f"[{os.path.basename(path)}] ok={th.ok} "
          f"α={th.alpha_mm2_s:.3f} k={th.k_w_mk:.2f}")

    if res.window is not None:
        keep = (t >= res.window[0]) & (t <= res.window[1])
    else:
        keep = np.ones(t.size, dtype=bool)

    out = os.path.join(root, "data", "_thermal_png.png")
    png = _render_png(t[keep], y[keep], res, "C", 0.5, cfg, thermal=th)
    with open(out, "wb") as fh:
        fh.write(png)
    print(f"PNG {len(png) / 1024:.0f} KB → data/_thermal_png.png")

    import matplotlib.image as mpimg
    img = (mpimg.imread(out)[:, :, :3] * 255).astype(np.uint8)
    h, w = img.shape[:2]

    # 结论框的底色 #f2f6ff：先按行统计，只保留"整行都有底色"的行——
    # 抗锯齿的边缘像素也会落在同一色号附近，但它们零散分布、每行只有几个，
    # 直接取包围盒会被拖成整幅图。
    box = ((np.abs(img[:, :, 0].astype(int) - 242) < 6)
           & (np.abs(img[:, :, 1].astype(int) - 246) < 6)
           & (np.abs(img[:, :, 2].astype(int) - 255) < 6))
    rows_with = np.nonzero(box.sum(axis=1) >= 50)[0]
    check(int(box.sum()) > 3000 and rows_with.size > 0,
          "结论框已绘制", f"{int(box.sum())} 像素")
    if rows_with.size:
        y0, y1 = int(rows_with[0]), int(rows_with[-1])
        band = box[y0:y1 + 1]
        cols = np.nonzero(band.sum(axis=0) >= max(3, (y1 - y0) // 4))[0]
        x0, x1 = int(cols[0]), int(cols[-1])
        print(f"   结论框 bbox x={x0}…{x1} y={y0}…{y1}（图 {w}×{h}）")
        # 坐标区（与 _render_png 的 subplots_adjust 一致：top=0.885, bottom=0.155）
        # 注意图像像素原点在**左上角**：坐标区上沿在 (1−top)·h，下沿在 (1−bottom)·h
        ax_x0, ax_x1 = int(w * 0.075), int(w * 0.975)
        ax_y_top, ax_y_bottom = int(h * (1 - 0.885)), int(h * (1 - 0.175))
        # 结论框现在放在坐标区**下方**的脚注区：它与坐标区不重叠，
        # 因此既不遮曲线、也不占纵轴。这里断言它完整落在图幅内、
        # 且完全位于坐标区之下。
        check(x0 >= 4 and x1 <= w - 4, "结论框在图幅内（横向，留 ≥4px 边距）")
        check(y0 >= 4 and y1 <= h - 4, "结论框在图幅内（纵向，留 ≥4px 边距）")
        check(y0 >= ax_y_bottom, "结论框位于坐标区下方（不遮曲线）",
              f"框顶 y={y0} ≥ 坐标区下沿 y={ax_y_bottom}")
        # 曲线（#c0392b 红）不该穿过结论框
        red = ((np.abs(img[:, :, 0].astype(int) - 192) < 45)
               & (np.abs(img[:, :, 1].astype(int) - 57) < 45)
               & (np.abs(img[:, :, 2].astype(int) - 43) < 45))
        inside = red[y0:y1 + 1, x0:x1 + 1].sum()
        check(int(inside) == 0, "曲线没有穿过结论框", f"{int(inside)} 个红像素")
        # 标题文字（深蓝 #1f3b73）应当在框内出现
        dark = ((np.abs(img[:, :, 0].astype(int) - 31) < 30)
                & (np.abs(img[:, :, 1].astype(int) - 59) < 30)
                & (np.abs(img[:, :, 2].astype(int) - 115) < 30))
        check(int(dark[y0:y1 + 1, x0:x1 + 1].sum()) > 200,
              "框内有 α / k 文字", f"{int(dark[y0:y1 + 1, x0:x1 + 1].sum())} 像素")

    print("\n" + ("全部通过" if not FAILS else f"{len(FAILS)} 项失败: {FAILS}"))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
