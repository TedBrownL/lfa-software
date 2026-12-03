"""检查导出的 curve.png 是否真的画了东西（不靠肉眼）。

判据：
1. 尺寸符合要求；
2. 画面不是纯白（有曲线像素）；
3. 红色曲线像素占比在合理范围（说明曲线存在且不糊满）；
4. 蓝色标记像素存在（峰点标记）；
5. 深色像素存在（区间标注线/坐标轴）。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtGui import QImage


def load_rgb(path):
    img = QImage(path)
    if img.isNull():
        raise SystemExit(f"无法读取 {path}")
    img = img.convertToFormat(QImage.Format.Format_RGB32)
    w, h = img.width(), img.height()
    stride = img.bytesPerLine()
    # 必须 copy：bits() 指向 QImage 内部缓冲，图片对象一旦释放就成了野指针
    buf = img.bits()
    arr = np.frombuffer(bytes(buf), dtype=np.uint8,
                        count=stride * h).reshape(h, stride // 4, 4)[:, :w, :3]
    # Format_RGB32 在 x86 上是 0xAARRGGBB 存进 uint32，按字节读出来是
    # **B G R A** 的顺序（小端）。不翻转会把红当成蓝——曾经因此误报
    # "红色曲线像素太少"。
    return np.ascontiguousarray(arr[:, :, ::-1].copy())


def _render_sample() -> str:
    """没有给路径时自己生成一张（打进临时目录，不污染 data/）。

    早先默认读 ``data/_vizcheck.png``，而那个文件从来没有任何脚本产出过，
    于是这条自检永远是 FAIL。自检脚本不该依赖一个没人写的中间文件。
    """
    import tempfile

    from lfa import experiment as ex
    from lfa.experiment import ExperimentConfig
    from lfa.result_export import _render_png

    fs = 6500.0
    t = np.arange(int(10 * fs)) / fs - 0.5
    y = np.full(t.size, 25.0)
    for k in range(2):
        t0 = 2.0 + k * 2.5
        m = t >= t0
        y[m] += 1.8 * np.exp(-(t[m] - t0) / 0.6)
    y = y + np.random.default_rng(3).normal(0, 0.05, t.size)
    cfg = ExperimentConfig(pulse_count=2, pulse_width_s=0.1, material="不锈钢")
    res = ex.analyze(t, y, cfg)
    if res.window is not None:
        keep = (t >= res.window[0]) & (t <= res.window[1])
        t, y = t[keep], y[keep]
    out = os.path.join(tempfile.gettempdir(), "lfa_check_png.png")
    with open(out, "wb") as fh:
        fh.write(_render_png(t, y, res, "C", 0.5, cfg))
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else _render_sample()
    expect_marks = "--no-peaks" not in sys.argv
    print(f"检查 {path}")
    a = load_rgb(path)
    h, w, _ = a.shape
    print(f"尺寸 {w}x{h}")

    r = a[:, :, 0].astype(int)
    g = a[:, :, 1].astype(int)
    b = a[:, :, 2].astype(int)

    white = (r > 245) & (g > 245) & (b > 245)
    red = (r > 120) & (r - g > 60) & (r - b > 60)
    blue = (b > 120) & (b - r > 50) & (b - g > 30)
    dark = (r < 110) & (g < 110) & (b < 110)

    print(f"白底占比 {white.mean():.3f}")
    print(f"红色像素 {int(red.sum())} ({red.mean()*100:.3f}%)")
    print(f"蓝色像素 {int(blue.sum())} ({blue.mean()*100:.3f}%)")
    print(f"深色像素 {int(dark.sum())} ({dark.mean()*100:.3f}%)")

    ok = True
    if w < 800 or h < 400:
        print("FAIL 尺寸过小")
        ok = False
    if white.mean() > 0.995:
        print("FAIL 几乎全白，没画上东西")
        ok = False
    if red.sum() < 2000:
        print("FAIL 红色曲线像素太少")
        ok = False
    if expect_marks:
        if blue.sum() < 100:
            print("FAIL 看不到蓝色峰点标记")
            ok = False
    else:
        # 异常实验本来就没有峰点，蓝色标记为 0 才是对的
        print("（异常实验：不要求蓝色峰点）")
    if dark.sum() < 300:
        print("FAIL 看不到深色标注线/坐标轴")
        ok = False
    print("PASS" if ok else "有问题")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
