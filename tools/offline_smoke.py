"""无硬件冒烟测试：不接 USB 时主界面能正常启动，各按钮不崩。

为什么需要它：中期汇报前电脑不在实验室（没插任何 USB）。这时最容易
暴露的是"只有接了设备才走的路径"——例如 ``_signal_state`` 为 ``None``
时 ``_sync_avg_spinbox`` 直接下标它，点一下「应用平均时间」就抛
``TypeError``（本轮修掉的就是这个）。这类崩溃在实验室里测不出来。

判据：
  1. 窗口能建起来、事件循环能跑；
  2. 曲线区占窗口宽度 > 55%（两栏固定宽，窗口放大时宽度应给曲线）；
  3. 设备状态栏明确显示"未连接设备"，而不是空白或旧值；
  4. 九个按钮/交互逐个点一遍，全部不抛异常。

用法：
    QT_QPA_PLATFORM=offscreen python tools/offline_smoke.py
"""

from __future__ import annotations

import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                    # noqa: E402

import lfa.main_window as mw                                  # noqa: E402

_fail: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(("  PASS  " if ok else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not ok:
        _fail.append(name)


def main() -> int:
    # 无人值守：任何模态框都会永久阻塞，统一改成静默返回
    mw.QMessageBox.warning = staticmethod(lambda *a, **k: mw.QMessageBox.Ok)
    mw.QMessageBox.critical = staticmethod(lambda *a, **k: mw.QMessageBox.Ok)
    mw.QMessageBox.information = staticmethod(lambda *a, **k: mw.QMessageBox.Ok)
    mw.QMessageBox.question = staticmethod(lambda *a, **k: mw.QMessageBox.Yes)

    app = QApplication([])
    win = mw.MainWindow()
    win.show()
    for _ in range(20):
        app.processEvents()

    print("=" * 72)
    print("无硬件冒烟：主界面的基本要素与按钮")
    print("=" * 72)

    ratio = win.plot.width() / max(win.width(), 1)
    print(f"窗口 {win.width()}x{win.height()}，曲线 {win.plot.width()} px"
          f"（占 {ratio:.1%}）")
    check(ratio > 0.55, "曲线区占窗口宽度 > 55%", f"{ratio:.1%}")

    print(f"设备状态栏：{win.lbl_sig.text()!r}")
    # 这条不能写死"必须显示未连接"：跑测试的机器可能正插着测温仪，
    # 那时状态栏显示的是真实设置（"平均 1 ms … 适合 LFA 测量"），
    # 同样是对的。真正要守的是**不许空白**，以及两种情形各自有明确措辞。
    sig = win.lbl_sig.text().strip()
    check(bool(sig) and ("未连接" in sig or "设备当前" in sig),
          "设备状态栏有明确提示（未连接 / 设备当前），不是空白", sig
          .replace("\n", " ")[:46])

    cases = [
        ("应用平均时间", win._apply_avg_value),
        ("设为 1ms + 关保持", win._apply_lfa_setup),
        ("刷新串口", win._on_rescan),
        ("清空曲线", win._clear),
        ("开始实验（无设备）", win._start_experiment),
        ("结束实验（空闲态）", win._stop_experiment),
        ("连接电磁铁（无设备）", win._on_trig_connect),
        ("单位切到 K", lambda: (win.cb_unit.setCurrentIndex(1),
                             app.processEvents())),
        ("跨度切到全览", lambda: (win.cb_span.setCurrentIndex(4),
                              app.processEvents())),
    ]
    for name, fn in cases:
        try:
            fn()
            app.processEvents()
            check(True, name)
        except Exception as exc:                                # noqa: BLE001
            check(False, name, f"{type(exc).__name__}: {exc}")
            traceback.print_exc()

    win.close()
    print()
    if _fail:
        print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
