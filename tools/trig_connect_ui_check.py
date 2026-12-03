"""复现「点连接电磁铁后一直卡在正在打开 COM9」。

用真机 COM9 走一遍界面路径：建 MainWindow → 调 _on_trig_connect() →
不断 processEvents 让后台线程跑完 → 检查按钮文字/可用状态。

只连接、不施加任何脉冲，电磁铁不会被驱动。
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication                        # noqa: E402

from lfa.main_window import MainWindow                            # noqa: E402

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM9"

app = QApplication.instance() or QApplication(sys.argv)
win = MainWindow()
win.show()
app.processEvents()


def pump(sec: float) -> None:
    """像真实界面那样跑事件循环（含 _on_refresh 定时器）。"""
    end = time.perf_counter() + sec
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.005)


# 选端口
idx = next((i for i in range(win.cb_trig_port.count())
            if win.cb_trig_port.itemData(i) == PORT), -1)
print(f"电磁铁下拉框：count={win.cb_trig_port.count()}  {PORT} 位于 index={idx}")
if idx < 0:
    for i in range(win.cb_trig_port.count()):
        print("   ", i, win.cb_trig_port.itemData(i), win.cb_trig_port.itemText(i))
    win.close()
    print(f"\nSKIP 没有 {PORT}：需插入 UNO 开发板才能跑这一项")
    raise SystemExit(2)
win.cb_trig_port.setCurrentIndex(idx)

print("\n点击「连接电磁铁」…")
win.btn_trig_connect.click()
print(f"  点击后立刻：按钮='{win.btn_trig_connect.text()}' "
      f"enabled={win.btn_trig_connect.isEnabled()} "
      f"label='{win.lbl_trig.text()}'")

pump(10.0)

st = win.trig.snapshot()
print("\n10 s 后：")
print(f"  链路状态  state={st['state']!r}  busy={st['busy']}")
print(f"  链路消息  {st['message']!r}")
print(f"  界面按钮  '{win.btn_trig_connect.text()}' "
      f"enabled={win.btn_trig_connect.isEnabled()}")
print(f"  界面标签  {win.lbl_trig.text()!r}")

ok = st["state"] == "ready"
ui_ok = ("正在打开" not in win.lbl_trig.text()
         and win.btn_trig_connect.isEnabled())
print()
print(("✓ 链路已就绪" if ok else "✗ 链路未就绪"))
print(("✓ 界面已跟上状态" if ui_ok else "✗ 界面停留在旧文字（这就是卡住的原因）"))

win.trig.close()
pump(0.3)
win.close()
raise SystemExit(0 if (ok and ui_ok) else 1)
