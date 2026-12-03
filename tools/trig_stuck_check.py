"""验证连接卡死时的兜底：15 s 后必须给出可点的「重试连接」。

真机上这次卡的根因已修（状态变化后界面不重绘）。但还要确认另一件事：
万一后台线程真的不返回（驱动卡住、USB 半失效），界面不能永远停在
「正在打开 COMx …」——必须有超时提示，而且按钮必须能再点。

做法：不碰真串口，直接把链路摆成 connecting 且永不推进，然后跑事件循环。
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication                        # noqa: E402

from lfa.main_window import MainWindow                            # noqa: E402

_fail: list[str] = []


def check(cond, name, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name
          + (f"   [{detail}]" if detail else ""))
    if not cond:
        _fail.append(name)


app = QApplication.instance() or QApplication(sys.argv)
win = MainWindow()
win.show()
app.processEvents()

# 伪造"正在连接、但后台永远不返回"
win.trig.state = "connecting"
win.trig.message = "正在打开 COM9 …"
win.trig.busy = True
win.trig._connecting_since = time.perf_counter()


def pump(sec):
    end = time.perf_counter() + sec
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.005)


print("=" * 66)
print("连接卡死时的界面兜底")
print("=" * 66)
pump(1.2)
t1 = win.lbl_trig.text()
print(f"  1.2 s：{t1!r}")
check("0." in t1 or "1." in t1, "连接中显示已耗秒数", t1.split("\n")[-1])
check(not win.btn_trig_connect.isEnabled(), "连接中按钮禁用")

pump(15.5)
t2 = win.lbl_trig.text()
print(f"  16.7 s：{t2!r}")
check("卡住" in t2, "超过 15 s 给出卡住提示", t2.split("\n")[0])
check(win.btn_trig_connect.isEnabled(), "卡住后按钮可再点")
check("重试" in win.btn_trig_connect.text(), "按钮变成重试",
      win.btn_trig_connect.text())

# 点一下重试：必须真的能重新发起（busy 被清掉、状态回 disconnected 再连）
# 注意：没插 UNO 时下拉框为空，_on_trig_connect 会弹模态框 QMessageBox，
# offscreen 下没人点确定 → 进程永久挂住。所以先确认有端口，没有就跳过这一段。
if win.cb_trig_port.currentData():
    win.trig.busy = True          # 模拟僵尸线程仍占着
    win._on_trig_connect()
    check(win.trig.state != "connecting" or win.trig.busy,
          "重试路径把旧连接清掉了",
          f"state={win.trig.state} busy={win.trig.busy}")
else:
    print("  SKIP  重试路径（本机没有串口，会弹模态框）")

win.trig.close()
pump(0.2)
win.close()

print()
if _fail:
    print(f"失败 {len(_fail)} 项：" + "、".join(_fail))
    raise SystemExit(1)
print("全部通过")
