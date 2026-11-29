"""只读：查 CH340 设备当前状态与最近到达时间。

用来判断端口是「死在原地」还是「重新枚举过」：
  * LastArrivalDate 早于出错时刻 → 死在原地，未重新枚举（典型 error 31）
  * Status=OK 但打不开 → 驱动栈/数据管道问题，不是芯片烧毁

不修改任何内容。
"""

import subprocess

BASE = r"HKLM\SYSTEM\CurrentControlSet\Enum\USB\VID_1A86&PID_7523"

r = subprocess.run(
    ["reg", "query", BASE, "/s"],
    capture_output=True, text=True, encoding="mbcs", errors="replace",
)
print("返回码:", r.returncode)
print(r.stdout)
