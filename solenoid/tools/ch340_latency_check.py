"""查 CH340 串口的 LatencyTimer（驱动读缓冲定时）。

Windows 的 USB-SERIAL CH340 驱动有个 "Latency Timer" 参数（单位 ms），
决定驱动把收到的字节攒多久才交给上层。它直接叠加在每次往返延迟上：
latency=16 时，单次 PING 往返就会稳定多出 16 ms。

只读，不修改任何注册表项。
"""

import subprocess

KEY = r"HKLM\SYSTEM\CurrentControlSet\Enum\USB"
VID_PID = "VID_1A86&PID_7523"

r = subprocess.run(
    ["reg", "query", rf"{KEY}\{VID_PID}", "/s"],
    capture_output=True, text=True, encoding="mbcs", errors="replace",
)
text = r.stdout
print("=== 检索 CH340 设备参数 ===")
print("返回码:", r.returncode)

lines = text.splitlines()
show = False
for ln in lines:
    s = ln.strip()
    if "Device Parameters" in s:
        show = True
    if show:
        print(ln)
    if show and s == "":
        show = False
if "LatencyTimer" not in text:
    print("\n(未找到 LatencyTimer 项 —— 说明用的是驱动默认值)")
