"""试试现在能不能打开 COM9 并与固件握手。

只做连接 + 一次 PING + 一次 ID，不施加脉冲、不动电磁铁。
用来区分是"串口被占用/板子没响应"还是"界面卡住"。
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import serial                                                       # noqa: E402

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM9"

t0 = time.perf_counter()
try:
    ser = serial.Serial(PORT, 115200, timeout=0.3)
except Exception as exc:                                            # noqa: BLE001
    print(f"✗ 打不开 {PORT}: {type(exc).__name__}: {exc}")
    print("  若提示拒绝访问(5)，说明端口被别的程序占着——")
    print("  先完全退出 LFA 软件（不是最小化），或拔插 USB。")
    raise SystemExit(1)
print(f"✓ 打开 {PORT} 用了 {(time.perf_counter() - t0) * 1000:.0f} ms")

try:
    ser.reset_input_buffer()
    time.sleep(0.3)
    for cmd, want, tries in (("ID", "SOLENOID", 6), ("PING", "PONG", 6)):
        got = None
        for i in range(tries):
            ser.reset_input_buffer()
            ser.write((cmd + "\n").encode())
            ser.flush()
            dl = time.perf_counter() + 1.0
            while time.perf_counter() < dl:
                line = ser.readline()
                if not line:
                    continue
                text = line.decode("utf-8", "replace").strip()
                print(f"  << {text!r}")
                if want in text:
                    got = text
                    break
            if got:
                break
            print(f"  （第 {i + 1} 次没有 {want}，重试）")
        print(("✓ " if got else "✗ ") + f"{cmd} → {want}: {got}")
finally:
    try:
        ser.close()
    except Exception:                                               # noqa: BLE001
        pass
