"""验证 pnputil /restart-device 能否在不拔插的情况下复位 CH340。

这是"软件层恢复端口"最直接的手段：如果它有效，端口失效后可以
在程序里自动调用它恢复，而不需要人工拔插 USB。

安全性：restart-device 只是让 Windows 重新初始化该 USB 设备节点，
不改驱动、不改注册表、不影响其他设备。失败也只是返回错误码。

用法：
    python tools/soft_reset_test.py [COM9]
"""

import subprocess
import sys
import time

import serial
import serial.tools.list_ports

INSTANCE = r"USB\VID_1A86&PID_7523\7&2E3FCB7B&0&1"


def find_ch340():
    return [x for x in serial.tools.list_ports.comports()
            if "CH340" in (x.description or "")]


def try_open(port):
    try:
        s = serial.Serial(port, 115200, timeout=0.5)
        s.close()
        return True, "OK"
    except Exception as exc:
        return False, str(exc)[-70:]


def main() -> int:
    port = sys.argv[1] if len(sys.argv) > 1 else "COM9"

    print("=" * 62)
    print("软件复位 CH340 测试")
    print("=" * 62)

    print(f"\n[1] 复位前：{port}")
    ok, msg = try_open(port)
    print(f"    打开: {'OK' if ok else '失败 — ' + msg}")
    if not ok:
        print("    （复位前就打不开，正好可以测它能否救回来）")

    print(f"\n[2] 执行 pnputil /restart-device")
    print(f"    实例: {INSTANCE}")
    r = subprocess.run(
        ["pnputil", "/restart-device", INSTANCE, "/force"],
        capture_output=True, text=True, encoding="mbcs", errors="replace",
    )
    print(f"    返回码: {r.returncode}")
    for ln in (r.stdout or "").splitlines():
        if ln.strip():
            print(f"    | {ln.strip()}")
    if r.stderr.strip():
        print(f"    stderr: {r.stderr.strip()[:300]}")

    # 等 Windows 重新枚举
    print("\n[3] 等待重新枚举（最多 15 s）")
    deadline = time.perf_counter() + 15
    found = None
    while time.perf_counter() < deadline:
        time.sleep(1.0)
        c = find_ch340()
        if c:
            found = c[0]
            break
    if found:
        print(f"    找到: {found.device}  {found.description}")
    else:
        print("    15 s 内没找到 CH340")

    print("\n[4] 复位后打开端口")
    if found:
        ok2, msg2 = try_open(found.device)
        print(f"    {found.device} 打开: {'OK' if ok2 else '失败 — ' + msg2}")
        if ok2:
            # 顺手确认固件还活着
            try:
                s = serial.Serial(found.device, 115200, timeout=1.0)
                time.sleep(1.8)
                s.reset_input_buffer()
                s.write(b"PING\n")
                s.flush()
                for _ in range(4):
                    ln = s.readline().decode("utf-8", "replace").strip()
                    if ln.startswith("PONG"):
                        print(f"    固件: {ln}")
                        break
                s.close()
            except Exception as exc:
                print(f"    PING 失败: {str(exc)[-70:]}")
    else:
        ok2 = False

    print("\n" + "=" * 62)
    print("pnputil restart-device 可用" if ok2 else "restart-device 未能恢复端口")
    print("=" * 62)
    return 0 if ok2 else 1


if __name__ == "__main__":
    sys.exit(main())
