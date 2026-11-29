"""单次短脉冲动作测试 + 动作前后端口健康检查。

风险控制：
  * 只发一次，不连发、不循环；
  * 脉宽默认 50 ms（比固件默认 100 ms 更保守，线圈能量减半）；
  * 动作后立刻关端口、重开、PING，判断端口是否被尖峰打死；
  * 全程打印固件回报的板载时间戳，用于确认脉宽真实值。

用法：
    python tools/single_pull_test.py COM9 50
"""

import sys
import time

import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM9"
ON_MS = int(sys.argv[2]) if len(sys.argv) > 2 else 50
BAUD = 115200


def open_port(tag: str):
    try:
        s = serial.Serial(PORT, BAUD, timeout=0.8)
        print(f"  [{tag}] 打开成功")
        return s
    except Exception as exc:
        print(f"  [{tag}] 打不开: {type(exc).__name__}: {str(exc)[:100]}")
        return None


def readline(s, timeout=1.5):
    dl = time.perf_counter() + timeout
    while time.perf_counter() < dl:
        ln = s.readline().decode("ascii", "replace").strip()
        if ln:
            return ln
    return ""


def health(tag: str) -> bool:
    """关端口再重开并 PING，判断端口是否还活着。"""
    s = open_port(tag)
    if s is None:
        return False
    try:
        time.sleep(1.6)          # 等 DTR 复位后的 READY
        s.reset_input_buffer()
        s.write(b"PING\n")
        s.flush()
        for _ in range(4):
            ln = readline(s, 1.0)
            if ln.startswith("PONG"):
                print(f"  [{tag}] PING -> {ln}")
                s.close()
                return True
            if ln:
                print(f"  [{tag}] 收到: {ln}")
        print(f"  [{tag}] 没有 PONG")
    except Exception as exc:
        print(f"  [{tag}] 读失败: {type(exc).__name__}: {str(exc)[:100]}")
    try:
        s.close()
    except Exception:
        pass
    return False


def main() -> int:
    print("=" * 66)
    print(f"单次动作测试  {PORT}  脉宽 {ON_MS} ms")
    print("=" * 66)

    print("\n[1] 动作前健康检查（重开端口）")
    if not health("动作前"):
        print("\n端口本来就不健康，先重插 USB，不要动作。")
        return 2

    # 用同一根连接发动作，避免重开端口引入 DTR 复位干扰
    print(f"\n[2] 发送 PULL {ON_MS} —— 请盯住电磁铁")
    s = open_port("动作")
    if s is None:
        return 2
    try:
        time.sleep(1.8)
        s.reset_input_buffer()

        s.write(b"STATE\n")
        s.flush()
        for _ in range(4):
            ln = readline(s, 1.0)
            if ln.startswith("STATE"):
                print(f"  动作前状态: {ln}")
                break

        s.reset_input_buffer()
        t_send = time.perf_counter()
        s.write(f"PULL {ON_MS}\n".encode())
        s.flush()

        ack_seen = False
        got_done = False
        dl = time.perf_counter() + max(3.0, ON_MS / 1000.0 + 3.0)
        while time.perf_counter() < dl:
            ln = readline(s, 0.5)
            if not ln:
                continue
            if ln.startswith("ACK") and not ack_seen:
                ack_seen = True
                print(f"  ACK        : {ln}   (命令→ACK {(time.perf_counter()-t_send)*1000:.1f} ms)")
            elif ln.startswith("DONE"):
                got_done = True
                print(f"  DONE       : {ln}")
                break
            elif ln.startswith("ERR") or ln.startswith("ABORT"):
                print(f"  !! {ln}")
                break
            else:
                print(f"  其他       : {ln}")

        if not got_done:
            print("  !! 没收到 DONE —— 动作可能没完成，或端口在动作中失效")
    finally:
        try:
            s.close()
        except Exception:
            pass

    print("\n[3] 动作后健康检查（关键：判断端口是否被尖峰打死）")
    time.sleep(0.5)
    ok = health("动作后")

    print("\n" + "=" * 66)
    if ok:
        print("端口存活 —— 这次动作没有打坏 CH340")
    else:
        print("端口已失效（error 31 类）—— 与上次一致，必须加续流二极管")
    print("=" * 66)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
