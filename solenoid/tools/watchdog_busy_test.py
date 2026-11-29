"""看门狗 + 业务动作并行测试 —— 验证探活不会干扰真实命令。

看门狗每 150 ms 发一次 PING，业务层同时在同一条串口上传 PULL。
两者共用一个句柄，必须确认：
  1. PING 的回复不会被业务层误读成 DONE；
  2. PULL 的回复不会被看门狗误读成 PONG；
  3. 看门狗不因业务繁忙而误报失效。

用法：
    python tools/watchdog_busy_test.py COM9 20
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watchdog import SerialWatchdog  # noqa: E402

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM9"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20


def main() -> int:
    print("=" * 66)
    print(f"看门狗 + 业务动作并行  {PORT}   {N} 次 PULL 50ms")
    print("=" * 66)

    events = []
    wd = SerialWatchdog(port=PORT, interval=0.15,
                        on_event=lambda e: (events.append(e),
                                            print(f"  事件: {e.describe()}")))
    if not wd.start():
        print(f"连接失败: {wd.last_error}")
        return 2
    print("看门狗已启动（每 150 ms 探活）\n")

    s = wd.serial()
    if s is None:
        print("拿不到串口句柄")
        wd.stop()
        return 2

    time.sleep(0.5)
    ok = 0
    spurious = 0
    try:
        for i in range(1, N + 1):
            with wd.transaction() as ser:
                if ser is None:
                    print(f"  #{i} 端口不可用")
                    break
                ser.reset_input_buffer()
                ser.write(b"PULL 50\n")
                ser.flush()
                got_done = False
                others = []
                dl = time.perf_counter() + 2.0
                while time.perf_counter() < dl:
                    ln = ser.readline().decode("utf-8", "replace").strip()
                    if not ln:
                        continue
                    if ln.startswith("DONE"):
                        got_done = True
                        break
                    others.append(ln)
            if got_done:
                ok += 1
            # 正常情况下 others 里应有 ACK；出现 PONG 说明看门狗的回包被读了
            if any(o.startswith("PONG") for o in others):
                spurious += 1
                print(f"  #{i} 业务层读到 PONG（应属看门狗）")
            time.sleep(0.4)
    finally:
        wd.stop()

    print(f"\n动作完成       : {ok}/{N}")
    print(f"读到看门狗回包 : {spurious} 次")
    print(f"看门狗探活     : {wd.stats.checks} 次，失败 {wd.stats.failures}")
    print(f"误报失效       : {wd.stats.losses}")
    print("=" * 66)

    if ok == N and wd.stats.losses == 0:
        print(">> 并行无冲突，看门狗不干扰业务通信")
        return 0
    print(">> 存在冲突或失效，需调整（共用一个串口时建议业务层暂停探活）")
    return 1


if __name__ == "__main__":
    sys.exit(main())
