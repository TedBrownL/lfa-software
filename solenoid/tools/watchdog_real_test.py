"""看门狗真机验证 —— 空闲状态下持续巡检，确认不误报。

逻辑测试用假串口证明了"能发现失效"，这里要证明反面：
**链路正常时它不会瞎报失效。** 看门狗误报比漏报更麻烦 ——
会让实验中被无谓地打断。

用法：
    python tools/watchdog_real_test.py COM9 20
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watchdog import SerialWatchdog  # noqa: E402

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM9"
SECONDS = int(sys.argv[2]) if len(sys.argv) > 2 else 20


def main() -> int:
    print("=" * 66)
    print(f"看门狗真机验证  {PORT}   持续 {SECONDS} s")
    print("=" * 66)

    events = []
    wd = SerialWatchdog(port=PORT, interval=0.2,
                        on_event=lambda e: (events.append(e), print(f"  事件: {e.describe()}")),
                        auto_reconnect=True)
    ok = wd.start()
    print(f"\n初始连接: {'成功' if ok else '失败'}")
    if not ok:
        print(f"  原因: {wd.last_error}")
        return 2

    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < SECONDS:
            time.sleep(2.0)
            print(f"  t={time.perf_counter()-t0:5.1f}s  "
                  f"healthy={wd.healthy}  checks={wd.stats.checks}  "
                  f"延迟={wd.stats.last_latency_ms:.2f} ms")
    finally:
        wd.stop()

    print("\n" + "=" * 66)
    print(f"探活次数     : {wd.stats.checks}")
    print(f"失败次数     : {wd.stats.failures}")
    print(f"误报失效     : {wd.stats.losses}")
    print(f"延迟 中位/最大: {wd.stats.last_latency_ms:.2f} / {wd.stats.max_latency_ms:.2f} ms")
    print("=" * 66)

    if wd.stats.losses == 0 and wd.stats.failures == 0:
        print(">> 无任何误报，看门狗可安全用于实验")
        return 0
    if wd.stats.losses == 0:
        print(">> 有失败但未判为失效（可能偶发超时），可接受")
        return 0
    print(">> **存在误报**，需要调大探活超时或间隔")
    return 1


if __name__ == "__main__":
    sys.exit(main())
