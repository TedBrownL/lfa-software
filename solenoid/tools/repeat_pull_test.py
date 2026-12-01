"""连续多次短脉冲，每次动作后立刻检测端口是否还活着。

目的：单次动作成功不能证明"不用续流二极管"。电感关断尖峰是否打穿 CH340
取决于断开相位与电流，有随机性。连发是让隐患暴露出来的办法。

安全约束：
  * 次数与脉宽由参数给，默认 5 次 × 100 ms（线圈短时工作制，间隔 1.5 s）；
  * **全程复用同一条串口连接**，不关闭重开——重开会拉 DTR 复位单片机，
    既清掉 pulseCount，也会多一次不确定的上电瞬间；
  * 任何一次动作失败立即停手，不再继续（避免在已受损的端口上硬打）；
  * 结束时一定发 STOP，确保继电器回到断电状态。

用法：
    python tools/repeat_pull_test.py COM9 5 100 1.5
"""

import sys
import time

import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM9"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
ON_MS = int(sys.argv[3]) if len(sys.argv) > 3 else 100
GAP_S = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
BAUD = 115200


def readline(s, timeout=1.0):
    dl = time.perf_counter() + timeout
    while time.perf_counter() < dl:
        try:
            ln = s.readline().decode("utf-8", "replace").strip()
        except Exception as exc:
            return f"__EXC__ {type(exc).__name__}: {str(exc)[:80]}"
        if ln:
            return ln
    return ""


def main() -> int:
    print("=" * 70)
    print(f"连发动作测试  {PORT}   {N} 次 × {ON_MS} ms   间隔 {GAP_S} s")
    print("=" * 70)

    try:
        s = serial.Serial(PORT, BAUD, timeout=0.8)
    except Exception as exc:
        print(f"打不开端口: {type(exc).__name__}: {str(exc)[:100]}")
        return 2

    time.sleep(1.8)                     # 等 DTR 复位后固件启动
    s.reset_input_buffer()

    rtts, durs = [], []
    dead_at = None

    try:
        for i in range(1, N + 1):
            s.reset_input_buffer()
            t_send = time.perf_counter()
            try:
                s.write(f"PULL {ON_MS}\n".encode())
                s.flush()
            except Exception as exc:
                print(f"  #{i} 写失败: {type(exc).__name__}: {str(exc)[:80]}")
                dead_at = i
                break

            ack_t = None
            dur = None
            failed = False
            dl = time.perf_counter() + ON_MS / 1000.0 + 3.0
            while time.perf_counter() < dl:
                ln = readline(s, 0.5)
                if not ln:
                    continue
                if ln.startswith("__EXC__"):
                    print(f"  #{i} 读失败: {ln[8:]}")
                    failed = True
                    break
                if ln.startswith("ACK"):
                    ack_t = (time.perf_counter() - t_send) * 1000
                elif ln.startswith("DONE"):
                    for tok in ln.split():
                        if tok.startswith("dur_us="):
                            dur = int(tok[7:]) / 1000.0
                    break
                elif ln.startswith("ERR") or ln.startswith("ABORT"):
                    print(f"  #{i} 板子报错: {ln}")
                    failed = True
                    break

            if failed:
                dead_at = i
                break

            if ack_t is None or dur is None:
                print(f"  #{i} 没收到完整回执（ACK={ack_t}, dur={dur}）")
                dead_at = i
                break

            rtts.append(ack_t)
            durs.append(dur)
            print(f"  #{i}  OK   命令→ACK {ack_t:5.1f} ms   "
                  f"板载脉宽 {dur:7.2f} ms  (误差 {dur - ON_MS:+.2f})")

            if i < N:
                time.sleep(GAP_S)

        # 无论成败都确保断电。端口若已死，这里会抛异常——
        # 必须吞掉，否则会盖住"第几次失效"这个关键信息。
        try:
            s.reset_input_buffer()
            s.write(b"STOP\n")
            s.flush()
            for _ in range(4):
                ln = readline(s, 0.8)
                if ln:
                    print(f"  收尾: {ln}")
                if ln.startswith("ACK") or ln.startswith("ERR") or ln.startswith("RETRACT"):
                    break
        except Exception as exc:
            print(f"  收尾: 端口已失效，无法发 STOP（{type(exc).__name__}）")
            print("        注：脉宽由单片机 micros() 计时，线圈已按时断电")

    finally:
        try:
            s.close()
        except Exception:
            pass

    print("\n" + "=" * 70)
    done = len(durs)
    print(f"完成 {done}/{N} 次")
    if rtts:
        rtts_s = sorted(rtts)
        print(f"命令→ACK  中位 {sorted(rtts)[len(rtts)//2]:.1f} ms   "
              f"最小 {min(rtts):.1f}   最大 {max(rtts):.1f}")
        print(f"板载脉宽  中位 {sorted(durs)[len(durs)//2]:.2f} ms   "
              f"最大偏差 {max(abs(d - ON_MS) for d in durs):.3f} ms")
    if dead_at:
        print(f"\n>> 第 {dead_at} 次动作后端口失效 —— 与无二极管时的尖峰损伤一致。")
        print("   结论：必须加续流二极管，否则不能用于正式实验。")
    else:
        print("\n>> 全部动作后端口存活。")
    print("=" * 70)
    return 0 if dead_at is None else 1


if __name__ == "__main__":
    sys.exit(main())
