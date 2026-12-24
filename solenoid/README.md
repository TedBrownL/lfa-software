# 电磁铁（激光挡片）控制

UNO R3 → 继电器模块 → 推拉电磁铁。电脑通过 USB 串口发命令，
让挡片周期性地让开光路，从而给 CW 激光造出 LFA 需要的脉冲。

```
UNO R3 改进板  --D7-->  继电器 IN
                       继电器 COM/NO  --→  推拉电磁铁线圈（建议独立 5V/12V 电源）
                                电磁铁推杆  --→  遮光挡片
```

## 目录

| 文件 | 作用 |
|---|---|
| `firmware/solenoid_firmware/solenoid_firmware.ino` | 固件。脉宽由板子自己计时，每次动作回报板载时间戳 |
| `solenoid_demo.py` | 独立 demo：握手、单次推拉、连发、测延迟、定时开火 |
| `tools/firmware_sim.py` | 固件模拟器（复刻串口协议，无硬件时验证脚本用） |
| `tools/test_demo_sim.py` | 在模拟器上端到端跑 demo 的全部功能 |
| `tools/port_diag.py` | 串口诊断：定位 `SetCommState`/`WriteFile` 的失败点 |
| `tools/port_probe.py` | 更底层探测：PurgeComm / ClearCommError / 调制解调器状态 |
| `tools/port_probe2.py` | 非阻塞探测，第一版会挂在 ReadFile 上，用这个 |
| `tools/port_stability.py` | 分阶段测端口稳定性，区分「空闲死」和「动作死」 |
| `tools/ch340_power_check.py` | 查 CH340 的 USB 电源管理注册表项（只读） |

## 烧写

本机没装 Arduino IDE，用 D 盘独立安装的 arduino-cli（不占 C 盘）：

```bash
CLI=/d/Experiment/SOFTWARE/arduino-cli/arduino-cli.exe
CFG="D:\\Experiment\\SOFTWARE\\arduino-cli\\data\\arduino-cli.yaml"
BUILD="D:\\Experiment\\ChuangII\\LFA_Software\\solenoid\\firmware\\_build"

cd /d/Experiment/ChuangII/LFA_Software/solenoid/firmware
"$CLI" --config-file "$CFG" compile --fqbn arduino:avr:uno --build-path "$BUILD" solenoid_firmware
"$CLI" --config-file "$CFG" upload -p COM9 --fqbn arduino:avr:uno --build-path "$BUILD" solenoid_firmware
```

编译结果：7846 B / 32256 B（24%），全局变量 400 B / 2048 B（19%）。

## 用法

### 作为 LFA 软件的一部分（推荐）

主界面「实验配置 → 激光触发（电磁铁）」里选串口、点「连接电磁铁」，
之后「开始实验」会**自动**施加脉冲，并用板载时间戳确定时间零点。
零点换算、精度评估、脉冲状态都写在 `lfa/trigger.py` 里，不需要单独跑本目录脚本。

零点换算：`zero = board_us×1000 + offset`，
`offset = t_recv − board_us×1000 − RTT/2`（PING 7 次取中位数），
不确定度实测 ±0.05 ms 量级。

### 独立调试脚本

```bash
PY=D:/MINICONDA/envs/casimir/python.exe

$PY solenoid_demo.py --list                  # 列串口，认 CH340
$PY solenoid_demo.py --info                  # 握手 + 打印板子状态
$PY solenoid_demo.py --pull 100              # 单次推拉 100 ms
$PY solenoid_demo.py --train 5 100 900       # 连发 5 次，通 100 ms 断 900 ms
$PY solenoid_demo.py --latency 10            # 测 10 次"命令→动作"延迟
$PY solenoid_demo.py --settle                # 发 RETRACT 确保挡片复位
$PY solenoid_demo.py --polarity low          # 若继电器是低电平吸合
$PY solenoid_demo.py                         # 不给参数：交互菜单
```

## 串口协议

115200 8N1，一行一条命令（`\n` 结尾），回复也一行一条。
`ACK`/`DONE`/`FIRE` 里的 `t_us=` 是**板载 micros()**，LFA 软件拿它算时间零点，
不是仅供调试的附注。

| 命令 | 回复 | 说明 |
|---|---|---|
| `PING` | `PONG t_us=` | 探活 |
| `ID` | `SOLENOID v1.0 pin=7 max_ms=3000 polarity=...` | 认固件 |
| `STATE` | `STATE relay=... mode=... count=... t_us=` | 查状态 |
| `PULL <ms>` | `ACK PULL on_us= t_us=` → `DONE PULSE on_us= off_us= dur_us= idx=` | 单次推拉 |
| `HOLD` | `ACK HOLD t_us=` | 保持推出，直到 `RETRACT` 或热保护 |
| `RETRACT` / `STOP` | `RETRACT t_off_us= held_us=` | 立即断电 |
| `TRAIN <n> <on_ms> <off_ms>` | `ACK TRAIN ...` → n×(DONE PULSE) → `DONE TRAIN` | 连发 |
| `ARM <delay_ms> <on_ms>` | `ARMED delay_ms= t_us=` → `FIRE t_us=` | 定时开火 |
| `CFG POLARITY ACTIVE_LOW\|ACTIVE_HIGH` | `OK polarity=` | 改有效电平，不用重烧 |
| `CFG MAXON <ms>` | `OK max_ms=` | 改通电上限（10..10000） |
| `CFG DEFAULT <ms>` | `OK default_ms=` | 改默认脉宽 |

失败一律回 `ERR <原因>`，不会静默改参数。

## 三个设计要点

**1. 脉宽由板子计时，不由上位机掐表。**
USB 转串口的往返抖动在 1~10 ms，靠"发 PULL 再发 RETRACT"控制 100 ms
的脉宽会引入 10% 级误差。固件收到 `PULL 100` 后自己用 `micros()` 关断。

**2. 每次动作回报板载时间戳。**
`ACK`/`DONE`/`FIRE` 都带 `t_us=`（UNO 的 micros 时钟）。
上位机用它和自己的 `perf_counter` 做线性拟合，就能把"板子什么时候真的推了"
换算到测温数据的时间轴上——这是时间零点对齐的基础。

**3. 通电有上限，且拒绝而非截断。**
推拉电磁铁是短时工作制。请求超过 `max_ms`（默认 3000 ms）直接回
`ERR too_long`。静默截断会让实验数据在不知情的情况下失真。
另外 `service()` 里有一道硬保护：无论处于什么状态，通电超时立刻断电。

## 已知坑

**TRAIN 结束后不能马上发下一条命令。** 最后一个间隙（off）阶段板子仍是
TRAIN 态，此时发 `PULL` 会收到 `ERR busy`。脚本里已经等 `DONE TRAIN`
再返回；集成进 LFA 时也要照这个来。

**继电器极性。** 多数蓝色继电器模块是低电平吸合。若实测"平时吸合、
发命令才松开"，用 `--polarity low` 切，或 `CFG POLARITY ACTIVE_LOW`。

**电磁铁供电。** 不要从 UNO 的 5V 引脚取电驱动电磁铁——线圈冲击电流会让
USB 掉电、CH340 掉线。用独立电源。

**负载侧不要和 UNO 共地。** 继电器触点侧本身就是电气隔离的，这正是它比
MOSFET 方案省事的地方。把 12V 负极接到 UNO 的 GND，电磁铁那几安培电流
就会从这条地线走，直接干扰 UNO 和 USB。

**继电器 IN 必须接 D7。** 固件里 `PIN_RELAY = 7` 是写死的。接在别的数字口
时，`PULL` 仍会回 `DONE`（那只是单片机翻转了 D7），但继电器根本不会动。

## 无硬件时的验证

```bash
$PY tools/test_demo_sim.py     # 24/24 通过
```

模拟器 `firmware_sim.FakeSerial` 复刻了 `.ino` 的状态机与协议，
把这个类赋给 `serial.Serial` 就能让 demo 走完全相同的代码路径。

## 通信看门狗（`watchdog.py`）

**它防不住端口失效** —— 尖峰击穿 CH340 只需几微秒，任何用户态代码都来不及
介入。它解决的是失效之后的事：早发现、不丢数据、可追溯。

```python
from watchdog import SerialWatchdog

wd = SerialWatchdog(port="COM9", on_event=lambda e: print(e.describe()))
wd.start()

# 业务命令必须包在 transaction 里，否则会和探活抢回包
with wd.transaction() as ser:
    ser.write(b"PULL 100\n")

if not wd.healthy:
    print("端口已失效：", wd.last_error, "错误码", wd._last_error_code)
wd.dump_state("data/watchdog.json")
wd.stop()
```

### 为什么必须有 `transaction()`

看门狗每 150 ms 发一次 `PING`。如果业务层同时在同一条串口上等 `DONE`，
两边的 `readline` 会互相抢对方的回包 —— 看门狗可能把业务的 `DONE` 读走，
业务也可能把 `PONG` 当成回复。这不是概率问题，实测必然发生：
不带 `transaction()` 跑 20 次动作，看门狗立即误报失效并重连，
业务层读到 `句柄无效`。

`transaction()` 置一个 `busy` 标志，巡检循环看到就让路，做完清除。

### 能做什么 / 不能做什么

| 能做 | 不能做 |
|---|---|
| 端口一死立刻报警（不用等下次下命令） | 阻止端口失效 |
| 失效时刻、错误码落盘审计 | 修复已失效的句柄 |
| 自动重连，记录中断时长 | 保证重连一定成功 |
| 业务层拿到 `None` 而不是坏句柄 | 替代续流二极管 |

### 验证

```bash
$PY tools/test_watchdog.py            # 26 项，假串口，覆盖写/读/打开失败三种形态
$PY tools/watchdog_real_test.py COM9 20   # 真机 20 s，确认不误报
$PY tools/watchdog_busy_test.py COM9 20   # 真机并行，确认不干扰业务
```

实测：真机 20 s 探活 94 次零误报；并行 20 次 PULL 全成功、读到对方回包 0 次。

### 关于 `pnputil` 软复位

`tools/soft_reset_test.py` 验证过：`pnputil /restart-device` **需要管理员权限**，
且返回码为 0 但输出"拒绝访问"。所以不能只看返回码。
"端口已 error 31 时能否救回来"尚未验证，故看门狗里**没有**自动调用它。
等真机确认有效后再接上，避免依赖没证据的手段。

## 加热片 PWM 通道（固件 v1.1 起）

同一条串口上新增了一路加热片控制，引脚 **D9**（UNO 的 Timer1 PWM，约 490 Hz）：

```
UNO D9  --→  MOSFET 模块 IN（高电平导通）
MOSFET 负载端  --→  圆形加热片（12 V 电源）
```

12 V 电源负极与 UNO GND 共地（只共地，功率不从 UNO 取）。

| 命令 | 回复 | 说明 |
|---|---|---|
| `HEAT <0..100>` | `OK heat=<pct> pwm=<0..255>` | 设置占空比（百分比能自动换算到 8 位 PWM），并刷新心跳 |
| `HEATOFF` | `OK heat=0 pwm=0` | 立即关断 |
| `CFG HEATTIMEOUT <ms>` | `OK heat_timeout_ms=` | 改心跳超时（500..60000 ms，默认 5000） |

**心跳安全**：固件超过 `heat_timeout_ms` 没有收到新的 `HEAT` 会自动关断，
并主动打印 `HEATOFF TIMEOUT`。上位机在线时必须周期重发 `HEAT`（heater_gui 每 1 s 一次）；
上位机崩溃或 USB 断开时，板子自己会在超时后停下加热。

`ID` / `STATE` 新增 `heat=`, `heat_pwm=`, `heat_timeout_ms=`, `heat_pin=9` 字段；
原有 `PULL` / `TRAIN` / `ARM` 等电磁铁命令与回复字段保持不变。

### 独立加热片小软件

```bash
PY=D:/MINICONDA/envs/casimir/python.exe
$PY -m heater.heater_gui          # 界面：选串口、连接、滑条设占空比、立即关断
$PY heater/heater_gui.py          # 等价写法
```

环节：`heater/heater_link.py`（串口协议与线程安全封装）+ `heater/heater_gui.py`（PySide6 界面）。
离线验证：`tools/heater_sim_check.py`（16 项全通过）。

### 已知坑（v1.1 修复）

旧固件 `CFG` 分支从已被切空的 `arg1` 读值，导致 `CFG POLARITY/MAXON/DEFAULT`
的值恒为空；v1.1 已改用 `arg2`，`CFG HEATTIMEOUT 1000` 真机验证通过。
