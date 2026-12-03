"""温度单位与下标文字的公共约定。

为什么单独成一个模块：``273.15`` 和"°C / K 该写哪个"散落在主界面、实时曲线、
结果窗口、导出图四处，任何一处漏改就会出现"界面选 K、导出仍写 °C"这类
自相矛盾（本轮就修过一处：``build_conclusion`` 收了 ``unit`` 却没用）。

**内部数据一律是 °C**（与测温仪原始输出一致），只有显示层才换算。
温升幅度 Δθ 是温差，两种单位下数值相同，不换算。
"""

from __future__ import annotations

import numpy as np

KELVIN_OFFSET = 273.15

#: 下标数字（1→₁），用于 AM₁ / M₁M₂ 这类标注。
_SUB_TABLE = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def unit_symbol(unit: str) -> str:
    return "K" if unit == "K" else "°C"


def axis_label(unit: str) -> str:
    return f"温度 / {unit_symbol(unit)}"


def to_display(temp_c, unit: str):
    """°C 数据 -> 显示单位。数组走 numpy，标量原样返回。"""
    if unit == "K":
        return np.asarray(temp_c) + KELVIN_OFFSET
    return np.asarray(temp_c)


def subscript(i: int) -> str:
    """下标数字（1→₁），用于 AM₁ / M₁M₂ 这类标注。"""
    return str(i).translate(_SUB_TABLE)
