"""本地显式记录的输入约束。"""

from datetime import date


def text(value: str, limit: int = 2000) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("文字不能为空")
    value = value.strip()
    if len(value) > limit or any(ord(c) < 32 and c not in "\n\r\t" for c in value):
        raise ValueError(f"文字超出 {limit} 字符或含控制字符")
    return value


def calendar_day(day: str) -> str:
    try:
        if isinstance(day, str) and date.fromisoformat(day).isoformat() == day:
            return day
    except ValueError:
        pass
    raise ValueError("日期应为有效的 YYYY-MM-DD")
