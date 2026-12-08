"""Bonus S3: Strict JSON verifier for `net_quantity` outputs."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Khóa JSON bị trùng lặp: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str):
    raise ValueError(f"Hằng số JSON không hợp lệ: {token!r}")


def parse_json_net_quantity(text: str) -> int | None:
    """Parse một đối tượng JSON duy nhất chứa đúng khóa `net_quantity` kiểu int (không nhận bool).

    Chặn khóa trùng lặp (duplicate keys), giá trị bool (true/false), float, chuỗi số,
    null, khóa thừa, và ký tự rác ngoài đối tượng JSON.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return None
    value = parsed["net_quantity"]
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON có khóa `net_quantity` so với `answer` nguyên chuẩn C0."""
    if (not isinstance(text, str) or not isinstance(answer, str)
            or not isinstance(truncated, bool)):
        return 0.0
    if truncated or not _CANONICAL_INT_RE.fullmatch(answer):
        return 0.0
    value = parse_json_net_quantity(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
