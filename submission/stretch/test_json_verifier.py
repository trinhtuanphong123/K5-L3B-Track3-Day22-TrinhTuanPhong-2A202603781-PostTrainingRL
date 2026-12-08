"""Unit tests for Bonus S3: strict JSON `net_quantity` verifier."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 135}', "135"),
        ('  {\n  "net_quantity": -24\n}  ', "-24"),
        ('{"net_quantity": 0}', "0"),
    ],
)
def test_json_verifier_accepts_valid_outputs(text, answer):
    assert parse_json_net_quantity(text) == int(answer)
    assert verify_json_net_quantity(text, answer, truncated=False) == 1.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 99, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 99}', "12"),
    ],
)
def test_json_verifier_rejects_duplicate_keys(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_json_verifier_rejects_booleans(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),           # sai giá trị
        ('{"net_quantity": 12.0}', "12", False),         # float không phải int
        ('{"net_quantity": "12"}', "12", False),         # chuỗi số không phải int
        ('{"net_quantity": null}', "0", False),          # null
        ('{"net_quantity": [12]}', "12", False),         # list
        ('{"net_quantity": 12, "note": "ok"}', "12", False),  # khóa thừa
        ('{"other": 12}', "12", False),                  # thiếu khóa net_quantity
        ('Đáp số: {"net_quantity": 12}', "12", False),   # văn bản rác ngoài JSON
        ('{"net_quantity": 12}', "12", True),            # completion bị cắt ngang
        ('{"net_quantity": 12}', "012", False),          # answer không chuẩn C0
    ],
)
def test_json_verifier_rejects_wrong_values_and_types(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated=truncated) == 0.0
