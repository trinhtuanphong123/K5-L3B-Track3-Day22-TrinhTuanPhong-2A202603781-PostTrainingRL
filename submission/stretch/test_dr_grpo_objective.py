"""Hand-worked numerical tests for Bonus S4: Dr. GRPO vs GRPO and DAPO."""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo_objective import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    dr_grpo_batch_loss,
)


def test_dr_grpo_hand_worked_advantages_remove_difficulty_bias():
    """Ví dụ tính tay: 2 nhóm G=2, cùng chênh lệch đúng/sai nhưng độ khó khác nhau.

    Nhóm 1: rewards = [1.0, 0.0] -> mean = 0.5 -> Dr. GRPO A = [+0.5, -0.5]
    Nhóm 2: rewards = [1.0, 0.9] -> mean = 0.95 -> Dr. GRPO A = [+0.05, -0.05]
    (Trong khi GRPO chia std làm cả 2 nhóm đều có |A| ≈ 0.707, phóng đại nhóm 2 gấp 10 lần.)
    """
    rewards = [1.0, 0.0, 1.0, 0.9]
    dr_adv = dr_grpo_advantages(rewards, G=2)
    assert dr_adv == pytest.approx([0.5, -0.5, 0.05, -0.05])

    grpo_adv, _ = group_advantages(rewards, G=2, scale="group", eps=1e-4)
    # GRPO chuẩn hóa std khiến độ lớn advantage ở nhóm std nhỏ gần bằng nhóm std lớn
    assert abs(grpo_adv[2]) > 0.70 and abs(dr_adv[2]) == pytest.approx(0.05)


def test_dr_grpo_hand_worked_length_unbiased_aggregation():
    """Ví dụ tính tay: 2 completion dài khác nhau, max_len = 4.

    Completion 0 (1 token hợp lệ):  loss = [-1.0],          mask = [1]
    Completion 1 (3 token hợp lệ):  loss = [1.0, 1.0, 1.0, 9.0], mask = [1, 1, 1, 0]

    Tính tay:
      - GRPO:     mean([-1.0/1, 3.0/3]) = (-1 + 1) / 2 = 0.0
      - DAPO:     (-1 + 1 + 1 + 1) / (1 + 3)           = 2 / 4 = 0.5
      - Dr. GRPO: (-1 + 1 + 1 + 1) / (2 * 4)           = 2 / 8 = 0.25
    """
    per_token = [[-1.0], [1.0, 1.0, 1.0, 9.0]]
    mask = [[1], [1, 1, 1, 0]]

    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_dr_grpo_end_to_end_hand_worked_batch():
    """Ví dụ tính tay toàn batch (G=2, max_len=4, eps_low=0.2, eps_high=0.2):

    rewards = [1.0, 0.0] -> Dr. GRPO advantages = [+0.5, -0.5]
    Completion 0 (A = +0.5): ratios = [1.25, 1.0], mask = [1, 1]
      - token 0: ratio=1.25 bị clip về 1.2 -> -min(1.25*0.5, 1.2*0.5) = -0.60
      - token 1: ratio=1.0                -> -min(1.0*0.5, 1.0*0.5)  = -0.50
    Completion 1 (A = -0.5): ratios = [0.75, 1.0, 1.5], mask = [1, 1, 0]
      - token 0: ratio=0.75 bị clip về 0.8 -> -min(-0.375, -0.40)    = +0.40
      - token 1: ratio=1.0                -> -min(-0.50, -0.50)      = +0.50
      - token 2: mask=0 (bỏ qua)
    Tổng loss hợp lệ = -0.60 - 0.50 + 0.40 + 0.50 = -0.20
    Dr. GRPO loss = -0.20 / (2 * 4) = -0.025
    """
    ratios = [[1.25, 1.0], [0.75, 1.0, 1.5]]
    mask = [[1, 1], [1, 1, 0]]
    rewards = [1.0, 0.0]

    manual_c0 = clipped_token_loss(1.25, 0.5) + clipped_token_loss(1.0, 0.5)
    manual_c1 = clipped_token_loss(0.75, -0.5) + clipped_token_loss(1.0, -0.5)
    assert manual_c0 == pytest.approx(-1.10)
    assert manual_c1 == pytest.approx(0.90)

    loss = dr_grpo_batch_loss(ratios, mask, rewards, G=2, max_len=4, eps_low=0.2, eps_high=0.2)
    assert loss == pytest.approx(-0.025)
