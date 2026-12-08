"""Bonus S4: Biến thể objective Dr. GRPO (bỏ chia std theo nhóm và bỏ chia độ dài câu).

Tham chiếu: Liu et al. (2025), "Understanding R1-Zero-Like Training: A Critical Perspective".
So với GRPO chuẩn:
1. Advantage không chia cho std nhóm (A_i = r_i - mean_g), tránh phóng đại trọng số
   của các câu quá dễ/quá khó có std nhỏ (difficulty bias).
2. Loss gộp chia cho hằng số cố định (num_completions * max_len) thay vì chia riêng
   theo độ dài từng câu |o_i| (loại bỏ response-length bias).
"""

import math

from rlvr.objectives import clipped_token_loss


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Tính advantage kiểu Dr. GRPO: chỉ trừ trung bình nhóm, không chia cho std."""
    if not isinstance(rewards, list) or not all(_is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list các số hữu hạn (không nhận bool).")
    if not _is_int(G) or G < 1 or len(rewards) % G != 0:
        raise ValueError("G phải là int dương và chia hết len(rewards).")
    advantages: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start:start + G]]
        mean_g = sum(group) / G
        advantages.extend(r - mean_g for r in group)
    return advantages


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Gộp token loss kiểu Dr. GRPO: tổng loss hợp lệ chia cho (len(per_token) * max_len)."""
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng.")
    if not per_token:
        return 0.0

    total = 0.0
    for row_loss, row_mask in zip(per_token, mask, strict=True):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        for loss_val, flag in zip(row_loss, row_mask, strict=True):
            if not _is_finite_number(loss_val) or not _is_int(flag) or flag not in (0, 1):
                raise ValueError("Token loss phải hữu hạn và mask phải là 0 hoặc 1.")
            if flag == 1:
                total += float(loss_val)
    return float(total / (len(per_token) * max_len))


def dr_grpo_batch_loss(
    ratios: list[list[float]],
    mask: list[list[int]],
    rewards: list[float],
    G: int,
    max_len: int,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Tính loss toàn batch cho Dr. GRPO từ tỷ số xác suất token, mask và reward."""
    if not isinstance(ratios, list) or len(ratios) != len(rewards):
        raise ValueError("Số completion trong ratios phải khớp len(rewards).")
    advantages = dr_grpo_advantages(rewards, G)
    per_token = [
        [clipped_token_loss(r, adv, eps_low=eps_low, eps_high=eps_high) for r in row]
        for row, adv in zip(ratios, advantages, strict=True)
    ]
    return dr_grpo_aggregate_loss(per_token, mask, max_len=max_len)
