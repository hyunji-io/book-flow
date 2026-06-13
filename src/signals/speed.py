"""읽기 속도 저하 판정 순수 함수."""

from __future__ import annotations


def is_speed_drop(current_wpm: float, avg_wpm: float) -> bool:
    """직전 10분 평균 대비 현재 읽기 속도가 50% 이상 감소하면 True를 반환한다.

    수식: current_wpm / avg_wpm < 0.5

    edge cases:
    - avg_wpm <= 0 이면 비교가 불가능하므로 False 반환 (이상치 방어)
    - current_wpm < 0 이면 비현실적 값으로 False 반환

    Requirements: 2.2
    """
    if avg_wpm <= 0 or current_wpm < 0:
        return False
    return (current_wpm / avg_wpm) < 0.5
