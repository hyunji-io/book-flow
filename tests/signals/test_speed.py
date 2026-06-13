"""읽기 속도 저하 판정 함수 단위 테스트.

Requirement 2.2: 유저의 페이지 전환 속도가 직전 10분 평균 대비 50% 이상 감소하면
읽기 속도 저하 신호를 기록한다.
"""

import pytest

from src.signals.speed import is_speed_drop


class TestIsSpeedDropBasic:
    """정상 범위 입력에 대한 기본 동작 검증."""

    def test_returns_true_when_current_less_than_half_of_avg(self):
        # 현재 속도가 평균의 50% 미만 → True
        assert is_speed_drop(current_wpm=10.0, avg_wpm=30.0) is True

    def test_returns_false_when_current_is_exactly_half_of_avg(self):
        # 정확히 50% → 감소율 = 50%, 조건은 "50% 이상 감소"이므로
        # current / avg = 0.5 이면 < 0.5가 아님 → False
        assert is_speed_drop(current_wpm=15.0, avg_wpm=30.0) is False

    def test_returns_false_when_current_slightly_above_half(self):
        # 50% 초과 → False
        assert is_speed_drop(current_wpm=16.0, avg_wpm=30.0) is False

    def test_returns_true_when_current_is_zero_and_avg_positive(self):
        # 현재 속도 0, 평균 양수 → 0/30 = 0.0 < 0.5 → True
        assert is_speed_drop(current_wpm=0.0, avg_wpm=30.0) is True

    def test_returns_false_when_current_equals_avg(self):
        # 현재와 평균 동일 → 비율 = 1.0 → False
        assert is_speed_drop(current_wpm=30.0, avg_wpm=30.0) is False

    def test_returns_false_when_current_exceeds_avg(self):
        # 현재 속도가 평균보다 빠른 경우 → False
        assert is_speed_drop(current_wpm=50.0, avg_wpm=30.0) is False

    def test_just_below_threshold(self):
        # 비율이 0.5보다 아주 살짝 작은 경우 → True
        assert is_speed_drop(current_wpm=14.9, avg_wpm=30.0) is True


class TestIsSpeedDropEdgeCases:
    """엣지 케이스 및 비정상 입력 처리 검증."""

    def test_returns_false_when_avg_is_zero(self):
        # 평균이 0이면 비교 불가 → False
        assert is_speed_drop(current_wpm=10.0, avg_wpm=0.0) is False

    def test_returns_false_when_avg_is_negative(self):
        # 음수 평균은 유효하지 않음 → False
        assert is_speed_drop(current_wpm=10.0, avg_wpm=-5.0) is False

    def test_returns_false_when_current_is_negative(self):
        # 음수 현재 속도는 유효하지 않음 → False
        assert is_speed_drop(current_wpm=-1.0, avg_wpm=30.0) is False

    def test_returns_false_when_both_zero(self):
        # 둘 다 0 → avg <= 0이므로 False
        assert is_speed_drop(current_wpm=0.0, avg_wpm=0.0) is False

    def test_returns_false_when_both_negative(self):
        # 둘 다 음수 → avg <= 0이므로 False
        assert is_speed_drop(current_wpm=-10.0, avg_wpm=-30.0) is False

    def test_very_small_avg(self):
        # 아주 작은 평균 (0보다 큰) 정상 처리
        assert is_speed_drop(current_wpm=0.0, avg_wpm=0.001) is True

    def test_very_large_values(self):
        # 큰 값에서도 비율 계산 정상
        assert is_speed_drop(current_wpm=100.0, avg_wpm=300.0) is True
        assert is_speed_drop(current_wpm=200.0, avg_wpm=300.0) is False

    def test_pure_function_no_side_effects(self):
        # 동일 입력에 항상 동일 결과 (순수 함수)
        result1 = is_speed_drop(10.0, 30.0)
        result2 = is_speed_drop(10.0, 30.0)
        assert result1 == result2

    def test_float_precision_boundary(self):
        # 부동소수점 경계 근처 정밀도 확인
        # 0.5에 매우 근접한 값: 49.9999 / 99.9999 < 0.5?
        assert is_speed_drop(current_wpm=49.9999, avg_wpm=99.9999) is True
