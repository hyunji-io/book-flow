"""Property 4: 읽기 속도 저하 판정의 경계값 정확성

**Validates: Requirements 2.2**

`(current_speed, avg_speed)` 조합에 대해 판정 결과가 `(current_speed / avg_speed) < 0.5`와
정확히 일치하는지, 경계값(정확히 50% 감소)에서 뒤집히지 않는지 검증한다.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.signals.speed import is_speed_drop

# 양수 float 전략: 0 초과 ~ 1e6 이하 범위로 비현실적 오버플로를 방지
positive_floats = st.floats(
    min_value=1e-9,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)


@settings(max_examples=50)
@given(current_wpm=positive_floats, avg_wpm=positive_floats)
def test_property4_result_matches_formula(current_wpm: float, avg_wpm: float) -> None:
    """Property 4-A: is_speed_drop 결과가 (current_wpm / avg_wpm) < 0.5 수식과 정확히 일치한다.

    **Validates: Requirements 2.2**
    """
    expected = (current_wpm / avg_wpm) < 0.5
    assert is_speed_drop(current_wpm, avg_wpm) == expected


@settings(max_examples=50)
@given(avg_wpm=positive_floats)
def test_property4_exact_boundary_is_false(avg_wpm: float) -> None:
    """Property 4-B: 정확히 50% (current / avg == 0.5) 경계값에서는 False를 반환한다.

    current_wpm / avg_wpm = 0.5 이면 < 0.5 가 아니므로 속도 저하로 판정하지 않는다.
    **Validates: Requirements 2.2**
    """
    current_wpm = avg_wpm * 0.5
    # 부동소수점 연산이 정확히 0.5를 생성했는지 확인
    if math.isfinite(current_wpm) and (current_wpm / avg_wpm) == 0.5:
        assert is_speed_drop(current_wpm, avg_wpm) is False


@settings(max_examples=50)
@given(avg_wpm=positive_floats)
def test_property4_just_below_boundary_is_true(avg_wpm: float) -> None:
    """Property 4-C: 50% 미만(current/avg < 0.5)이면 반드시 True를 반환한다.

    current_wpm을 avg_wpm * 0.5 보다 확실히 작게 설정하여 경계 아래를 검증한다.
    **Validates: Requirements 2.2**
    """
    # avg * 0.4999 를 현재 속도로 설정 → 비율 0.4999 < 0.5
    current_wpm = avg_wpm * 0.4999
    if math.isfinite(current_wpm) and current_wpm >= 0:
        ratio = current_wpm / avg_wpm
        if ratio < 0.5:
            assert is_speed_drop(current_wpm, avg_wpm) is True


@settings(max_examples=50)
@given(avg_wpm=positive_floats)
def test_property4_just_above_boundary_is_false(avg_wpm: float) -> None:
    """Property 4-D: 50% 초과(current/avg > 0.5)이면 반드시 False를 반환한다.

    current_wpm을 avg_wpm * 0.5001 보다 크게 설정하여 경계 위를 검증한다.
    **Validates: Requirements 2.2**
    """
    current_wpm = avg_wpm * 0.5001
    if math.isfinite(current_wpm):
        ratio = current_wpm / avg_wpm
        if ratio > 0.5:
            assert is_speed_drop(current_wpm, avg_wpm) is False
