"""RiskClassifier 단위 테스트.

Requirements covered: 1.1, 1.2, 1.3, 1.4
"""

from __future__ import annotations

import pytest

from src.classifier.risk_classifier import (
    RiskClassifier,
    UserRiskData,
    _is_high_risk,
)
from src.errors import RiskClassificationError
from src.models import RiskAssessment, RiskLevel


# ---------------------------------------------------------------------------
# 헬퍼 팩토리
# ---------------------------------------------------------------------------


def make_fetcher(
    subscription_months: int,
    completed_books_last_30d: int,
):
    """테스트용 단순 data_fetcher 팩토리."""

    def fetcher(user_id: str) -> UserRiskData:
        return {
            "subscription_months": subscription_months,
            "completed_books_last_30d": completed_books_last_30d,
        }

    return fetcher


def raising_fetcher(exc: Exception):
    """항상 주어진 예외를 발생시키는 fetcher."""

    def fetcher(user_id: str) -> UserRiskData:
        raise exc

    return fetcher


# ---------------------------------------------------------------------------
# _is_high_risk 순수 함수 테스트
# ---------------------------------------------------------------------------


class TestIsHighRisk:
    """_is_high_risk 순수 함수 경계값 및 대표값 테스트."""

    # --- HIGH 조건을 만족하는 케이스 ---

    @pytest.mark.unit
    @pytest.mark.parametrize("months", [3, 4, 5, 6])
    def test_returns_true_when_subscription_in_range_and_zero_books(self, months: int):
        """구독 3~6개월 AND 완독 0건 → HIGH."""
        assert _is_high_risk(months, 0) is True

    # --- HIGH 조건을 만족하지 않는 케이스 ---

    @pytest.mark.unit
    @pytest.mark.parametrize("months", [0, 1, 2, 7, 8, 12, 24])
    def test_returns_false_when_subscription_out_of_range(self, months: int):
        """구독 기간이 3~6개월 범위 밖이면 완독 0건이어도 LOW."""
        assert _is_high_risk(months, 0) is False

    @pytest.mark.unit
    @pytest.mark.parametrize("books", [1, 2, 3, 10])
    def test_returns_false_when_completed_books_nonzero(self, books: int):
        """구독 4개월이어도 완독 수가 1건 이상이면 LOW."""
        assert _is_high_risk(4, books) is False

    @pytest.mark.unit
    def test_lower_boundary_month_3_exactly(self):
        """경계값: 구독 정확히 3개월 + 완독 0건 → HIGH."""
        assert _is_high_risk(3, 0) is True

    @pytest.mark.unit
    def test_upper_boundary_month_6_exactly(self):
        """경계값: 구독 정확히 6개월 + 완독 0건 → HIGH."""
        assert _is_high_risk(6, 0) is True

    @pytest.mark.unit
    def test_just_below_lower_boundary(self):
        """경계값: 구독 2개월(하한 미만) + 완독 0건 → LOW."""
        assert _is_high_risk(2, 0) is False

    @pytest.mark.unit
    def test_just_above_upper_boundary(self):
        """경계값: 구독 7개월(상한 초과) + 완독 0건 → LOW."""
        assert _is_high_risk(7, 0) is False


# ---------------------------------------------------------------------------
# RiskClassifier.classify() 테스트
# ---------------------------------------------------------------------------


class TestRiskClassifierClassify:
    """RiskClassifier.classify() 의 정상 경로 및 fallback 경로 테스트."""

    # ---- 정상 경로 ----

    @pytest.mark.unit
    def test_classifies_high_risk_user_correctly(self):
        """Req 1.1, 1.2: 구독 4개월 + 완독 0건 → HIGH 판정."""
        classifier = RiskClassifier(make_fetcher(4, 0))
        result = classifier.classify("user-001")

        assert isinstance(result, RiskAssessment)
        assert result.risk_level == RiskLevel.HIGH
        assert result.user_id == "user-001"
        assert result.fallback_reason is None

    @pytest.mark.unit
    def test_classifies_low_risk_user_with_completed_books(self):
        """Req 1.1: 구독 4개월 + 완독 2건 → LOW 판정."""
        classifier = RiskClassifier(make_fetcher(4, 2))
        result = classifier.classify("user-002")

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is None

    @pytest.mark.unit
    def test_classifies_low_risk_user_with_long_subscription(self):
        """Req 1.1: 구독 12개월 + 완독 0건 → LOW 판정 (구독 기간 초과)."""
        classifier = RiskClassifier(make_fetcher(12, 0))
        result = classifier.classify("user-003")

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is None

    @pytest.mark.unit
    def test_classifies_low_risk_new_subscriber(self):
        """Req 1.1: 신규 구독 1개월 + 완독 0건 → LOW (구독 기간 미달)."""
        classifier = RiskClassifier(make_fetcher(1, 0))
        result = classifier.classify("user-004")

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is None

    @pytest.mark.unit
    def test_result_contains_fetched_values(self):
        """판정 결과에 fetcher에서 반환한 실제 값이 포함되어야 한다."""
        classifier = RiskClassifier(make_fetcher(5, 3))
        result = classifier.classify("user-005")

        assert result.subscription_months == 5
        assert result.completed_books_last_30d == 3

    @pytest.mark.unit
    def test_result_has_assessed_at_timestamp(self):
        """판정 결과에 assessed_at 타임스탬프가 설정되어야 한다."""
        from datetime import timezone

        classifier = RiskClassifier(make_fetcher(4, 0))
        result = classifier.classify("user-006")

        assert result.assessed_at is not None
        assert result.assessed_at.tzinfo == timezone.utc

    @pytest.mark.unit
    def test_req_1_3_returns_risk_assessment_object(self):
        """Req 1.3: classify()는 항상 RiskAssessment를 반환해야 한다."""
        classifier = RiskClassifier(make_fetcher(4, 0))
        result = classifier.classify("any-user")

        assert isinstance(result, RiskAssessment)

    # ---- 경계값 정확성 ----

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "months, books, expected",
        [
            (3, 0, RiskLevel.HIGH),  # 하한 경계 — HIGH
            (6, 0, RiskLevel.HIGH),  # 상한 경계 — HIGH
            (2, 0, RiskLevel.LOW),  # 하한 미만 — LOW
            (7, 0, RiskLevel.LOW),  # 상한 초과 — LOW
            (4, 1, RiskLevel.LOW),  # 완독 1건 — LOW
            (4, 0, RiskLevel.HIGH),  # 중간값, 완독 0 — HIGH
        ],
    )
    def test_boundary_values(self, months: int, books: int, expected: RiskLevel):
        """경계값 및 대표값에서 등급 판정이 정확해야 한다."""
        classifier = RiskClassifier(make_fetcher(months, books))
        result = classifier.classify("boundary-user")
        assert result.risk_level == expected

    # ---- Fallback 경로 (Req 1.4) ----

    @pytest.mark.unit
    def test_fallback_low_on_risk_classification_error(self):
        """Req 1.4: RiskClassificationError 발생 시 LOW + fallback_reason 반환."""
        exc = RiskClassificationError("DB 연결 타임아웃")
        classifier = RiskClassifier(raising_fetcher(exc))
        result = classifier.classify("user-timeout")

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is not None
        assert "DB 연결 타임아웃" in result.fallback_reason

    @pytest.mark.unit
    def test_fallback_low_on_generic_exception(self):
        """Req 1.4: 일반 Exception 발생 시 LOW + fallback_reason 반환."""
        classifier = RiskClassifier(raising_fetcher(RuntimeError("DB 오류")))
        result = classifier.classify("user-error")

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is not None

    @pytest.mark.unit
    def test_fallback_low_on_value_error(self):
        """Req 1.4: ValueError 발생 시에도 LOW + fallback_reason 반환."""
        classifier = RiskClassifier(raising_fetcher(ValueError("잘못된 데이터")))
        result = classifier.classify("user-valueerror")

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is not None

    @pytest.mark.unit
    def test_no_exception_propagated_on_any_error(self):
        """Req 1.4: 어떤 오류도 외부로 예외를 전파하지 않아야 한다."""
        for exc in [
            Exception("일반 예외"),
            RiskClassificationError("분류 오류"),
            KeyError("키 없음"),
            AttributeError("속성 없음"),
            ConnectionError("연결 실패"),
        ]:
            classifier = RiskClassifier(raising_fetcher(exc))
            # 예외가 전파되면 이 assert에 도달하지 못한다
            result = classifier.classify("user-safe")
            assert result.risk_level == RiskLevel.LOW
            assert result.fallback_reason is not None

    @pytest.mark.unit
    def test_fallback_result_has_zero_defaults(self):
        """Fallback 시 subscription_months, completed_books_last_30d는 0이어야 한다."""
        classifier = RiskClassifier(raising_fetcher(Exception("오류")))
        result = classifier.classify("user-defaults")

        assert result.subscription_months == 0
        assert result.completed_books_last_30d == 0

    @pytest.mark.unit
    def test_fallback_result_preserves_user_id(self):
        """Fallback 시에도 user_id는 정확히 보존되어야 한다."""
        classifier = RiskClassifier(raising_fetcher(Exception("오류")))
        result = classifier.classify("specific-user-id-123")

        assert result.user_id == "specific-user-id-123"

    @pytest.mark.unit
    def test_fallback_is_never_high_risk(self):
        """Req 1.4: fallback 시 절대로 HIGH를 반환하지 않아야 한다."""
        classifier = RiskClassifier(raising_fetcher(Exception("오류")))
        result = classifier.classify("user-no-high")

        assert result.risk_level != RiskLevel.HIGH

    # ---- 결정론적 일관성 ----

    @pytest.mark.unit
    def test_same_input_always_same_output(self):
        """동일 입력에 대해 항상 동일한 등급이 반환되어야 한다."""
        classifier = RiskClassifier(make_fetcher(4, 0))

        results = [classifier.classify("user-deterministic") for _ in range(10)]
        risk_levels = [r.risk_level for r in results]

        assert len(set(risk_levels)) == 1, "동일 입력 → 항상 동일 출력이어야 함"
