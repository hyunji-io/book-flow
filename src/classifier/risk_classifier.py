"""Risk_Classifier: 유저 이탈 위험 등급 판정 컴포넌트.

HIGH 판정 조건:
    구독 기간 3개월 이상 6개월 이하 AND 최근 30일 완독 수 = 0

데이터 조회 불가 시:
    LOW 기본 분류 + fallback_reason 필드에 오류 사유 기록

예외 전파 금지:
    모든 오류 경로에서 예외를 흡수하고 안전한 기본값(LOW)을 반환한다.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Callable, Optional, Protocol, TypedDict, runtime_checkable

from src.errors import RiskClassificationError
from src.models import RiskAssessment, RiskLevel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 데이터 페처 인터페이스
# ---------------------------------------------------------------------------


class UserRiskData(TypedDict):
    """데이터 페처가 반환해야 하는 유저 위험 등급 판정용 데이터."""

    subscription_months: int
    completed_books_last_30d: int


@runtime_checkable
class DataFetcher(Protocol):
    """유저 데이터 조회 인터페이스.

    실제 구현체는 PostgreSQL 등 DB에서 조회하고,
    테스트에서는 간단한 callable/mock으로 교체할 수 있다.
    """

    def __call__(self, user_id: str) -> UserRiskData:
        """유저 ID로 위험 등급 판정에 필요한 데이터를 조회한다.

        Args:
            user_id: 조회할 유저 식별자

        Returns:
            subscription_months, completed_books_last_30d 를 담은 딕셔너리

        Raises:
            RiskClassificationError: 데이터 조회에 실패한 경우
            Exception: 기타 예외 (RiskClassifier에서 흡수됨)
        """
        ...


# ---------------------------------------------------------------------------
# 판정 로직 순수 함수
# ---------------------------------------------------------------------------


def _is_high_risk(subscription_months: int, completed_books_last_30d: int) -> bool:
    """HIGH 위험 등급 판정 순수 함수.

    Requirements 1.2:
        구독 기간 3개월 이상 6개월 이하 AND 최근 30일 완독 수 = 0

    Args:
        subscription_months: 구독 기간(월)
        completed_books_last_30d: 최근 30일 내 완독 도서 수

    Returns:
        True이면 HIGH, False이면 LOW
    """
    return 3 <= subscription_months <= 6 and completed_books_last_30d == 0


# ---------------------------------------------------------------------------
# RiskClassifier
# ---------------------------------------------------------------------------


class RiskClassifier:
    """유저 이탈 위험 등급 판정기.

    의존성 주입:
        data_fetcher: UserRiskData를 반환하는 callable. 테스트에서는 단순 함수나
        mock 객체를 주입할 수 있다. 프로덕션에서는 DB 조회 구현체를 주입한다.

    Usage:
        >>> def my_fetcher(user_id: str) -> UserRiskData:
        ...     return {"subscription_months": 4, "completed_books_last_30d": 0}
        >>> classifier = RiskClassifier(data_fetcher=my_fetcher)
        >>> result = classifier.classify("user-001")
        >>> result.risk_level
        <RiskLevel.HIGH: 'HIGH'>
    """

    def __init__(self, data_fetcher: Callable[[str], UserRiskData]) -> None:
        """
        Args:
            data_fetcher: user_id를 받아 UserRiskData를 반환하는 callable.
                          조회 실패 시 예외를 raise해도 되며, RiskClassifier가 흡수한다.
        """
        self._data_fetcher = data_fetcher

    def classify(self, user_id: str) -> RiskAssessment:
        """유저의 이탈 위험 등급을 판정한다.

        모든 예외를 흡수하여 절대 외부로 전파하지 않는다.
        데이터 조회 실패 시 LOW + fallback_reason 반환.

        Args:
            user_id: 판정 대상 유저 식별자

        Returns:
            RiskAssessment — 항상 반환됨 (예외 전파 없음)

        Requirements:
            1.1: 완독 수, 구독 기간을 종합하여 HIGH / LOW 판정
            1.2: 3 ≤ subscription_months ≤ 6 AND completed_books_last_30d == 0 → HIGH
            1.3: HIGH 판정 결과를 반환 (Recommendation_Engine이 사용)
            1.4: 조회 불가 시 LOW 기본값 + fallback_reason 기록
        """
        assessed_at = datetime.now(tz=timezone.utc)

        try:
            data = self._data_fetcher(user_id)
            subscription_months = data["subscription_months"]
            completed_books_last_30d = data["completed_books_last_30d"]
            risk_level = (
                RiskLevel.HIGH
                if _is_high_risk(subscription_months, completed_books_last_30d)
                else RiskLevel.LOW
            )
        except RiskClassificationError as exc:
            logger.warning("RiskClassificationError for user_id=%s: %s", user_id, exc)
            return self._fallback_assessment(
                user_id=user_id,
                assessed_at=assessed_at,
                fallback_reason=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Unexpected error fetching risk data for user_id=%s: %r", user_id, exc
            )
            return self._fallback_assessment(
                user_id=user_id,
                assessed_at=assessed_at,
                fallback_reason=f"데이터 조회 중 예기치 않은 오류 발생: {exc!r}",
            )

        return RiskAssessment(
            user_id=user_id,
            risk_level=risk_level,
            completed_books_last_30d=completed_books_last_30d,
            subscription_months=subscription_months,
            assessed_at=assessed_at,
            fallback_reason=None,
        )

    # ------------------------------------------------------------------
    # 내부 헬퍼
    # ------------------------------------------------------------------

    @staticmethod
    def _fallback_assessment(
        user_id: str,
        assessed_at: datetime,
        fallback_reason: str,
    ) -> RiskAssessment:
        """데이터 조회 실패 시 안전한 기본값(LOW)을 반환한다.

        Requirements 1.4:
            데이터 조회 불가 → LOW 기본값 + fallback_reason 기록
        """
        return RiskAssessment(
            user_id=user_id,
            risk_level=RiskLevel.LOW,
            completed_books_last_30d=0,
            subscription_months=0,
            assessed_at=assessed_at,
            fallback_reason=fallback_reason,
        )
