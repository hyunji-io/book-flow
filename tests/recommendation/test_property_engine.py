"""Property 8: 추천 실패 시 Fallback 위임 불변성

**Validates: Requirements 3.5**

Property:
    빈 검색 결과, 검색 예외, 랭킹 오류 등 모든 실패 조건에서
    Fallback_Handler에 위임되고 빈 응답/예외가 유저에게 전파되지 않는지 검증.

    모든 실패 시나리오에 대해 RecommendationEngine.recommend()는:
    1. 예외를 전파하지 않는다.
    2. strategy="fallback"인 RecommendationResult를 반환한다.
    3. 비어 있지 않은 books 목록이 포함된 응답이 반환된다.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.strategies import integers

from src.models import (
    RecommendationResult,
    RecommendedBook,
    RiskAssessment,
    RiskLevel,
)
from src.recommendation.engine import RecommendationEngine


# ---------------------------------------------------------------------------
# 테스트 헬퍼
# ---------------------------------------------------------------------------

NOW = datetime.now(tz=timezone.utc)


def make_fallback_book(book_id: str = "fallback-001") -> RecommendedBook:
    """Fallback 응답에 포함될 도서를 생성한다."""
    return RecommendedBook(
        book_id=book_id,
        title="인기 도서",
        author="플랫폼 선정",
        estimated_reading_hours=3.0,
        engagement_score=8.0,
        recommendation_rank=1,
        total_pages=200,
        genre="소설",
    )


def make_risk_assessment(
    user_id: str = "user-001",
    risk_level: RiskLevel = RiskLevel.LOW,
) -> RiskAssessment:
    return RiskAssessment(
        user_id=user_id,
        risk_level=risk_level,
        completed_books_last_30d=0 if risk_level == RiskLevel.HIGH else 2,
        subscription_months=4 if risk_level == RiskLevel.HIGH else 12,
        assessed_at=NOW,
    )


def make_default_profile(read_books_total: int = 5) -> dict:
    """기본 유저 프로파일."""
    return {
        "avg_reading_speed_wpm": 200.0,
        "peak_session_minutes": 30.0,
        "next_billing_days": 15.0,
        "preferred_genres": ["소설"],
        "preferred_authors": ["작가A"],
        "recent_books_read": [],
        "read_books_total": read_books_total,
        "interest_genres": ["소설"],
        "risk_level": "LOW",
    }


def make_fallback_result(user_id: str = "user-001") -> RecommendationResult:
    """Fallback_Handler가 반환할 RecommendationResult (비어 있지 않은 books 포함)."""
    return RecommendationResult(
        user_id=user_id,
        risk_level=RiskLevel.LOW,
        strategy="fallback",
        books=[
            make_fallback_book("fallback-001"),
            make_fallback_book("fallback-002"),
            make_fallback_book("fallback-003"),
        ],
        generated_at=NOW,
    )


def build_engine_with_fallback(
    search_side_effect=None,
    search_return_value=None,
    profile: dict | None = None,
    ranking_raises: Exception | None = None,
) -> tuple[RecommendationEngine, MagicMock]:
    """실패 시나리오에 맞는 RecommendationEngine과 fallback mock을 반환한다."""
    mock_search = MagicMock()
    if search_side_effect is not None:
        mock_search.hybrid_search.side_effect = search_side_effect
    else:
        mock_search.hybrid_search.return_value = search_return_value or []

    mock_fallback = MagicMock()
    mock_fallback.handle.return_value = make_fallback_result()

    profile_fetcher = MagicMock(return_value=profile or make_default_profile())

    engine = RecommendationEngine(
        search_engine=mock_search,
        fallback_handler=mock_fallback,
        profile_fetcher=profile_fetcher,
    )
    return engine, mock_fallback


# ---------------------------------------------------------------------------
# 실패 시나리오 정의
# ---------------------------------------------------------------------------

# 시나리오 이름 → (검색 side_effect 또는 return_value, 랭킹 오류 여부)
_FAILURE_SCENARIOS = [
    "empty_results",
    "search_exception",
    "ranking_error",
]


# ---------------------------------------------------------------------------
# Property 8: 추천 실패 시 Fallback 위임 불변성
# ---------------------------------------------------------------------------


@pytest.mark.pbt
@given(
    scenario=st.sampled_from(_FAILURE_SCENARIOS),
    risk_level=st.sampled_from([RiskLevel.HIGH, RiskLevel.LOW]),
    read_books_total=st.integers(min_value=3, max_value=100),  # 콜드 스타트 제외
)
@settings(max_examples=20)
def test_property_fallback_invariant_on_failure(
    scenario: str,
    risk_level: RiskLevel,
    read_books_total: int,
) -> None:
    """Property 8: 모든 실패 조건에서 Fallback이 위임되고 유효한 응답이 반환된다.

    **Validates: Requirements 3.5**

    검증 조건:
    - recommend()가 예외를 전파하지 않는다.
    - 반환된 RecommendationResult의 strategy가 "fallback"이다.
    - 반환된 books 목록이 비어 있지 않다.
    - Fallback_Handler.handle()이 호출된다.
    """
    user_id = "user-prop8"
    profile = make_default_profile(read_books_total=read_books_total)
    risk = make_risk_assessment(user_id=user_id, risk_level=risk_level)

    if scenario == "empty_results":
        # 빈 검색 결과: hybrid_search가 빈 리스트를 반환
        engine, mock_fallback = build_engine_with_fallback(
            search_return_value=[],
            profile=profile,
        )
        result = engine.recommend(user_id, risk)

    elif scenario == "search_exception":
        # 검색 예외: hybrid_search가 예외를 발생
        engine, mock_fallback = build_engine_with_fallback(
            search_side_effect=ConnectionError("검색 엔진 연결 실패"),
            profile=profile,
        )
        result = engine.recommend(user_id, risk)

    elif scenario == "ranking_error":
        # 랭킹 오류: rerank_score가 예외를 발생
        # hybrid_search는 결과를 반환하지만 리랭킹 단계에서 오류 발생
        from src.models import RecommendedBook as RBook

        candidates = [
            RBook(
                book_id=f"b-{i:03d}",
                title=f"도서 {i}",
                author="작가A",
                estimated_reading_hours=3.0,
                engagement_score=7.0,
                recommendation_rank=i + 1,
                total_pages=200,
                genre="소설",
            )
            for i in range(5)
        ]

        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = candidates

        mock_fallback = MagicMock()
        mock_fallback.handle.return_value = make_fallback_result(user_id)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=mock_fallback,
            profile_fetcher=MagicMock(return_value=profile),
        )

        # rerank_score 함수가 예외를 던지도록 패치
        with patch(
            "src.recommendation.engine.rerank_score",
            side_effect=RuntimeError("리랭킹 연산 오류"),
        ):
            result = engine.recommend(user_id, risk)

    else:
        raise ValueError(f"알 수 없는 시나리오: {scenario}")

    # ── 불변 조건 검증 ─────────────────────────────────────────────────────

    # 1. 항상 RecommendationResult가 반환되어야 한다 (예외 전파 없음)
    assert isinstance(result, RecommendationResult), (
        f"[{scenario}] recommend()는 항상 RecommendationResult를 반환해야 한다. "
        f"반환값 타입: {type(result)}"
    )

    # 2. strategy가 "fallback"이어야 한다
    assert result.strategy == "fallback", (
        f"[{scenario}] 실패 조건에서 strategy는 'fallback'이어야 한다. "
        f"실제 strategy: {result.strategy!r}"
    )

    # 3. books가 비어 있지 않아야 한다 (유저에게 빈 응답 전파 금지)
    assert result.books, (
        f"[{scenario}] Fallback 응답에 books가 비어 있으면 안 된다. "
        f"books: {result.books}"
    )

    # 4. Fallback_Handler가 호출되었는지 확인
    mock_fallback.handle.assert_called_once_with(user_id, "RECOMMENDATION_FAILURE")


# ---------------------------------------------------------------------------
# Property 11: 콜드 스타트 전략 경계값 전환 정확성
# ---------------------------------------------------------------------------

from src.recommendation.engine import COLD_START_THRESHOLD


def _make_profile_for_boundary(read_books_total: int, risk_level: str = "LOW") -> dict:
    """경계값 테스트용 유저 프로파일을 생성한다."""
    return {
        "avg_reading_speed_wpm": 200.0,
        "peak_session_minutes": 30.0,
        "next_billing_days": 20.0,
        "preferred_genres": ["소설"],
        "preferred_authors": ["작가A"],
        "recent_books_read": [],
        "read_books_total": read_books_total,
        "interest_genres": ["소설"],
        "risk_level": risk_level,
    }


def _build_boundary_engine(
    read_books_total: int,
    risk_level: RiskLevel,
) -> RecommendationEngine:
    """경계값 테스트용 RecommendationEngine을 구성한다."""
    from src.models import RecommendationResult

    profile = _make_profile_for_boundary(read_books_total, risk_level.value)

    # 검색 결과: 충분한 후보 도서 반환
    books = [
        RecommendedBook(
            book_id=f"b-{i:03d}",
            title=f"도서 {i}",
            author=f"작가{i % 5}",
            estimated_reading_hours=3.0,
            engagement_score=7.0 + (i % 3) * 0.5,
            recommendation_rank=i + 1,
            total_pages=200 + i * 10,
            genre=f"장르{i % 4}",
        )
        for i in range(20)
    ]

    mock_search = MagicMock()
    mock_search.hybrid_search.return_value = books

    mock_fallback = MagicMock()
    mock_fallback.handle.return_value = RecommendationResult(
        user_id="user-pbt",
        risk_level=risk_level,
        strategy="fallback",
        books=[],
        generated_at=NOW,
    )

    return RecommendationEngine(
        search_engine=mock_search,
        fallback_handler=mock_fallback,
        profile_fetcher=MagicMock(return_value=profile),
    )


@pytest.mark.pbt
@given(integers(min_value=0, max_value=10))
@settings(max_examples=20)
def test_property_11_cold_start_strategy_boundary(read_books_total: int) -> None:
    """Property 11: 콜드 스타트 전략 경계값 전환 정확성.

    read_books_total < 3 이면 strategy가 "cold_start"이어야 하고,
    read_books_total >= 3 이면 strategy가 "high_risk" 또는 "low_risk"이어야 한다.

    **Validates: Requirements 6.1, 6.2, 6.3, 6.4**
    """
    from src.models import RiskAssessment

    # read_books_total >= 3인 경우 HIGH 위험 유저로 설정하여
    # high_risk 전략이 반환되도록 한다
    risk_level = (
        RiskLevel.HIGH if read_books_total >= COLD_START_THRESHOLD else RiskLevel.LOW
    )
    engine = _build_boundary_engine(
        read_books_total=read_books_total, risk_level=risk_level
    )

    risk = RiskAssessment(
        user_id="user-pbt",
        risk_level=risk_level,
        completed_books_last_30d=0 if risk_level == RiskLevel.HIGH else 2,
        subscription_months=4 if risk_level == RiskLevel.HIGH else 12,
        assessed_at=NOW,
    )

    result = engine.recommend("user-pbt", risk)

    if read_books_total < COLD_START_THRESHOLD:
        # Req 6.1: read_books_total < 3 → 콜드 스타트 전략
        assert result.strategy == "cold_start", (
            f"read_books_total={read_books_total} (< {COLD_START_THRESHOLD})이면 "
            f"'cold_start' 전략이어야 하지만 '{result.strategy}'가 반환됨 (Req 6.1)"
        )
    else:
        # Req 6.3: read_books_total >= 3 → 개인화 전략 (high_risk 또는 low_risk)
        assert result.strategy in ("high_risk", "low_risk"), (
            f"read_books_total={read_books_total} (>= {COLD_START_THRESHOLD})이면 "
            f"'high_risk' 또는 'low_risk' 전략이어야 하지만 '{result.strategy}'가 반환됨 (Req 6.3)"
        )
