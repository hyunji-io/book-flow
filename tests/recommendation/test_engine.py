"""RecommendationEngine 단위 테스트.

모든 외부 의존성(SearchEngine, FallbackHandler, profile_fetcher)은 Mock으로 주입.

Requirements covered: 3.1, 3.2, 3.3, 3.4, 3.5, 6.1, 6.2, 6.3, 6.4
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    RecommendationResult,
    RecommendedBook,
    RiskAssessment,
    RiskLevel,
)
from src.recommendation.engine import (
    COLD_START_THRESHOLD,
    FINAL_TOP_K,
    READABLE_PAGES_MARGIN,
    RERANK_TOP_K,
    SEARCH_CANDIDATE_SIZE,
    WORDS_PER_PAGE,
    RecommendationEngine,
)
from src.search.base import BookSearchQuery


# ---------------------------------------------------------------------------
# 테스트 헬퍼
# ---------------------------------------------------------------------------

NOW = datetime.now(tz=timezone.utc)


def make_book(
    book_id: str = "b-001",
    author: str = "작가A",
    genre: str = "소설",
    total_pages: int = 200,
    engagement_score: float = 7.0,
) -> RecommendedBook:
    return RecommendedBook(
        book_id=book_id,
        title=f"도서 {book_id}",
        author=author,
        estimated_reading_hours=total_pages / 60,
        engagement_score=engagement_score,
        recommendation_rank=1,
        total_pages=total_pages,
        genre=genre,
    )


def make_books(
    count: int, base_pages: int = 200, base_engagement: float = 7.0
) -> list[RecommendedBook]:
    return [
        make_book(
            book_id=f"b-{i:03d}",
            author=f"작가{i % 5}",
            genre=f"장르{i % 4}",
            total_pages=base_pages + i * 10,
            engagement_score=min(10.0, base_engagement + (i % 3) * 0.5),
        )
        for i in range(count)
    ]


def make_high_risk_profile(
    avg_reading_speed_wpm: float = 200.0,
    peak_session_minutes: float = 30.0,
    next_billing_days: float = 15.0,
    read_books_total: int = 5,
) -> dict:
    return {
        "avg_reading_speed_wpm": avg_reading_speed_wpm,
        "peak_session_minutes": peak_session_minutes,
        "next_billing_days": next_billing_days,
        "preferred_genres": ["소설"],
        "preferred_authors": ["작가A"],
        "recent_books_read": [],
        "read_books_total": read_books_total,
        "risk_level": "HIGH",
    }


def make_low_risk_profile(read_books_total: int = 10) -> dict:
    return {
        "avg_reading_speed_wpm": 250.0,
        "peak_session_minutes": 45.0,
        "next_billing_days": 20.0,
        "preferred_genres": ["SF", "추리"],
        "preferred_authors": ["작가B"],
        "recent_books_read": [],
        "read_books_total": read_books_total,
        "risk_level": "LOW",
    }


def make_cold_start_profile(
    read_books_total: int = 1,
    interest_genres: list | None = None,
) -> dict:
    return {
        "avg_reading_speed_wpm": 150.0,
        "peak_session_minutes": 20.0,
        "next_billing_days": 25.0,
        "preferred_genres": [],
        "preferred_authors": [],
        "recent_books_read": [],
        "read_books_total": read_books_total,
        "interest_genres": interest_genres or ["소설"],
        "risk_level": "LOW",
    }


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


def build_engine(
    search_results: list[RecommendedBook] | None = None,
    search_raises: Exception | None = None,
    profile: dict | None = None,
    fallback_result=None,
) -> RecommendationEngine:
    """RecommendationEngine을 Mock 의존성으로 생성한다."""
    mock_search = MagicMock()
    if search_raises:
        mock_search.hybrid_search.side_effect = search_raises
    else:
        mock_search.hybrid_search.return_value = search_results or []

    mock_fallback = MagicMock()
    mock_fallback.handle.return_value = fallback_result or RecommendationResult(
        user_id="user-001",
        risk_level=RiskLevel.LOW,
        strategy="fallback",
        books=[],
        generated_at=NOW,
    )

    profile_fetcher = MagicMock(return_value=profile or make_low_risk_profile())

    return RecommendationEngine(
        search_engine=mock_search,
        fallback_handler=mock_fallback,
        profile_fetcher=profile_fetcher,
    )


# ---------------------------------------------------------------------------
# _is_cold_start 테스트 (Req 6.1, 6.3)
# ---------------------------------------------------------------------------


class TestIsColdStart:
    """콜드 스타트 판정 로직 검증."""

    @pytest.mark.unit
    def test_cold_start_when_read_books_below_threshold(self):
        """read_books_total < 3 이면 콜드 스타트."""
        for count in range(COLD_START_THRESHOLD):  # 0, 1, 2
            engine = build_engine(
                profile=make_cold_start_profile(read_books_total=count)
            )
            profile = make_cold_start_profile(read_books_total=count)
            assert engine._is_cold_start("user-001", profile) is True

    @pytest.mark.unit
    def test_not_cold_start_when_read_books_at_threshold(self):
        """read_books_total == 3 이면 개인화 전략 (Req 6.3 전환 경계)."""
        engine = build_engine(profile=make_cold_start_profile(read_books_total=3))
        profile = make_cold_start_profile(read_books_total=3)
        assert engine._is_cold_start("user-001", profile) is False

    @pytest.mark.unit
    def test_not_cold_start_when_read_books_above_threshold(self):
        """read_books_total > 3 이면 개인화 전략."""
        for count in [4, 10, 100]:
            engine = build_engine(
                profile=make_high_risk_profile(read_books_total=count)
            )
            profile = make_high_risk_profile(read_books_total=count)
            assert engine._is_cold_start("user-001", profile) is False

    @pytest.mark.unit
    def test_cold_start_with_zero_reads(self):
        """read_books_total = 0 (완전 신규) 이면 콜드 스타트."""
        engine = build_engine(profile=make_cold_start_profile(read_books_total=0))
        profile = make_cold_start_profile(read_books_total=0)
        assert engine._is_cold_start("user-001", profile) is True

    @pytest.mark.unit
    def test_cold_start_profile_fetched_when_no_profile_given(self):
        """profile 인자가 None이면 profile_fetcher를 호출해 판정한다."""
        profile = make_cold_start_profile(read_books_total=1)
        engine = build_engine(profile=profile)
        # profile 인자 없이 호출
        assert engine._is_cold_start("user-001") is True
        engine._profile_fetcher.assert_called_once_with("user-001")


# ---------------------------------------------------------------------------
# recommend() 라우팅 테스트
# ---------------------------------------------------------------------------


class TestRecommendRouting:
    """recommend() 메서드의 전략 분기 검증."""

    @pytest.mark.unit
    def test_recommend_routes_to_cold_start_when_cold_start(self):
        """read_books_total < 3 이면 cold_start 전략이 선택된다 (Req 6.1)."""
        books = make_books(10)
        profile = make_cold_start_profile(read_books_total=2)
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        assert result.strategy == "cold_start"

    @pytest.mark.unit
    def test_recommend_routes_to_high_risk_when_high_risk_and_not_cold_start(self):
        """HIGH 위험 + 콜드 스타트 아님 → high_risk 전략 (Req 3.1)."""
        books = make_books(20)
        profile = make_high_risk_profile(read_books_total=5)
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        assert result.strategy == "high_risk"

    @pytest.mark.unit
    def test_recommend_routes_to_low_risk_when_low_risk_and_not_cold_start(self):
        """LOW 위험 + 콜드 스타트 아님 → low_risk 전략 (Req 3.3)."""
        books = make_books(20)
        profile = make_low_risk_profile(read_books_total=10)
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        assert result.strategy == "low_risk"

    @pytest.mark.unit
    def test_cold_start_has_priority_over_risk_level(self):
        """콜드 스타트 조건이 위험 등급보다 우선 적용된다."""
        books = make_books(10)
        profile = make_cold_start_profile(read_books_total=1)
        engine = build_engine(search_results=books, profile=profile)
        # HIGH 위험 + 콜드 스타트 → 콜드 스타트가 우선
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        assert result.strategy == "cold_start"

    @pytest.mark.unit
    def test_recommend_switches_to_personalized_at_threshold(self):
        """read_books_total == 3 이면 개인화 전략으로 자동 전환 (Req 6.3)."""
        books = make_books(20)
        profile = make_low_risk_profile(read_books_total=3)
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        assert result.strategy == "low_risk"

    @pytest.mark.unit
    def test_recommend_result_contains_user_id(self):
        """결과에 요청한 user_id가 포함되어야 한다."""
        books = make_books(10)
        profile = make_low_risk_profile()
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(user_id="user-special-999")
        engine._profile_fetcher.return_value = profile

        result = engine.recommend("user-special-999", risk)

        assert result.user_id == "user-special-999"

    @pytest.mark.unit
    def test_recommend_result_contains_risk_level(self):
        """결과에 위험 등급 정보가 포함되어야 한다."""
        books = make_books(10)
        profile = make_high_risk_profile()
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        assert result.risk_level == RiskLevel.HIGH


# ---------------------------------------------------------------------------
# HIGH 위험 유저 readable_pages 필터 테스트 (Req 3.1)
# ---------------------------------------------------------------------------


class TestHighRiskReadablePages:
    """HIGH 위험 유저 완독 가능 분량 필터 검증."""

    @pytest.mark.unit
    def test_high_risk_filters_books_exceeding_readable_pages(self):
        """readable_pages × 1.2 초과 도서는 추천 결과에서 제외된다 (Req 3.1)."""
        # readable_pages = (200/250) * 30 * 10 = 240
        # max_pages = 240 × 1.2 = 288
        profile = make_high_risk_profile(
            avg_reading_speed_wpm=200,
            peak_session_minutes=30,
            next_billing_days=10,
        )
        # 288 초과 도서 포함
        books = [
            make_book(book_id="short", total_pages=200, engagement_score=9.0),
            make_book(book_id="medium", total_pages=288, engagement_score=8.0),
            make_book(
                book_id="long", total_pages=500, engagement_score=10.0
            ),  # 제외 대상
        ]
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        book_ids = [b.book_id for b in result.books]
        assert "long" not in book_ids  # 500 > 288 → 제외
        assert "short" in book_ids or "medium" in book_ids

    @pytest.mark.unit
    def test_high_risk_includes_books_within_readable_pages(self):
        """readable_pages × 1.2 이내 도서는 포함된다."""
        # readable_pages = (200/250) * 30 * 15 = 360, max = 432
        profile = make_high_risk_profile(
            avg_reading_speed_wpm=200,
            peak_session_minutes=30,
            next_billing_days=15,
        )
        books = [
            make_book(book_id="fits", total_pages=400, engagement_score=8.0),
        ]
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        assert any(b.book_id == "fits" for b in result.books)

    @pytest.mark.unit
    def test_high_risk_all_candidates_filtered_returns_fallback(self):
        """모든 후보가 readable_pages 기준을 초과하면 Fallback에 위임된다 (Req 3.5)."""
        # readable_pages = (200/250) * 30 * 1 = 24, max = 28.8 → 모든 책 제외
        profile = make_high_risk_profile(
            avg_reading_speed_wpm=200,
            peak_session_minutes=30,
            next_billing_days=1,
        )
        books = [make_book(book_id=f"long-{i}", total_pages=200) for i in range(5)]
        fallback = RecommendationResult(
            user_id="user-001",
            risk_level=RiskLevel.HIGH,
            strategy="fallback",
            books=[make_book("fb-1")],
            generated_at=NOW,
        )
        mock_fallback = MagicMock()
        mock_fallback.handle.return_value = fallback

        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = books

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=mock_fallback,
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        mock_fallback.handle.assert_called_once()
        assert result.strategy == "fallback"

    @pytest.mark.unit
    def test_readable_pages_calculation(self):
        """readable_pages 계산식 검증: speed/WORDS_PER_PAGE × session_min × billing_days."""
        avg_speed = 200.0
        session_min = 30.0
        billing_days = 20.0
        expected_readable = (avg_speed / WORDS_PER_PAGE) * session_min * billing_days
        # = (200/250) * 30 * 20 = 480

        profile = make_high_risk_profile(
            avg_reading_speed_wpm=avg_speed,
            peak_session_minutes=session_min,
            next_billing_days=billing_days,
        )
        max_pages = expected_readable * READABLE_PAGES_MARGIN  # 576

        # total_pages = 576 이내 도서: 포함 / 577 이상: 제외
        books = [
            make_book("include", total_pages=576, engagement_score=8.0),
            make_book("exclude", total_pages=577, engagement_score=9.0),
        ]
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        book_ids = [b.book_id for b in result.books]
        assert "include" in book_ids
        assert "exclude" not in book_ids


# ---------------------------------------------------------------------------
# 3단계 파이프라인 검증 (Req 3.4)
# ---------------------------------------------------------------------------


class TestPipeline:
    """ES 검색 → 리랭킹 → MMR 파이프라인 검증."""

    @pytest.mark.unit
    def test_pipeline_calls_hybrid_search(self):
        """recommend()가 SearchEngine.hybrid_search를 호출한다 (Req 3.4)."""
        books = make_books(10)
        profile = make_low_risk_profile()
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = books

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        mock_search.hybrid_search.assert_called_once()

    @pytest.mark.unit
    def test_pipeline_search_query_has_top_k_50(self):
        """검색 쿼리의 top_k는 SEARCH_CANDIDATE_SIZE(50)이어야 한다."""
        profile = make_low_risk_profile()
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        call_args = mock_search.hybrid_search.call_args[0][0]
        assert call_args.top_k == SEARCH_CANDIDATE_SIZE

    @pytest.mark.unit
    def test_final_result_contains_at_most_final_top_k_books(self):
        """최종 추천 도서 수는 FINAL_TOP_K(10) 이하여야 한다."""
        books = make_books(50)  # 충분히 많은 후보
        profile = make_low_risk_profile()
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        assert len(result.books) <= FINAL_TOP_K

    @pytest.mark.unit
    def test_recommendation_ranks_are_sequential(self):
        """추천 결과의 recommendation_rank는 1부터 순서대로 부여된다."""
        books = make_books(30)
        profile = make_low_risk_profile()
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        ranks = [b.recommendation_rank for b in result.books]
        assert ranks == list(range(1, len(ranks) + 1))


# ---------------------------------------------------------------------------
# Fallback 위임 테스트 (Req 3.5)
# ---------------------------------------------------------------------------


class TestFallbackDelegation:
    """검색 실패/빈 결과 시 Fallback 위임 검증."""

    @pytest.mark.unit
    def test_fallback_called_when_search_returns_empty(self):
        """검색 결과가 비어있으면 Fallback_Handler에 위임한다 (Req 3.5)."""
        profile = make_low_risk_profile()
        mock_fallback = MagicMock()
        mock_fallback.handle.return_value = RecommendationResult(
            user_id="user-001",
            risk_level=RiskLevel.LOW,
            strategy="fallback",
            books=[],
            generated_at=NOW,
        )
        engine = RecommendationEngine(
            search_engine=MagicMock(hybrid_search=MagicMock(return_value=[])),
            fallback_handler=mock_fallback,
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        mock_fallback.handle.assert_called_once()
        assert result.strategy == "fallback"

    @pytest.mark.unit
    def test_fallback_called_when_search_raises_exception(self):
        """SearchEngine이 예외를 던지면 Fallback_Handler에 위임한다 (Req 3.5)."""
        profile = make_low_risk_profile()
        mock_fallback = MagicMock()
        mock_fallback.handle.return_value = RecommendationResult(
            user_id="user-001",
            risk_level=RiskLevel.LOW,
            strategy="fallback",
            books=[],
            generated_at=NOW,
        )
        engine = RecommendationEngine(
            search_engine=MagicMock(
                hybrid_search=MagicMock(side_effect=ConnectionError("ES down"))
            ),
            fallback_handler=mock_fallback,
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        mock_fallback.handle.assert_called_once()
        assert result.strategy == "fallback"

    @pytest.mark.unit
    def test_fallback_not_called_when_search_returns_books(self):
        """검색 결과가 있으면 Fallback이 호출되지 않는다."""
        books = make_books(10)
        profile = make_low_risk_profile()
        mock_fallback = MagicMock()
        engine = RecommendationEngine(
            search_engine=MagicMock(hybrid_search=MagicMock(return_value=books)),
            fallback_handler=mock_fallback,
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        engine.recommend("user-001", risk)

        mock_fallback.handle.assert_not_called()

    @pytest.mark.unit
    def test_exception_from_profile_fetcher_triggers_fallback(self):
        """profile_fetcher가 예외를 던지면 Fallback에 위임하고 예외가 전파되지 않는다."""
        mock_fallback = MagicMock()
        mock_fallback.handle.return_value = RecommendationResult(
            user_id="user-001",
            risk_level=RiskLevel.LOW,
            strategy="fallback",
            books=[],
            generated_at=NOW,
        )
        engine = RecommendationEngine(
            search_engine=MagicMock(),
            fallback_handler=mock_fallback,
            profile_fetcher=MagicMock(side_effect=RuntimeError("DB 연결 실패")),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        mock_fallback.handle.assert_called_once()
        assert result.strategy == "fallback"

    @pytest.mark.unit
    def test_search_exception_does_not_propagate(self):
        """SearchEngine 예외가 recommend() 호출자에게 전파되지 않는다 (Req 3.5)."""
        profile = make_low_risk_profile()
        engine = RecommendationEngine(
            search_engine=MagicMock(
                hybrid_search=MagicMock(side_effect=RuntimeError("ES 연결 오류"))
            ),
            fallback_handler=MagicMock(
                handle=MagicMock(
                    return_value=RecommendationResult(
                        user_id="user-001",
                        risk_level=RiskLevel.LOW,
                        strategy="fallback",
                        books=[],
                        generated_at=NOW,
                    )
                )
            ),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        # 예외가 전파되지 않아야 한다
        result = engine.recommend("user-001", risk)
        assert result is not None


# ---------------------------------------------------------------------------
# 콜드 스타트 추천 전략 테스트 (Req 6.1, 6.2, 6.4)
# ---------------------------------------------------------------------------


class TestColdStartRecommendation:
    """콜드 스타트 추천 전략 검증."""

    @pytest.mark.unit
    def test_cold_start_uses_interest_genres_as_filter(self):
        """콜드 스타트 시 관심 장르를 검색 필터로 사용한다 (Req 6.2)."""
        profile = make_cold_start_profile(
            read_books_total=1,
            interest_genres=["판타지", "모험"],
        )
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        call_args: BookSearchQuery = mock_search.hybrid_search.call_args[0][0]
        assert call_args.genre_filter == ["판타지", "모험"]

    @pytest.mark.unit
    def test_cold_start_without_interest_genres_uses_no_filter(self):
        """관심 장르 없는 콜드 스타트는 장르 필터 없이 전체 인기 도서로 추천 (Req 6.4)."""
        # 관심 장르와 선호 장르 모두 명시적으로 빈 값으로 설정
        profile = {
            "avg_reading_speed_wpm": 150.0,
            "peak_session_minutes": 20.0,
            "next_billing_days": 25.0,
            "preferred_genres": [],
            "preferred_authors": [],
            "recent_books_read": [],
            "read_books_total": 0,
            "interest_genres": [],
            "risk_level": "LOW",
        }

        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        call_args: BookSearchQuery = mock_search.hybrid_search.call_args[0][0]
        assert call_args.genre_filter is None

    @pytest.mark.unit
    def test_cold_start_result_strategy_is_cold_start(self):
        """콜드 스타트 추천 결과의 strategy는 'cold_start'이어야 한다."""
        books = make_books(10)
        profile = make_cold_start_profile(read_books_total=2)
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        assert result.strategy == "cold_start"

    @pytest.mark.unit
    def test_cold_start_result_books_count_at_most_final_top_k(self):
        """콜드 스타트 추천 도서 수는 FINAL_TOP_K 이하여야 한다."""
        books = make_books(50)
        profile = make_cold_start_profile(read_books_total=1)
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        assert len(result.books) <= FINAL_TOP_K

    @pytest.mark.unit
    def test_cold_start_fallback_when_search_empty(self):
        """콜드 스타트에서 검색 결과가 비어있으면 Fallback에 위임한다."""
        profile = make_cold_start_profile(read_books_total=1)
        mock_fallback = MagicMock()
        mock_fallback.handle.return_value = RecommendationResult(
            user_id="user-001",
            risk_level=RiskLevel.LOW,
            strategy="fallback",
            books=[],
            generated_at=NOW,
        )
        engine = RecommendationEngine(
            search_engine=MagicMock(hybrid_search=MagicMock(return_value=[])),
            fallback_handler=mock_fallback,
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        mock_fallback.handle.assert_called_once()
        assert result.strategy == "fallback"


# ---------------------------------------------------------------------------
# LOW 위험 유저 추천 전략 테스트 (Req 3.3)
# ---------------------------------------------------------------------------


class TestLowRiskRecommendation:
    """LOW 위험 유저 탐색적 추천 검증."""

    @pytest.mark.unit
    def test_low_risk_uses_preferred_genres_as_filter(self):
        """LOW 유저 추천 시 선호 장르를 검색 필터로 사용한다."""
        profile = make_low_risk_profile()
        profile["preferred_genres"] = ["SF", "추리"]

        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        call_args: BookSearchQuery = mock_search.hybrid_search.call_args[0][0]
        assert call_args.genre_filter == ["SF", "추리"]

    @pytest.mark.unit
    def test_low_risk_no_max_reading_hours_filter(self):
        """LOW 유저 추천 시 최대 읽기 시간 필터를 적용하지 않는다."""
        profile = make_low_risk_profile()
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        call_args: BookSearchQuery = mock_search.hybrid_search.call_args[0][0]
        assert call_args.max_reading_hours is None


# ---------------------------------------------------------------------------
# HIGH 위험 유저 추천 전략 테스트 (Req 3.1, 3.2)
# ---------------------------------------------------------------------------


class TestHighRiskRecommendation:
    """HIGH 위험 유저 추천 전략 검증."""

    @pytest.mark.unit
    def test_high_risk_applies_engagement_score_min_filter(self):
        """HIGH 유저 추천 시 몰입도 최소값 필터를 적용한다 (Req 3.2)."""
        profile = make_high_risk_profile()
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
        )
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)
        engine.recommend("user-001", risk)

        call_args: BookSearchQuery = mock_search.hybrid_search.call_args[0][0]
        assert call_args.engagement_score_min is not None
        assert call_args.engagement_score_min > 0

    @pytest.mark.unit
    def test_high_risk_result_books_count_at_most_final_top_k(self):
        """HIGH 유저 추천 도서 수는 FINAL_TOP_K 이하여야 한다."""
        books = make_books(50)
        profile = make_high_risk_profile()
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        result = engine.recommend("user-001", risk)

        assert len(result.books) <= FINAL_TOP_K

    @pytest.mark.unit
    def test_high_risk_with_zero_reading_speed_falls_back(self):
        """읽기 속도가 0이면 readable_pages를 계산할 수 없어 페이지 필터가 비활성화된다."""
        # 읽기 속도 0이어도 검색 결과가 있으면 필터 없이 리랭킹만 수행
        profile = make_high_risk_profile(avg_reading_speed_wpm=0)
        books = make_books(10)
        engine = build_engine(search_results=books, profile=profile)
        risk = make_risk_assessment(risk_level=RiskLevel.HIGH)

        # 예외 없이 결과를 반환해야 한다
        result = engine.recommend("user-001", risk)
        assert result is not None


# ---------------------------------------------------------------------------
# 임베딩 클라이언트 통합 테스트
# ---------------------------------------------------------------------------


class TestEmbeddingClientIntegration:
    """EmbeddingClient 선택적 통합 검증."""

    @pytest.mark.unit
    def test_embedding_client_called_when_provided(self):
        """EmbeddingClient가 제공되면 embed()가 호출된다."""
        profile = make_low_risk_profile()
        mock_embed_client = MagicMock()
        mock_embed_client.embed.return_value = [0.1] * 768
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
            embedding_client=mock_embed_client,
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        mock_embed_client.embed.assert_called_once()

    @pytest.mark.unit
    def test_embedding_failure_does_not_break_recommendation(self):
        """EmbeddingClient 실패 시에도 추천이 정상 동작해야 한다."""
        profile = make_low_risk_profile()
        mock_embed_client = MagicMock()
        mock_embed_client.embed.side_effect = RuntimeError("임베딩 서버 다운")
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
            embedding_client=mock_embed_client,
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)

        result = engine.recommend("user-001", risk)

        # 임베딩 실패해도 결과 반환
        assert result is not None

    @pytest.mark.unit
    def test_no_embedding_client_uses_none_vector(self):
        """EmbeddingClient 없으면 vector_embedding이 None으로 검색된다."""
        profile = make_low_risk_profile()
        mock_search = MagicMock()
        mock_search.hybrid_search.return_value = make_books(10)

        engine = RecommendationEngine(
            search_engine=mock_search,
            fallback_handler=MagicMock(),
            profile_fetcher=MagicMock(return_value=profile),
            embedding_client=None,
        )
        risk = make_risk_assessment(risk_level=RiskLevel.LOW)
        engine.recommend("user-001", risk)

        call_args: BookSearchQuery = mock_search.hybrid_search.call_args[0][0]
        assert call_args.vector_embedding is None


# ---------------------------------------------------------------------------
# _build_text_query 헬퍼 테스트
# ---------------------------------------------------------------------------


class TestBuildTextQuery:
    """_build_text_query 헬퍼 함수 검증."""

    @pytest.mark.unit
    def test_text_query_includes_preferred_genres(self):
        """선호 장르가 텍스트 쿼리에 포함된다."""
        engine = build_engine()
        profile = {"preferred_genres": ["소설", "추리"], "preferred_authors": []}
        query = engine._build_text_query(profile)
        assert "소설" in query
        assert "추리" in query

    @pytest.mark.unit
    def test_text_query_includes_preferred_authors(self):
        """선호 작가가 텍스트 쿼리에 포함된다."""
        engine = build_engine()
        profile = {"preferred_genres": [], "preferred_authors": ["작가A", "작가B"]}
        query = engine._build_text_query(profile)
        assert "작가A" in query

    @pytest.mark.unit
    def test_text_query_returns_none_when_no_preferences(self):
        """선호 장르/작가 모두 없으면 None을 반환한다."""
        engine = build_engine()
        profile = {"preferred_genres": [], "preferred_authors": []}
        query = engine._build_text_query(profile)
        assert query is None
