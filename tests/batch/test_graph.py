"""LangGraph 추천 상태 머신 단위 테스트.

각 노드 함수를 독립적으로 테스트하고, 전체 그래프의 주요 분기 흐름을 검증한다.

Requirements: 3.1, 3.2, 3.3, 6.1, 6.2, 6.3
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.batch.graph import (
    RecommendationState,
    build_recommendation_graph,
    make_cache_result_node,
    make_check_cold_start_node,
    make_classify_risk_node,
    make_cold_start_recommend_node,
    make_fallback_route_node,
    make_generate_reasons_node,
    make_high_risk_recommend_node,
    make_load_profile_node,
    make_low_risk_recommend_node,
    make_rerank_node,
    route_after_check_cold_start,
    route_after_classify_risk,
    route_after_load_profile,
    route_after_recommend,
)
from src.models import (
    RecommendationResult,
    RecommendedBook,
    RiskAssessment,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


def _make_book(
    book_id: str = "book-1",
    title: str = "테스트 도서",
    author: str = "작가A",
    engagement_score: float = 8.0,
    total_pages: int = 200,
    genre: str = "소설",
) -> RecommendedBook:
    return RecommendedBook(
        book_id=book_id,
        title=title,
        author=author,
        estimated_reading_hours=2.0,
        engagement_score=engagement_score,
        recommendation_rank=1,
        total_pages=total_pages,
        genre=genre,
    )


def _make_profile(
    read_books_total: int = 5,
    risk_level: str = "LOW",
    avg_reading_speed_wpm: float = 200.0,
    next_billing_days: float = 20.0,
    peak_session_minutes: float = 30.0,
    preferred_genres: list[str] | None = None,
    preferred_authors: list[str] | None = None,
) -> dict:
    return {
        "read_books_total": read_books_total,
        "risk_level": risk_level,
        "avg_reading_speed_wpm": avg_reading_speed_wpm,
        "next_billing_days": next_billing_days,
        "peak_session_minutes": peak_session_minutes,
        "preferred_genres": preferred_genres or ["소설", "SF"],
        "preferred_authors": preferred_authors or ["작가A"],
        "recent_books_read": [],
        "interest_genres": ["소설"],
    }


def _make_risk_assessment(
    user_id: str = "user-001",
    risk_level: RiskLevel = RiskLevel.LOW,
) -> RiskAssessment:
    return RiskAssessment(
        user_id=user_id,
        risk_level=risk_level,
        completed_books_last_30d=1,
        subscription_months=2,
        assessed_at=datetime.now(tz=timezone.utc),
        fallback_reason=None,
    )


# ---------------------------------------------------------------------------
# load_profile 노드 테스트
# ---------------------------------------------------------------------------


class TestLoadProfileNode:
    def test_success(self):
        """프로파일 로드 성공 시 profile 설정, error=None."""
        profile = _make_profile()
        fetcher = MagicMock(return_value=profile)
        node = make_load_profile_node(fetcher)

        state: RecommendationState = {"user_id": "user-001"}
        result = node(state)

        assert result["profile"] == profile
        assert result["error"] is None
        fetcher.assert_called_once_with("user-001")

    def test_failure(self):
        """프로파일 로드 실패 시 profile=None, error 설정."""
        fetcher = MagicMock(side_effect=Exception("DB 연결 실패"))
        node = make_load_profile_node(fetcher)

        state: RecommendationState = {"user_id": "user-001"}
        result = node(state)

        assert result["profile"] is None
        assert result["error"] is not None
        assert "DB 연결 실패" in result["error"]


# ---------------------------------------------------------------------------
# check_cold_start 노드 테스트
# ---------------------------------------------------------------------------


class TestCheckColdStartNode:
    def test_cold_start_true_below_threshold(self):
        """read_books_total < 3 → is_cold_start=True."""
        node = make_check_cold_start_node(cold_start_threshold=3)
        state: RecommendationState = {
            "user_id": "user-001",
            "profile": {"read_books_total": 2},
        }
        result = node(state)
        assert result["is_cold_start"] is True

    def test_cold_start_false_at_threshold(self):
        """read_books_total == 3 → is_cold_start=False (경계값)."""
        node = make_check_cold_start_node(cold_start_threshold=3)
        state: RecommendationState = {
            "user_id": "user-001",
            "profile": {"read_books_total": 3},
        }
        result = node(state)
        assert result["is_cold_start"] is False

    def test_cold_start_false_above_threshold(self):
        """read_books_total > 3 → is_cold_start=False."""
        node = make_check_cold_start_node(cold_start_threshold=3)
        state: RecommendationState = {
            "user_id": "user-001",
            "profile": {"read_books_total": 10},
        }
        result = node(state)
        assert result["is_cold_start"] is False

    def test_cold_start_zero(self):
        """read_books_total=0 → is_cold_start=True."""
        node = make_check_cold_start_node(cold_start_threshold=3)
        state: RecommendationState = {
            "user_id": "user-001",
            "profile": {"read_books_total": 0},
        }
        result = node(state)
        assert result["is_cold_start"] is True

    def test_missing_profile(self):
        """profile이 없을 경우 기본값 0 사용 → is_cold_start=True."""
        node = make_check_cold_start_node(cold_start_threshold=3)
        state: RecommendationState = {"user_id": "user-001", "profile": None}
        result = node(state)
        assert result["is_cold_start"] is True


# ---------------------------------------------------------------------------
# classify_risk 노드 테스트
# ---------------------------------------------------------------------------


class TestClassifyRiskNode:
    def test_high_risk(self):
        """HIGH 위험 판정 시 risk_assessment에 HIGH 반환."""
        assessment = _make_risk_assessment(risk_level=RiskLevel.HIGH)
        classifier = MagicMock()
        classifier.classify.return_value = assessment

        node = make_classify_risk_node(classifier)
        state: RecommendationState = {"user_id": "user-001"}
        result = node(state)

        assert result["risk_assessment"].risk_level == RiskLevel.HIGH

    def test_low_risk(self):
        """LOW 위험 판정 시 risk_assessment에 LOW 반환."""
        assessment = _make_risk_assessment(risk_level=RiskLevel.LOW)
        classifier = MagicMock()
        classifier.classify.return_value = assessment

        node = make_classify_risk_node(classifier)
        state: RecommendationState = {"user_id": "user-001"}
        result = node(state)

        assert result["risk_assessment"].risk_level == RiskLevel.LOW

    def test_classifier_failure_fallback_to_low(self):
        """분류기 예외 발생 시 LOW 기본값 반환."""
        classifier = MagicMock()
        classifier.classify.side_effect = Exception("DB 오류")

        node = make_classify_risk_node(classifier)
        state: RecommendationState = {"user_id": "user-001"}
        result = node(state)

        assert result["risk_assessment"].risk_level == RiskLevel.LOW
        assert result["risk_assessment"].fallback_reason is not None


# ---------------------------------------------------------------------------
# 추천 노드 테스트 (HIGH/LOW/cold_start)
# ---------------------------------------------------------------------------


class TestRecommendNodes:
    def _make_engine(self, books: list[RecommendedBook]) -> MagicMock:
        engine = MagicMock()
        engine._recommend_high_risk.return_value = books
        engine._recommend_low_risk.return_value = books
        engine._recommend_cold_start.return_value = books
        return engine

    def test_high_risk_recommend_success(self):
        books = [_make_book(book_id=f"book-{i}") for i in range(5)]
        engine = self._make_engine(books)
        node = make_high_risk_recommend_node(engine)

        state: RecommendationState = {
            "user_id": "user-001",
            "profile": _make_profile(),
            "risk_assessment": _make_risk_assessment(risk_level=RiskLevel.HIGH),
        }
        result = node(state)

        assert result["books"] == books
        assert result["strategy"] == "high_risk"

    def test_low_risk_recommend_success(self):
        books = [_make_book(book_id=f"book-{i}") for i in range(3)]
        engine = self._make_engine(books)
        node = make_low_risk_recommend_node(engine)

        state: RecommendationState = {
            "user_id": "user-001",
            "profile": _make_profile(),
        }
        result = node(state)

        assert result["books"] == books
        assert result["strategy"] == "low_risk"

    def test_cold_start_recommend_success(self):
        books = [_make_book(book_id=f"popular-{i}") for i in range(5)]
        engine = self._make_engine(books)
        node = make_cold_start_recommend_node(engine)

        state: RecommendationState = {
            "user_id": "user-001",
            "profile": _make_profile(read_books_total=1),
        }
        result = node(state)

        assert result["books"] == books
        assert result["strategy"] == "cold_start"

    def test_recommend_engine_failure_returns_empty(self):
        """엔진 예외 발생 시 빈 목록 반환."""
        engine = MagicMock()
        engine._recommend_high_risk.side_effect = Exception("검색 실패")
        node = make_high_risk_recommend_node(engine)

        state: RecommendationState = {
            "user_id": "user-001",
            "profile": _make_profile(),
            "risk_assessment": _make_risk_assessment(risk_level=RiskLevel.HIGH),
        }
        result = node(state)

        assert result["books"] == []
        assert result["error"] is not None


# ---------------------------------------------------------------------------
# rerank 노드 테스트
# ---------------------------------------------------------------------------


class TestRerankNode:
    def test_rerank_high_risk_returns_sorted(self):
        """HIGH 전략에서 리랭킹 후 도서 목록이 반환된다."""
        engine = MagicMock()
        node = make_rerank_node(engine)

        books = [
            _make_book(book_id="b1", engagement_score=5.0, total_pages=100),
            _make_book(book_id="b2", engagement_score=9.0, total_pages=100),
        ]
        profile = _make_profile()
        state: RecommendationState = {
            "user_id": "user-001",
            "books": books,
            "strategy": "high_risk",
            "profile": profile,
        }
        result = node(state)

        assert len(result["books"]) > 0

    def test_rerank_cold_start_passthrough(self):
        """cold_start 전략은 리랭킹 없이 그대로 반환."""
        engine = MagicMock()
        node = make_rerank_node(engine)

        books = [_make_book(book_id=f"b{i}") for i in range(3)]
        state: RecommendationState = {
            "user_id": "user-001",
            "books": books,
            "strategy": "cold_start",
            "profile": _make_profile(),
        }
        result = node(state)

        assert result["books"] == books

    def test_rerank_empty_books(self):
        """도서 목록이 비어 있으면 빈 목록 반환."""
        engine = MagicMock()
        node = make_rerank_node(engine)

        state: RecommendationState = {
            "user_id": "user-001",
            "books": [],
            "strategy": "low_risk",
            "profile": _make_profile(),
        }
        result = node(state)

        assert result["books"] == []


# ---------------------------------------------------------------------------
# generate_reasons 노드 테스트
# ---------------------------------------------------------------------------


class TestGenerateReasonsNode:
    def test_generates_reasons_for_all_books(self):
        """모든 도서에 대해 사유 문구가 생성된다."""
        reason_gen = MagicMock()
        reason_gen.generate.return_value = "훌륭한 도서예요."
        node = make_generate_reasons_node(reason_gen)

        books = [_make_book(book_id=f"book-{i}") for i in range(3)]
        state: RecommendationState = {
            "user_id": "user-001",
            "books": books,
            "profile": _make_profile(),
        }
        result = node(state)

        assert len(result["reasons"]) == 3
        for b in books:
            assert b.book_id in result["reasons"]
            assert result["reasons"][b.book_id] == "훌륭한 도서예요."

    def test_fallback_reason_on_generator_failure(self):
        """reason_generator 예외 발생 시 기본 문구로 대체된다."""
        reason_gen = MagicMock()
        reason_gen.generate.side_effect = Exception("LLM 오류")
        node = make_generate_reasons_node(reason_gen)

        books = [_make_book(book_id="book-1", genre="소설")]
        state: RecommendationState = {
            "user_id": "user-001",
            "books": books,
            "profile": _make_profile(),
        }
        result = node(state)

        assert "book-1" in result["reasons"]
        assert len(result["reasons"]["book-1"]) > 0  # 기본 문구 있음

    def test_no_reason_generator_uses_default(self):
        """reason_generator=None이면 기본 문구 사용."""
        node = make_generate_reasons_node(None)

        books = [_make_book(book_id="book-1", genre="SF")]
        state: RecommendationState = {
            "user_id": "user-001",
            "books": books,
            "profile": _make_profile(),
        }
        result = node(state)

        assert "book-1" in result["reasons"]
        assert result["reasons"]["book-1"] != ""

    def test_empty_books_returns_empty_reasons(self):
        """도서 목록이 비어 있으면 빈 reasons 반환."""
        node = make_generate_reasons_node(None)
        state: RecommendationState = {
            "user_id": "user-001",
            "books": [],
            "profile": _make_profile(),
        }
        result = node(state)

        assert result["reasons"] == {}


# ---------------------------------------------------------------------------
# fallback_route 노드 테스트
# ---------------------------------------------------------------------------


class TestFallbackRouteNode:
    def test_fallback_with_handler(self):
        """FallbackHandler가 있으면 결과를 반환한다."""
        books = [_make_book(book_id="popular-1")]
        fallback_response = MagicMock()
        fallback_response.books = books

        handler = MagicMock()
        handler.handle.return_value = fallback_response
        node = make_fallback_route_node(handler)

        state: RecommendationState = {
            "user_id": "user-001",
            "error": "프로파일 없음",
        }
        result = node(state)

        assert result["strategy"] == "fallback"
        assert result["books"] == books

    def test_fallback_without_handler(self):
        """FallbackHandler=None이면 빈 목록 + fallback 전략 반환."""
        node = make_fallback_route_node(None)

        state: RecommendationState = {
            "user_id": "user-001",
            "error": "프로파일 없음",
        }
        result = node(state)

        assert result["strategy"] == "fallback"
        assert result["books"] == []
        assert result["reasons"] == {}

    def test_fallback_handler_exception_returns_empty(self):
        """FallbackHandler 예외 발생 시 빈 목록 반환."""
        handler = MagicMock()
        handler.handle.side_effect = Exception("Redis 오류")
        node = make_fallback_route_node(handler)

        state: RecommendationState = {
            "user_id": "user-001",
            "error": "오류",
        }
        result = node(state)

        assert result["strategy"] == "fallback"
        assert result["books"] == []


# ---------------------------------------------------------------------------
# cache_result 노드 테스트
# ---------------------------------------------------------------------------


class TestCacheResultNode:
    def test_cache_stores_result(self):
        """도서 목록이 있으면 cache_store.set이 호출된다."""
        cache_store = MagicMock()
        node = make_cache_result_node(cache_store)

        books = [_make_book(book_id="book-1")]
        state: RecommendationState = {
            "user_id": "user-001",
            "books": books,
            "reasons": {"book-1": "좋은 책이에요."},
            "strategy": "low_risk",
            "risk_assessment": _make_risk_assessment(),
        }
        node(state)

        cache_store.set.assert_called_once()
        call_args = cache_store.set.call_args
        assert call_args[0][0] == "user-001"  # user_id

    def test_cache_skips_empty_books(self):
        """도서 목록이 비어 있으면 cache_store.set 호출 없음."""
        cache_store = MagicMock()
        node = make_cache_result_node(cache_store)

        state: RecommendationState = {
            "user_id": "user-001",
            "books": [],
            "reasons": {},
            "strategy": "fallback",
        }
        node(state)

        cache_store.set.assert_not_called()

    def test_cache_none_skips_silently(self):
        """cache_store=None이면 오류 없이 통과."""
        node = make_cache_result_node(None)
        books = [_make_book()]
        state: RecommendationState = {
            "user_id": "user-001",
            "books": books,
            "reasons": {},
            "strategy": "low_risk",
        }
        # 예외 없이 실행되어야 함
        result = node(state)
        assert "books" in result


# ---------------------------------------------------------------------------
# 조건부 엣지 라우터 테스트
# ---------------------------------------------------------------------------


class TestRouters:
    def test_route_after_load_profile_success(self):
        state: RecommendationState = {"user_id": "u", "profile": {}, "error": None}
        assert route_after_load_profile(state) == "check_cold_start"

    def test_route_after_load_profile_failure(self):
        state: RecommendationState = {
            "user_id": "u",
            "profile": None,
            "error": "오류",
        }
        assert route_after_load_profile(state) == "fallback_route"

    def test_route_after_check_cold_start_true(self):
        state: RecommendationState = {"user_id": "u", "is_cold_start": True}
        assert route_after_check_cold_start(state) == "cold_start_recommend"

    def test_route_after_check_cold_start_false(self):
        state: RecommendationState = {"user_id": "u", "is_cold_start": False}
        assert route_after_check_cold_start(state) == "classify_risk"

    def test_route_after_classify_risk_high(self):
        state: RecommendationState = {
            "user_id": "u",
            "risk_assessment": _make_risk_assessment(risk_level=RiskLevel.HIGH),
        }
        assert route_after_classify_risk(state) == "high_risk_recommend"

    def test_route_after_classify_risk_low(self):
        state: RecommendationState = {
            "user_id": "u",
            "risk_assessment": _make_risk_assessment(risk_level=RiskLevel.LOW),
        }
        assert route_after_classify_risk(state) == "low_risk_recommend"

    def test_route_after_classify_risk_none(self):
        """risk_assessment가 None이면 LOW로 처리."""
        state: RecommendationState = {"user_id": "u", "risk_assessment": None}
        assert route_after_classify_risk(state) == "low_risk_recommend"

    def test_route_after_recommend_with_books(self):
        state: RecommendationState = {
            "user_id": "u",
            "books": [_make_book()],
        }
        assert route_after_recommend(state) == "rerank"

    def test_route_after_recommend_empty(self):
        state: RecommendationState = {"user_id": "u", "books": []}
        assert route_after_recommend(state) == "fallback_route"


# ---------------------------------------------------------------------------
# build_recommendation_graph 통합 흐름 테스트
# ---------------------------------------------------------------------------


class TestBuildRecommendationGraph:
    """전체 그래프를 빌드하고 주요 분기 흐름을 검증한다."""

    def _make_graph(
        self,
        profile: dict | None = None,
        risk_level: RiskLevel = RiskLevel.LOW,
        books: list[RecommendedBook] | None = None,
        profile_raises: bool = False,
    ):
        if books is None:
            books = [_make_book(book_id=f"book-{i}") for i in range(5)]

        # profile_fetcher
        if profile_raises:
            profile_fetcher = MagicMock(side_effect=Exception("프로파일 오류"))
        else:
            profile_fetcher = MagicMock(return_value=profile or _make_profile())

        # risk_classifier
        assessment = _make_risk_assessment(risk_level=risk_level)
        risk_classifier = MagicMock()
        risk_classifier.classify.return_value = assessment

        # recommendation_engine
        engine = MagicMock()
        engine._recommend_high_risk.return_value = books
        engine._recommend_low_risk.return_value = books
        engine._recommend_cold_start.return_value = books

        graph = build_recommendation_graph(
            profile_fetcher=profile_fetcher,
            risk_classifier=risk_classifier,
            recommendation_engine=engine,
            reason_generator=None,
            fallback_handler=None,
            cache_store=None,
        )
        return graph

    def test_graph_compiles(self):
        """그래프가 예외 없이 컴파일된다."""
        graph = self._make_graph()
        assert graph is not None

    def test_low_risk_path(self):
        """LOW 위험 경로: load_profile → check_cold_start → classify_risk → low_risk_recommend → rerank → generate_reasons → cache_result."""
        profile = _make_profile(read_books_total=5, risk_level="LOW")
        graph = self._make_graph(profile=profile, risk_level=RiskLevel.LOW)

        final_state = graph.invoke({"user_id": "user-001"})

        assert final_state["strategy"] == "low_risk"
        assert len(final_state["books"]) > 0
        assert isinstance(final_state["reasons"], dict)

    def test_high_risk_path(self):
        """HIGH 위험 경로: low_risk_recommend 대신 high_risk_recommend 호출."""
        profile = _make_profile(read_books_total=5, risk_level="HIGH")
        graph = self._make_graph(profile=profile, risk_level=RiskLevel.HIGH)

        final_state = graph.invoke({"user_id": "user-002"})

        assert final_state["strategy"] == "high_risk"
        assert len(final_state["books"]) > 0

    def test_cold_start_path(self):
        """콜드 스타트 경로: read_books_total < 3 → cold_start_recommend."""
        profile = _make_profile(read_books_total=1)
        graph = self._make_graph(profile=profile, risk_level=RiskLevel.LOW)

        final_state = graph.invoke({"user_id": "user-003"})

        assert final_state["strategy"] == "cold_start"
        assert len(final_state["books"]) > 0

    def test_profile_load_failure_fallback(self):
        """프로파일 로드 실패 시 fallback 전략으로 종료."""
        graph = self._make_graph(profile_raises=True)

        final_state = graph.invoke({"user_id": "user-004"})

        assert final_state["strategy"] == "fallback"

    def test_empty_books_triggers_fallback(self):
        """추천 결과가 비어 있으면 fallback_route로 분기."""
        profile = _make_profile(read_books_total=5, risk_level="LOW")
        graph = self._make_graph(profile=profile, books=[])

        final_state = graph.invoke({"user_id": "user-005"})

        assert final_state["strategy"] == "fallback"

    def test_reasons_not_empty_on_success(self):
        """추천 성공 시 reasons dict가 비어 있지 않다."""
        books = [_make_book(book_id=f"b{i}", genre="SF") for i in range(3)]
        graph = self._make_graph(books=books)

        final_state = graph.invoke({"user_id": "user-006"})

        if final_state["strategy"] != "fallback":
            assert len(final_state["reasons"]) > 0
            for book_id in final_state["reasons"]:
                assert final_state["reasons"][book_id] != ""

    def test_graph_with_cache_store(self):
        """cache_store가 주입되면 set이 호출된다."""
        books = [_make_book(book_id=f"b{i}") for i in range(3)]
        profile = _make_profile(read_books_total=5)
        assessment = _make_risk_assessment()

        cache_store = MagicMock()
        profile_fetcher = MagicMock(return_value=profile)
        risk_classifier = MagicMock()
        risk_classifier.classify.return_value = assessment

        engine = MagicMock()
        engine._recommend_low_risk.return_value = books
        engine._recommend_high_risk.return_value = books
        engine._recommend_cold_start.return_value = books

        graph = build_recommendation_graph(
            profile_fetcher=profile_fetcher,
            risk_classifier=risk_classifier,
            recommendation_engine=engine,
            cache_store=cache_store,
        )
        graph.invoke({"user_id": "user-007"})

        cache_store.set.assert_called_once()

    def test_cold_start_threshold_boundary(self):
        """read_books_total=3 (경계값)은 콜드 스타트가 아니다."""
        profile = _make_profile(read_books_total=3)
        books = [_make_book(book_id=f"b{i}") for i in range(3)]
        assessment = _make_risk_assessment(risk_level=RiskLevel.LOW)

        profile_fetcher = MagicMock(return_value=profile)
        risk_classifier = MagicMock()
        risk_classifier.classify.return_value = assessment
        engine = MagicMock()
        engine._recommend_low_risk.return_value = books
        engine._recommend_high_risk.return_value = books
        engine._recommend_cold_start.return_value = books

        graph = build_recommendation_graph(
            profile_fetcher=profile_fetcher,
            risk_classifier=risk_classifier,
            recommendation_engine=engine,
        )
        final_state = graph.invoke({"user_id": "user-008"})

        # 경계값 3은 cold_start가 아니므로 low_risk 또는 high_risk 전략
        assert final_state["strategy"] in ("low_risk", "high_risk")
