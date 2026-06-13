"""RAGContextBuilder 단위 테스트.

build_context(), _build_user_summary(), 토큰 예산 관리 로직을 검증한다.
SearchEngine은 unittest.mock으로 대체한다.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from src.llm.rag_builder import (
    RAGContextBuilder,
    _BUDGET_BOOK_INFO,
    _BUDGET_RAG_CHUNKS,
    _BUDGET_TOTAL,
    _BUDGET_USER_SUMMARY,
    _CHARS_PER_TOKEN,
    _estimate_tokens,
    _reading_time_label,
    _truncate_to_token_budget,
)
from src.models import RecommendedBook


# ---------------------------------------------------------------------------
# 공통 헬퍼 및 픽스처
# ---------------------------------------------------------------------------


def _make_book(
    book_id: str = "book-001",
    title: str = "테스트 도서",
    author: str = "테스트 작가",
    total_pages: int = 200,
    engagement_score: float = 7.5,
    genre: str | None = "소설",
) -> RecommendedBook:
    return RecommendedBook(
        book_id=book_id,
        title=title,
        author=author,
        estimated_reading_hours=3.0,
        engagement_score=engagement_score,
        recommendation_rank=1,
        total_pages=total_pages,
        genre=genre,
    )


def _make_profile(
    subscription_months: int = 4,
    completed_books_last_30d: int = 0,
    peak_reading_hour: int | None = 19,
    next_billing_days: int = 10,
    avg_reading_speed_wpm: float = 200.0,
) -> dict[str, Any]:
    return {
        "subscription_months": subscription_months,
        "completed_books_last_30d": completed_books_last_30d,
        "peak_reading_hour": peak_reading_hour,
        "next_billing_days": next_billing_days,
        "avg_reading_speed_wpm": avg_reading_speed_wpm,
    }


def _make_mock_search_engine(chunks: list[dict]) -> MagicMock:
    engine = MagicMock()
    engine.retrieve_chunks.return_value = chunks
    return engine


# ---------------------------------------------------------------------------
# 토큰 추정 헬퍼 테스트
# ---------------------------------------------------------------------------


class TestEstimateTokens:
    def test_empty_string_returns_1(self):
        """빈 문자열은 최소 1 토큰으로 추정된다."""
        assert _estimate_tokens("") == 1

    def test_two_chars_returns_1(self):
        """2글자 문자열은 1 토큰."""
        assert _estimate_tokens("가나") == 1

    def test_four_chars_returns_2(self):
        """4글자 문자열은 2 토큰."""
        assert _estimate_tokens("가나다라") == 2

    def test_proportional_to_length(self):
        """토큰 수는 문자 수의 절반과 같다."""
        text = "가" * 100
        assert _estimate_tokens(text) == 50


class TestTruncateToTokenBudget:
    def test_short_text_unchanged(self):
        """예산 이내의 텍스트는 변경되지 않는다."""
        text = "짧은 텍스트"
        assert _truncate_to_token_budget(text, budget=200) == text

    def test_long_text_truncated(self):
        """예산 초과 텍스트는 잘린다."""
        text = "가" * 1000
        result = _truncate_to_token_budget(text, budget=100)
        assert len(result) == 100 * _CHARS_PER_TOKEN

    def test_exact_budget_unchanged(self):
        """정확히 예산에 맞는 텍스트는 그대로다."""
        text = "가" * 200  # 200 chars == 100 tokens
        result = _truncate_to_token_budget(text, budget=100)
        assert result == text


# ---------------------------------------------------------------------------
# _reading_time_label 테스트
# ---------------------------------------------------------------------------


class TestReadingTimeLabel:
    def test_none_returns_unknown(self):
        assert _reading_time_label(None) == "미확인 시간대"

    def test_morning_hours(self):
        for hour in [5, 6, 7, 8, 9]:
            assert _reading_time_label(hour) == "아침 시간대"

    def test_lunch_hours(self):
        for hour in [12, 13]:
            assert _reading_time_label(hour) == "점심 시간대"

    def test_evening_commute_hours(self):
        for hour in [17, 18, 19, 20, 21]:
            assert _reading_time_label(hour) == "저녁/출퇴근 시간대"

    def test_late_night_hours(self):
        for hour in [22, 23, 0, 1, 2]:
            assert _reading_time_label(hour) == "심야 시간대"

    def test_other_hours_return_daytime(self):
        for hour in [10, 11, 14, 15, 16]:
            assert _reading_time_label(hour) == "낮 시간대"


# ---------------------------------------------------------------------------
# _build_user_summary 테스트
# ---------------------------------------------------------------------------


class TestBuildUserSummary:
    def setup_method(self):
        self.builder = RAGContextBuilder(search_engine=None)

    def test_includes_subscription_months(self):
        profile = _make_profile(subscription_months=6)
        summary = self.builder._build_user_summary(profile)
        assert "6개월차" in summary

    def test_includes_completed_books(self):
        profile = _make_profile(completed_books_last_30d=3)
        summary = self.builder._build_user_summary(profile)
        assert "3권" in summary

    def test_includes_next_billing_days(self):
        profile = _make_profile(next_billing_days=15)
        summary = self.builder._build_user_summary(profile)
        assert "15일" in summary

    def test_includes_avg_reading_speed(self):
        profile = _make_profile(avg_reading_speed_wpm=250.0)
        summary = self.builder._build_user_summary(profile)
        assert "250" in summary
        assert "wpm" in summary

    def test_includes_reading_time_label(self):
        profile = _make_profile(peak_reading_hour=19)
        summary = self.builder._build_user_summary(profile)
        assert "저녁/출퇴근 시간대" in summary

    def test_missing_keys_use_defaults(self):
        """프로파일에 키가 없어도 오류 없이 기본값으로 처리된다."""
        summary = self.builder._build_user_summary({})
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_within_token_budget(self):
        """요약 문자열이 100 토큰 이내다."""
        profile = _make_profile()
        summary = self.builder._build_user_summary(profile)
        assert _estimate_tokens(summary) <= _BUDGET_USER_SUMMARY

    def test_none_peak_reading_hour(self):
        """peak_reading_hour가 None이면 '미확인 시간대'가 포함된다."""
        profile = _make_profile(peak_reading_hour=None)
        summary = self.builder._build_user_summary(profile)
        assert "미확인 시간대" in summary


# ---------------------------------------------------------------------------
# build_context — search_engine=None (RAG 청크 없음) 테스트
# ---------------------------------------------------------------------------


class TestBuildContextWithoutSearchEngine:
    def setup_method(self):
        self.builder = RAGContextBuilder(search_engine=None)
        self.profile = _make_profile()
        self.book = _make_book()

    def test_returns_string(self):
        result = self.builder.build_context(self.profile, self.book)
        assert isinstance(result, str)

    def test_contains_user_info_section(self):
        result = self.builder.build_context(self.profile, self.book)
        assert "[독자 정보]" in result

    def test_contains_book_info_section(self):
        result = self.builder.build_context(self.profile, self.book)
        assert "[도서 정보]" in result

    def test_does_not_contain_chunk_section(self):
        """search_engine이 None이면 도서 컨텍스트 섹션이 없다."""
        result = self.builder.build_context(self.profile, self.book)
        assert "[도서 컨텍스트]" not in result

    def test_contains_book_title(self):
        result = self.builder.build_context(self.profile, self.book)
        assert self.book.title in result

    def test_contains_book_author(self):
        result = self.builder.build_context(self.profile, self.book)
        assert self.book.author in result

    def test_within_total_token_budget(self):
        result = self.builder.build_context(self.profile, self.book)
        assert _estimate_tokens(result) <= _BUDGET_TOTAL

    def test_engagement_score_in_book_info(self):
        book = _make_book(engagement_score=8.5)
        result = self.builder.build_context(self.profile, book)
        assert "8.5" in result

    def test_total_pages_in_book_info(self):
        book = _make_book(total_pages=350)
        result = self.builder.build_context(self.profile, book)
        assert "350" in result

    def test_genre_in_book_info(self):
        book = _make_book(genre="SF")
        result = self.builder.build_context(self.profile, book)
        assert "SF" in result

    def test_none_genre_shows_default(self):
        book = _make_book(genre=None)
        result = self.builder.build_context(self.profile, book)
        assert "미분류" in result


# ---------------------------------------------------------------------------
# build_context — search_engine 있음 (RAG 청크 포함) 테스트
# ---------------------------------------------------------------------------


class TestBuildContextWithSearchEngine:
    def setup_method(self):
        self.profile = _make_profile()
        self.book = _make_book()

    def test_contains_chunk_section_when_chunks_returned(self):
        chunks = [
            {"chunk_id": "c1", "chunk_text": "도서 내용 청크 예시.", "similarity": 0.9}
        ]
        engine = _make_mock_search_engine(chunks)
        builder = RAGContextBuilder(search_engine=engine)
        result = builder.build_context(self.profile, self.book)
        assert "[도서 컨텍스트]" in result
        assert "도서 내용 청크 예시." in result

    def test_no_chunk_section_when_empty_chunks(self):
        """청크가 없으면 도서 컨텍스트 섹션이 생략된다."""
        engine = _make_mock_search_engine([])
        builder = RAGContextBuilder(search_engine=engine)
        result = builder.build_context(self.profile, self.book)
        assert "[도서 컨텍스트]" not in result

    def test_retrieve_chunks_called_with_correct_book_id(self):
        chunks = [{"chunk_text": "내용"}]
        engine = _make_mock_search_engine(chunks)
        builder = RAGContextBuilder(search_engine=engine)
        builder.build_context(self.profile, self.book)
        engine.retrieve_chunks.assert_called_once()
        call_kwargs = engine.retrieve_chunks.call_args
        assert (
            call_kwargs[1].get("book_id") == self.book.book_id
            or call_kwargs[0][0] == self.book.book_id
        )

    def test_chunk_section_within_budget(self):
        """RAG 청크 섹션이 250 토큰 이내다."""
        # 큰 청크 3개 생성
        large_text = "가" * 600  # 각 300 tokens
        chunks = [{"chunk_text": large_text} for _ in range(3)]
        engine = _make_mock_search_engine(chunks)
        builder = RAGContextBuilder(search_engine=engine)
        result = builder.build_context(self.profile, self.book)
        # 전체 토큰 예산 내 보장
        assert _estimate_tokens(result) <= _BUDGET_TOTAL

    def test_total_context_within_budget_with_chunks(self):
        chunks = [
            {"chunk_text": "첫 번째 청크 내용입니다."},
            {"chunk_text": "두 번째 청크 내용입니다."},
            {"chunk_text": "세 번째 청크 내용입니다."},
        ]
        engine = _make_mock_search_engine(chunks)
        builder = RAGContextBuilder(search_engine=engine)
        result = builder.build_context(self.profile, self.book)
        assert _estimate_tokens(result) <= _BUDGET_TOTAL

    def test_chunk_count_reduced_when_exceeds_budget(self):
        """청크가 예산을 초과하면 청크 수를 줄인다."""
        # 각 청크가 200 tokens (400자) — 3개 합치면 600 tokens으로 예산(250) 초과
        large_chunk = "가" * 400
        chunks = [
            {"chunk_text": large_chunk},
            {"chunk_text": large_chunk},
            {"chunk_text": large_chunk},
        ]
        engine = _make_mock_search_engine(chunks)
        builder = RAGContextBuilder(search_engine=engine)
        result = builder.build_context(self.profile, self.book)
        # 전체 예산 보장
        assert _estimate_tokens(result) <= _BUDGET_TOTAL
        # 컨텍스트 섹션 자체는 있을 수 있음 (단일 청크 잘린 형태)
        assert "[도서 컨텍스트]" in result

    def test_search_engine_exception_gracefully_skips_chunks(self):
        """청크 검색 예외 시 RAG 없이 계속 진행된다."""
        engine = MagicMock()
        engine.retrieve_chunks.side_effect = RuntimeError("DB 오류")
        builder = RAGContextBuilder(search_engine=engine)
        result = builder.build_context(self.profile, self.book)
        # 오류가 전파되지 않고 결과 반환
        assert isinstance(result, str)
        assert "[독자 정보]" in result
        assert "[도서 정보]" in result
        assert "[도서 컨텍스트]" not in result


# ---------------------------------------------------------------------------
# 토큰 예산 경계값 테스트
# ---------------------------------------------------------------------------


class TestTokenBudgetBoundary:
    def test_very_long_profile_fields_truncated(self):
        """극단적으로 긴 프로파일 값이 있어도 전체 예산을 초과하지 않는다."""
        profile = _make_profile(subscription_months=99, avg_reading_speed_wpm=9999.0)
        book = _make_book()
        builder = RAGContextBuilder(search_engine=None)
        result = builder.build_context(profile, book)
        assert _estimate_tokens(result) <= _BUDGET_TOTAL

    def test_many_large_chunks_total_budget_respected(self):
        """많고 큰 청크도 전체 예산을 초과하지 않는다."""
        huge_chunks = [{"chunk_text": "나" * 2000} for _ in range(5)]
        engine = _make_mock_search_engine(huge_chunks)
        builder = RAGContextBuilder(search_engine=engine)
        result = builder.build_context(_make_profile(), _make_book())
        assert _estimate_tokens(result) <= _BUDGET_TOTAL

    def test_empty_profile_empty_book_returns_valid_context(self):
        """빈 프로파일과 기본 도서 정보로도 유효한 컨텍스트가 반환된다."""
        builder = RAGContextBuilder(search_engine=None)
        book = RecommendedBook(
            book_id="b",
            title="제목",
            author="작가",
            estimated_reading_hours=1.0,
            engagement_score=5.0,
            recommendation_rank=1,
        )
        result = builder.build_context({}, book)
        assert isinstance(result, str)
        assert len(result) > 0
