"""ReasonGenerator 단위 테스트.

generate(), _fallback_reason(), Langfuse 로깅, 타임아웃 처리,
LLM 호출 실패 시 규칙 기반 대체 문구 전환을 검증한다.

LLMClient, LLMRouter, RAGContextBuilder, Langfuse 클라이언트는
모두 unittest.mock으로 대체한다.
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from src.errors import LLMClientError
from src.llm.reason_generator import (
    ReasonGenerator,
    _DEFAULT_AVG_SPEED_WPM,
    _DEFAULT_DAILY_READING_MINUTES,
    _LLM_TIMEOUT_SECONDS,
    _WORDS_PER_PAGE,
    log_llm_fallback,
)
from src.models import RecommendedBook


# ---------------------------------------------------------------------------
# 테스트 헬퍼 및 픽스처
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


def _make_high_risk_profile(
    recent_books: list | None = None,
    next_billing_days: int = 5,
    avg_reading_speed_wpm: float = 200.0,
    daily_reading_minutes: float = 30.0,
) -> dict[str, Any]:
    return {
        "risk_level": "HIGH",
        "recent_books": recent_books or [],
        "next_billing_days": next_billing_days,
        "avg_reading_speed_wpm": avg_reading_speed_wpm,
        "daily_reading_minutes": daily_reading_minutes,
    }


def _make_low_risk_profile(
    recent_books: list | None = None,
    preferred_genres: list | None = None,
) -> dict[str, Any]:
    return {
        "risk_level": "LOW",
        "recent_books": recent_books or ["채식주의자"],
        "preferred_genres": preferred_genres or ["소설"],
    }


def _make_mock_llm_client(return_value: str = "테스트 추천 문구") -> MagicMock:
    """MagicMock LLMClient를 생성한다."""
    mock = MagicMock()
    mock._model_name = "test-model"
    mock.generate_recommendation_reason.return_value = return_value
    return mock


def _make_mock_router(
    client: MagicMock | None = None,
    group_name: str = "exaone",
) -> MagicMock:
    """MagicMock LLMRouter를 생성한다."""
    if client is None:
        client = _make_mock_llm_client()
    mock_router = MagicMock()
    mock_router.get_client_for_user.return_value = client
    mock_router._clients = {group_name: client}
    return mock_router


def _make_mock_rag_builder(context: str = "테스트 컨텍스트") -> MagicMock:
    """MagicMock RAGContextBuilder를 생성한다."""
    mock = MagicMock()
    mock.build_context.return_value = context
    return mock


def _make_mock_langfuse() -> MagicMock:
    """MagicMock Langfuse 클라이언트를 생성한다."""
    mock = MagicMock()
    mock.trace.return_value = None
    return mock


def _make_reason_generator(
    llm_return_value: str = "테스트 추천 문구",
    group_name: str = "exaone",
    langfuse_client: MagicMock | None = None,
) -> tuple[ReasonGenerator, MagicMock, MagicMock, MagicMock]:
    """ReasonGenerator와 모든 mock 의존성을 함께 반환한다."""
    llm_client = _make_mock_llm_client(llm_return_value)
    router = _make_mock_router(llm_client, group_name)
    rag_builder = _make_mock_rag_builder()
    lf_client = (
        langfuse_client if langfuse_client is not None else _make_mock_langfuse()
    )
    generator = ReasonGenerator(
        llm_router=router,
        rag_builder=rag_builder,
        langfuse_client=lf_client,
    )
    return generator, llm_client, router, rag_builder


# ---------------------------------------------------------------------------
# ReasonGenerator 초기화 테스트
# ---------------------------------------------------------------------------


class TestReasonGeneratorInit:
    def test_basic_initialization(self):
        """기본 초기화가 오류 없이 완료된다."""
        router = _make_mock_router()
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(llm_router=router, rag_builder=rag_builder)
        assert generator is not None

    def test_langfuse_client_optional(self):
        """langfuse_client 없이도 초기화 가능하다."""
        router = _make_mock_router()
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=None,
        )
        assert generator._langfuse is None

    def test_langfuse_client_stored(self):
        """langfuse_client가 저장된다."""
        router = _make_mock_router()
        rag_builder = _make_mock_rag_builder()
        mock_langfuse = _make_mock_langfuse()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=mock_langfuse,
        )
        assert generator._langfuse is mock_langfuse


# ---------------------------------------------------------------------------
# generate() 정상 동작 테스트
# ---------------------------------------------------------------------------


class TestReasonGeneratorGenerate:
    def test_returns_non_empty_string_on_success(self):
        """LLM 성공 시 비어 있지 않은 문자열을 반환한다."""
        generator, llm_client, router, rag = _make_reason_generator(
            llm_return_value="짧고 완독하기 좋은 분량이에요."
        )
        result = generator.generate(
            user_id="user-001",
            user_profile=_make_high_risk_profile(),
            book=_make_book(),
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_returns_llm_generated_reason_on_success(self):
        """LLM이 생성한 문구를 그대로 반환한다."""
        expected = "최근 읽으신 소설과 비슷한 분위기예요."
        generator, _, _, _ = _make_reason_generator(llm_return_value=expected)
        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )
        assert result == expected

    def test_router_called_with_user_id(self):
        """get_client_for_user()가 올바른 user_id로 호출된다."""
        generator, _, router, _ = _make_reason_generator()
        generator.generate(
            user_id="user-router-test",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )
        router.get_client_for_user.assert_called_with("user-router-test")

    def test_rag_builder_called_with_profile_and_book(self):
        """RAGContextBuilder.build_context()가 profile과 book으로 호출된다."""
        generator, _, _, rag_builder = _make_reason_generator()
        profile = _make_low_risk_profile()
        book = _make_book()
        generator.generate(user_id="user-001", user_profile=profile, book=book)
        rag_builder.build_context.assert_called_once_with(profile=profile, book=book)

    def test_llm_client_called_with_enriched_profile_and_book_metadata(self):
        """LLM 클라이언트가 enriched_profile과 book_metadata로 호출된다."""
        generator, llm_client, _, rag_builder = _make_reason_generator()
        rag_builder.build_context.return_value = "RAG 컨텍스트"
        profile = _make_low_risk_profile()
        book = _make_book(
            title="테스트 책", author="작가A", genre="SF", total_pages=300
        )

        generator.generate(user_id="user-001", user_profile=profile, book=book)

        llm_client.generate_recommendation_reason.assert_called_once()
        call_args = llm_client.generate_recommendation_reason.call_args
        enriched_profile = call_args[0][0]
        book_metadata = call_args[0][1]

        assert enriched_profile.get("rag_context") == "RAG 컨텍스트"
        assert book_metadata["title"] == "테스트 책"
        assert book_metadata["author"] == "작가A"
        assert book_metadata["genre"] == "SF"
        assert book_metadata["total_pages"] == 300


# ---------------------------------------------------------------------------
# generate() — LLM 호출 실패 시 fallback 전환 테스트
# ---------------------------------------------------------------------------


class TestReasonGeneratorFallbackOnFailure:
    def test_llm_client_error_triggers_fallback(self):
        """LLMClientError 발생 시 fallback 문구를 반환한다."""
        llm_client = _make_mock_llm_client()
        llm_client.generate_recommendation_reason.side_effect = LLMClientError("오류")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_high_risk_profile(),
            book=_make_book(total_pages=150),
        )

        assert isinstance(result, str)
        assert len(result) > 0
        # HIGH 유저 fallback 문구 포함
        assert "150쪽" in result

    def test_unexpected_exception_triggers_fallback(self):
        """예상치 못한 예외 발생 시 fallback 문구를 반환한다."""
        llm_client = _make_mock_llm_client()
        llm_client.generate_recommendation_reason.side_effect = RuntimeError("예외")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(recent_books=["82년생 김지영"]),
            book=_make_book(),
        )

        assert isinstance(result, str)
        assert len(result) > 0
        assert "82년생 김지영" in result

    def test_timeout_triggers_fallback(self):
        """LLM 호출이 타임아웃되면 fallback 문구를 반환한다."""
        llm_client = _make_mock_llm_client()

        def slow_llm(*args, **kwargs):
            time.sleep(10)  # 실제로 실행되지 않음 (future.result timeout)
            return "느린 응답"

        llm_client.generate_recommendation_reason.side_effect = slow_llm
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        # TimeoutError를 시뮬레이션 (실제로 3초 기다리지 않음)
        with patch("concurrent.futures.Future.result") as mock_result:
            mock_result.side_effect = concurrent.futures.TimeoutError()
            result = generator.generate(
                user_id="user-001",
                user_profile=_make_high_risk_profile(),
                book=_make_book(total_pages=200),
            )

        assert isinstance(result, str)
        assert len(result) > 0
        assert "200쪽" in result

    def test_empty_llm_response_triggers_fallback(self):
        """LLM이 빈 문자열을 반환하면 fallback 문구를 반환한다."""
        llm_client = _make_mock_llm_client(return_value="")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_high_risk_profile(),
            book=_make_book(total_pages=120),
        )

        assert isinstance(result, str)
        assert len(result) > 0

    def test_whitespace_only_llm_response_triggers_fallback(self):
        """LLM이 공백만 반환하면 fallback 문구를 반환한다."""
        llm_client = _make_mock_llm_client(return_value="   \n  ")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_high_risk_profile(),
            book=_make_book(total_pages=120),
        )

        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# _fallback_reason() — HIGH 위험 유저 테스트
# ---------------------------------------------------------------------------


class TestFallbackReasonHighRisk:
    def setup_method(self):
        router = _make_mock_router()
        rag_builder = _make_mock_rag_builder()
        self.generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
        )

    def test_high_risk_includes_total_pages(self):
        """HIGH 유저 fallback 문구에 도서 분량(쪽수)이 포함된다."""
        book = _make_book(total_pages=250)
        profile = _make_high_risk_profile()
        result = self.generator._fallback_reason(profile, book)
        assert "250쪽" in result

    def test_high_risk_includes_days_to_finish(self):
        """HIGH 유저 fallback 문구에 완독 일수가 포함된다."""
        book = _make_book(total_pages=150)
        profile = _make_high_risk_profile(
            avg_reading_speed_wpm=200.0,
            daily_reading_minutes=30.0,
        )
        result = self.generator._fallback_reason(profile, book)
        # "N일 안에" 패턴 검증
        assert "일 안에 완독" in result

    def test_high_risk_pattern_matches_spec(self):
        """HIGH 유저 fallback 문구가 규격 패턴을 따른다."""
        book = _make_book(total_pages=200)
        profile = _make_high_risk_profile()
        result = self.generator._fallback_reason(profile, book)
        # "{분량}쪽 분량으로 {n}일 안에 완독하기 좋아요."
        assert "쪽 분량으로" in result
        assert "완독하기 좋아요." in result

    def test_high_risk_days_calculation_accuracy(self):
        """HIGH 유저 완독 일수 계산이 정확하다."""
        # total_pages=300, wpm=200, daily_minutes=30
        # words = 300 * 250 = 75,000
        # words_per_day = 200 * 30 = 6,000
        # days = round(75,000 / 6,000) = round(12.5) = 12 or 13
        book = _make_book(total_pages=300)
        profile = _make_high_risk_profile(
            avg_reading_speed_wpm=200.0,
            daily_reading_minutes=30.0,
        )
        result = self.generator._fallback_reason(profile, book)

        words_in_book = 300 * _WORDS_PER_PAGE
        words_per_day = 200.0 * 30.0
        expected_days = max(1, round(words_in_book / words_per_day))
        assert str(expected_days) in result

    def test_high_risk_zero_speed_uses_default(self):
        """평균 속도가 0이면 기본값을 사용한다."""
        book = _make_book(total_pages=200)
        profile = _make_high_risk_profile(avg_reading_speed_wpm=0.0)
        result = self.generator._fallback_reason(profile, book)
        assert isinstance(result, str)
        assert len(result) > 0
        assert "200쪽" in result

    def test_high_risk_zero_pages_returns_string(self):
        """total_pages가 0이어도 오류 없이 문자열을 반환한다."""
        book = _make_book(total_pages=0)
        profile = _make_high_risk_profile()
        result = self.generator._fallback_reason(profile, book)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_high_risk_minimum_one_day(self):
        """완독 일수는 최소 1일이다."""
        # 매우 빠른 독자 + 짧은 책
        book = _make_book(total_pages=1)
        profile = _make_high_risk_profile(
            avg_reading_speed_wpm=10000.0,
            daily_reading_minutes=1000.0,
        )
        result = self.generator._fallback_reason(profile, book)
        assert "1일 안에" in result


# ---------------------------------------------------------------------------
# _fallback_reason() — LOW 위험 유저 테스트
# ---------------------------------------------------------------------------


class TestFallbackReasonLowRisk:
    def setup_method(self):
        router = _make_mock_router()
        rag_builder = _make_mock_rag_builder()
        self.generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
        )

    def test_low_risk_includes_recent_book_title(self):
        """LOW 유저 fallback 문구에 최근 읽은 도서 제목이 포함된다."""
        book = _make_book()
        profile = _make_low_risk_profile(recent_books=["채식주의자"])
        result = self.generator._fallback_reason(profile, book)
        assert "채식주의자" in result

    def test_low_risk_uses_first_recent_book(self):
        """LOW 유저 fallback 문구에 가장 최근 읽은 도서(첫 번째)가 사용된다."""
        book = _make_book()
        profile = _make_low_risk_profile(
            recent_books=["채식주의자", "82년생 김지영", "아몬드"]
        )
        result = self.generator._fallback_reason(profile, book)
        assert "채식주의자" in result

    def test_low_risk_pattern_matches_spec(self):
        """LOW 유저 fallback 문구가 규격 패턴을 따른다."""
        book = _make_book()
        profile = _make_low_risk_profile(recent_books=["82년생 김지영"])
        result = self.generator._fallback_reason(profile, book)
        # "최근 읽으신 {최근 도서}와 비슷한 분위기예요."
        assert "최근 읽으신" in result
        assert "비슷한 분위기예요." in result

    def test_low_risk_no_recent_books_uses_genre(self):
        """recent_books가 없으면 장르 기반 문구를 반환한다."""
        book = _make_book(genre="SF")
        profile = {"risk_level": "LOW", "recent_books": []}
        result = self.generator._fallback_reason(profile, book)
        assert isinstance(result, str)
        assert len(result) > 0
        assert "SF" in result

    def test_low_risk_no_recent_books_no_genre_uses_author(self):
        """recent_books도 없고 장르도 없으면 저자 기반 문구를 반환한다."""
        book = _make_book(author="김초엽", genre=None)
        profile = {"risk_level": "LOW", "recent_books": []}
        result = self.generator._fallback_reason(profile, book)
        assert isinstance(result, str)
        assert len(result) > 0
        assert "김초엽" in result

    def test_low_risk_none_recent_books_field_handled(self):
        """recent_books 필드가 None이어도 오류 없이 처리된다."""
        book = _make_book(genre="소설")
        profile = {"risk_level": "LOW", "recent_books": None}
        result = self.generator._fallback_reason(profile, book)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_default_risk_level_uses_low_risk_fallback(self):
        """risk_level이 없으면 LOW 유저 fallback을 사용한다."""
        book = _make_book()
        profile = {"recent_books": ["테스트 책"]}
        result = self.generator._fallback_reason(profile, book)
        assert "테스트 책" in result


# ---------------------------------------------------------------------------
# Langfuse 로깅 테스트
# ---------------------------------------------------------------------------


class TestLangfuseLogging:
    def test_langfuse_trace_called_on_success(self):
        """LLM 성공 시 Langfuse trace()가 호출된다."""
        mock_langfuse = _make_mock_langfuse()
        generator, _, _, _ = _make_reason_generator(
            llm_return_value="추천 문구",
            langfuse_client=mock_langfuse,
        )

        generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        mock_langfuse.trace.assert_called_once()

    def test_langfuse_trace_called_on_fallback(self):
        """LLM 실패 시에도 Langfuse trace()가 호출된다."""
        mock_langfuse = _make_mock_langfuse()
        llm_client = _make_mock_llm_client()
        llm_client.generate_recommendation_reason.side_effect = LLMClientError("오류")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=mock_langfuse,
        )

        generator.generate(
            user_id="user-001",
            user_profile=_make_high_risk_profile(),
            book=_make_book(),
        )

        mock_langfuse.trace.assert_called_once()

    def test_langfuse_trace_contains_required_fields(self):
        """Langfuse trace 호출에 필수 4개 필드가 모두 포함된다."""
        mock_langfuse = _make_mock_langfuse()
        generator, llm_client, _, _ = _make_reason_generator(
            llm_return_value="추천 문구",
            group_name="exaone",
            langfuse_client=mock_langfuse,
        )
        llm_client._model_name = "EXAONE-3.5"

        generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        call_kwargs = mock_langfuse.trace.call_args[1]
        metadata = call_kwargs["metadata"]

        # Requirements 10.1: model_name, ab_group, generated_reason, latency_ms 필수
        assert "model_name" in metadata
        assert "ab_group" in metadata
        assert "generated_reason" in metadata
        assert "latency_ms" in metadata

    def test_langfuse_trace_model_name_correct(self):
        """Langfuse에 기록되는 model_name이 LLMClient의 _model_name과 일치한다."""
        mock_langfuse = _make_mock_langfuse()
        generator, llm_client, _, _ = _make_reason_generator(
            langfuse_client=mock_langfuse
        )
        llm_client._model_name = "test-custom-model"

        generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        metadata = mock_langfuse.trace.call_args[1]["metadata"]
        assert metadata["model_name"] == "test-custom-model"

    def test_langfuse_trace_ab_group_correct(self):
        """Langfuse에 기록되는 ab_group이 router에서 확인된 그룹명과 일치한다."""
        mock_langfuse = _make_mock_langfuse()
        generator, _, _, _ = _make_reason_generator(
            group_name="llama",
            langfuse_client=mock_langfuse,
        )

        generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        metadata = mock_langfuse.trace.call_args[1]["metadata"]
        assert metadata["ab_group"] == "llama"

    def test_langfuse_trace_generated_reason_matches_return(self):
        """Langfuse에 기록되는 generated_reason이 반환된 문구와 같다."""
        mock_langfuse = _make_mock_langfuse()
        expected_reason = "고유한 추천 문구입니다."
        generator, _, _, _ = _make_reason_generator(
            llm_return_value=expected_reason,
            langfuse_client=mock_langfuse,
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        metadata = mock_langfuse.trace.call_args[1]["metadata"]
        assert metadata["generated_reason"] == result

    def test_langfuse_trace_latency_ms_is_non_negative(self):
        """Langfuse에 기록되는 latency_ms가 0 이상이다."""
        mock_langfuse = _make_mock_langfuse()
        generator, _, _, _ = _make_reason_generator(langfuse_client=mock_langfuse)

        generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        metadata = mock_langfuse.trace.call_args[1]["metadata"]
        assert metadata["latency_ms"] >= 0

    def test_langfuse_none_no_trace_call(self):
        """langfuse_client가 None이면 trace 호출이 없다."""
        router = _make_mock_router()
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=None,
        )

        # 오류 없이 실행되는지 확인
        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )
        assert isinstance(result, str)

    def test_langfuse_failure_does_not_affect_return_value(self):
        """Langfuse 로깅 실패가 반환 문구에 영향을 주지 않는다."""
        mock_langfuse = MagicMock()
        mock_langfuse.trace.side_effect = RuntimeError("Langfuse 서버 오류")
        generator, _, _, _ = _make_reason_generator(
            llm_return_value="정상 문구",
            langfuse_client=mock_langfuse,
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        assert result == "정상 문구"


# ---------------------------------------------------------------------------
# log_llm_fallback() 함수 테스트
# ---------------------------------------------------------------------------


class TestLogLlmFallback:
    def test_does_not_raise_exception(self):
        """log_llm_fallback()이 예외를 발생시키지 않는다."""
        log_llm_fallback(
            user_id="user-001",
            book_id="book-001",
            reason="timeout",
            error_message="3초 초과",
        )

    def test_works_without_error_message(self):
        """error_message 없이도 동작한다."""
        log_llm_fallback(
            user_id="user-001",
            book_id="book-001",
            reason="LLMClientError",
        )

    def test_logs_warning(self, caplog):
        """로거에 WARNING 수준 메시지가 기록된다."""
        import logging

        with caplog.at_level(logging.WARNING, logger="src.llm.reason_generator"):
            log_llm_fallback(
                user_id="user-test",
                book_id="book-test",
                reason="timeout",
                error_message="타임아웃 오류",
            )
        assert len(caplog.records) > 0
        assert caplog.records[0].levelname == "WARNING"


# ---------------------------------------------------------------------------
# _resolve_ab_group() 테스트
# ---------------------------------------------------------------------------


class TestResolveAbGroup:
    def test_returns_correct_group_name(self):
        """올바른 A/B 그룹 이름을 반환한다."""
        llm_client = _make_mock_llm_client()
        router = _make_mock_router(llm_client, group_name="llama")
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(llm_router=router, rag_builder=rag_builder)

        group = generator._resolve_ab_group("user-001")
        assert group == "llama"

    def test_returns_unknown_when_client_not_found(self):
        """클라이언트를 찾을 수 없으면 'unknown'을 반환한다."""
        unknown_client = _make_mock_llm_client()
        router = MagicMock()
        router.get_client_for_user.return_value = unknown_client
        router._clients = {}  # 빈 딕셔너리
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(llm_router=router, rag_builder=rag_builder)

        group = generator._resolve_ab_group("user-001")
        assert group == "unknown"


# ---------------------------------------------------------------------------
# 통합 시나리오 테스트
# ---------------------------------------------------------------------------


class TestReasonGeneratorIntegration:
    def test_high_risk_success_returns_llm_reason(self):
        """HIGH 위험 유저 LLM 성공 시나리오."""
        expected = "150쪽 분량으로 부담 없이 읽기 좋아요."
        generator, _, _, _ = _make_reason_generator(llm_return_value=expected)

        result = generator.generate(
            user_id="high-risk-user",
            user_profile=_make_high_risk_profile(),
            book=_make_book(total_pages=150),
        )
        assert result == expected

    def test_low_risk_success_returns_llm_reason(self):
        """LOW 위험 유저 LLM 성공 시나리오."""
        expected = "최근 읽으신 채식주의자 독자들에게 인기 있어요."
        generator, _, _, _ = _make_reason_generator(llm_return_value=expected)

        result = generator.generate(
            user_id="low-risk-user",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )
        assert result == expected

    def test_high_risk_llm_failure_fallback_contains_pages(self):
        """HIGH 위험 유저 LLM 실패 시 쪽수가 포함된 fallback."""
        llm_client = _make_mock_llm_client()
        llm_client.generate_recommendation_reason.side_effect = LLMClientError("실패")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_high_risk_profile(),
            book=_make_book(total_pages=180),
        )

        assert "180쪽" in result
        assert "완독" in result

    def test_low_risk_llm_failure_fallback_contains_recent_book(self):
        """LOW 위험 유저 LLM 실패 시 최근 도서가 포함된 fallback."""
        llm_client = _make_mock_llm_client()
        llm_client.generate_recommendation_reason.side_effect = LLMClientError("실패")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(recent_books=["아몬드"]),
            book=_make_book(),
        )

        assert "아몬드" in result

    def test_generate_result_never_empty_on_success(self):
        """LLM 성공 시 결과가 비어 있지 않다."""
        generator, _, _, _ = _make_reason_generator(llm_return_value="문구")
        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )
        assert result.strip() != ""

    def test_generate_result_never_empty_on_failure(self):
        """LLM 실패 시에도 결과가 비어 있지 않다."""
        llm_client = _make_mock_llm_client()
        llm_client.generate_recommendation_reason.side_effect = Exception("오류")
        router = _make_mock_router(llm_client)
        rag_builder = _make_mock_rag_builder()
        generator = ReasonGenerator(
            llm_router=router,
            rag_builder=rag_builder,
            langfuse_client=_make_mock_langfuse(),
        )

        result = generator.generate(
            user_id="user-001",
            user_profile=_make_low_risk_profile(),
            book=_make_book(),
        )

        assert isinstance(result, str)
        assert result.strip() != ""
