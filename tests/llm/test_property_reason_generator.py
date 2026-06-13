"""Property 9: 추천 사유 문구 생성의 비어 있지 않음 보장.

**Validates: Requirements 4.1, 4.4, 4.5**

임의의 (user_profile, book_metadata) 조합에 대해 LLM 성공 및 실패
(예외, 타임아웃) 모든 경우에서 빈 문자열 또는 None이 반환되지 않는지 검증한다.

LLMClient를 mock으로 교체하여 다음 네 가지 시나리오를 다룬다:
  (a) LLM 성공 — 정상 문구 반환
  (b) LLM TimeoutError 발생
  (c) LLM HTTPError 발생
  (d) LLM 일반 Exception 발생
"""

from __future__ import annotations

import concurrent.futures
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.errors import LLMClientError
from src.llm.reason_generator import ReasonGenerator
from src.models import RecommendedBook


# ---------------------------------------------------------------------------
# Hypothesis 전략(Generators)
# ---------------------------------------------------------------------------

# 비어 있지 않은 문자열 전략 (빈 문자열은 LLM 빈 응답 케이스로 별도 처리)
_nonempty_text = st.text(min_size=1, max_size=200)
_optional_text = st.one_of(st.none(), _nonempty_text)
_text_or_empty = st.text(max_size=200)

# 양수 실수 전략
_positive_float = st.floats(
    min_value=0.1, max_value=1000.0, allow_nan=False, allow_infinity=False
)
# 양수 정수 전략
_positive_int = st.integers(min_value=1, max_value=10000)
# 0 이상 정수
_nonneg_int = st.integers(min_value=0, max_value=10000)

# risk_level 전략
_risk_level = st.sampled_from(["HIGH", "LOW"])

# recent_books 전략: None, 빈 리스트, 또는 최대 5개 문자열 리스트
_recent_books = st.one_of(
    st.none(),
    st.just([]),
    st.lists(_nonempty_text, min_size=1, max_size=5),
)

# preferred_genres 전략
_preferred_genres = st.one_of(
    st.none(),
    st.just([]),
    st.lists(_nonempty_text, min_size=1, max_size=5),
)

# user_profile 딕셔너리 전략
_user_profile_strategy = st.fixed_dictionaries(
    {
        "risk_level": _risk_level,
    }
).flatmap(
    lambda base: st.fixed_dictionaries(
        {
            "risk_level": st.just(base["risk_level"]),
            "recent_books": _recent_books,
            "preferred_genres": _preferred_genres,
            "next_billing_days": st.integers(min_value=0, max_value=365),
            "avg_reading_speed_wpm": st.floats(
                min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False
            ),
            "daily_reading_minutes": st.floats(
                min_value=0.0, max_value=480.0, allow_nan=False, allow_infinity=False
            ),
            "subscription_months": st.integers(min_value=0, max_value=120),
            "completed_books_last_30d": _nonneg_int,
            "peak_reading_hour": st.one_of(
                st.none(), st.integers(min_value=0, max_value=23)
            ),
        }
    )
)

# RecommendedBook 전략
_recommended_book_strategy = st.builds(
    RecommendedBook,
    book_id=st.text(
        alphabet=st.characters(
            whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="-_"
        ),
        min_size=1,
        max_size=50,
    ),
    title=_nonempty_text,
    author=_nonempty_text,
    estimated_reading_hours=_positive_float,
    engagement_score=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    recommendation_rank=_positive_int,
    total_pages=_nonneg_int,
    genre=_optional_text,
)


# ---------------------------------------------------------------------------
# Mock 헬퍼
# ---------------------------------------------------------------------------


def _make_success_mock_llm(reason: str = "테스트 추천 문구입니다.") -> MagicMock:
    """정상적으로 문구를 반환하는 mock LLM 클라이언트."""
    mock = MagicMock()
    mock._model_name = "mock-success-model"
    mock.generate_recommendation_reason.return_value = reason
    return mock


def _make_timeout_mock_llm() -> MagicMock:
    """TimeoutException을 발생시키는 mock LLM 클라이언트."""
    mock = MagicMock()
    mock._model_name = "mock-timeout-model"
    mock.generate_recommendation_reason.side_effect = LLMClientError(
        "vLLM 타임아웃", cause=httpx.TimeoutException("timeout")
    )
    return mock


def _make_http_error_mock_llm() -> MagicMock:
    """HTTPError를 발생시키는 mock LLM 클라이언트."""
    mock = MagicMock()
    mock._model_name = "mock-http-error-model"
    mock.generate_recommendation_reason.side_effect = LLMClientError(
        "HTTP 오류 500", cause=httpx.HTTPError("internal server error")
    )
    return mock


def _make_generic_exception_mock_llm() -> MagicMock:
    """일반 Exception을 발생시키는 mock LLM 클라이언트."""
    mock = MagicMock()
    mock._model_name = "mock-generic-error-model"
    mock.generate_recommendation_reason.side_effect = RuntimeError(
        "예상치 못한 서버 오류"
    )
    return mock


def _make_router(mock_llm: MagicMock, group_name: str = "test_group") -> MagicMock:
    """mock LLM 클라이언트를 래핑한 mock LLMRouter."""
    router = MagicMock()
    router.get_client_for_user.return_value = mock_llm
    router._clients = {group_name: mock_llm}
    return router


def _make_rag_builder() -> MagicMock:
    """항상 고정 컨텍스트를 반환하는 mock RAGContextBuilder."""
    rag = MagicMock()
    rag.build_context.return_value = "테스트 RAG 컨텍스트"
    return rag


def _build_generator(mock_llm: MagicMock) -> ReasonGenerator:
    """ReasonGenerator를 mock LLM으로 구성하여 반환한다."""
    return ReasonGenerator(
        llm_router=_make_router(mock_llm),
        rag_builder=_make_rag_builder(),
        langfuse_client=None,  # Langfuse 로깅은 Property 9와 무관
    )


# ---------------------------------------------------------------------------
# Property 9 테스트
# ---------------------------------------------------------------------------


@pytest.mark.pbt
class TestProperty9ReasonGeneratorNonEmpty:
    """Property 9: 추천 사유 문구 생성의 비어 있지 않음 보장

    **Validates: Requirements 4.1, 4.4, 4.5**
    """

    @given(
        user_profile=_user_profile_strategy,
        book=_recommended_book_strategy,
    )
    @settings(max_examples=20)
    def test_success_scenario_returns_non_empty_string(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> None:
        """(a) LLM 성공 시나리오: 임의의 입력에 대해 항상 비어 있지 않은 문자열을 반환한다.

        **Validates: Requirements 4.1**
        """
        generator = _build_generator(_make_success_mock_llm())
        result = generator.generate(
            user_id="test-user",
            user_profile=user_profile,
            book=book,
        )

        assert result is not None, "generate()가 None을 반환해서는 안 됩니다."
        assert isinstance(result, str), (
            f"반환 타입이 str이어야 합니다. 실제: {type(result)}"
        )
        assert len(result.strip()) > 0, "반환된 문자열이 비어 있어서는 안 됩니다."

    @given(
        user_profile=_user_profile_strategy,
        book=_recommended_book_strategy,
    )
    @settings(max_examples=20)
    def test_timeout_scenario_returns_non_empty_string(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> None:
        """(b) LLM TimeoutError 시나리오: 타임아웃 시에도 항상 비어 있지 않은 문자열을 반환한다.

        **Validates: Requirements 4.4, 4.5**
        """
        generator = _build_generator(_make_timeout_mock_llm())
        result = generator.generate(
            user_id="test-user",
            user_profile=user_profile,
            book=book,
        )

        assert result is not None, (
            "타임아웃 시 generate()가 None을 반환해서는 안 됩니다."
        )
        assert isinstance(result, str), (
            f"반환 타입이 str이어야 합니다. 실제: {type(result)}"
        )
        assert len(result.strip()) > 0, (
            "타임아웃 시에도 비어 있지 않은 문자열이 반환되어야 합니다."
        )

    @given(
        user_profile=_user_profile_strategy,
        book=_recommended_book_strategy,
    )
    @settings(max_examples=20)
    def test_http_error_scenario_returns_non_empty_string(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> None:
        """(c) LLM HTTPError 시나리오: HTTP 오류 시에도 항상 비어 있지 않은 문자열을 반환한다.

        **Validates: Requirements 4.5**
        """
        generator = _build_generator(_make_http_error_mock_llm())
        result = generator.generate(
            user_id="test-user",
            user_profile=user_profile,
            book=book,
        )

        assert result is not None, (
            "HTTPError 시 generate()가 None을 반환해서는 안 됩니다."
        )
        assert isinstance(result, str), (
            f"반환 타입이 str이어야 합니다. 실제: {type(result)}"
        )
        assert len(result.strip()) > 0, (
            "HTTPError 시에도 비어 있지 않은 문자열이 반환되어야 합니다."
        )

    @given(
        user_profile=_user_profile_strategy,
        book=_recommended_book_strategy,
    )
    @settings(max_examples=20)
    def test_generic_exception_scenario_returns_non_empty_string(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> None:
        """(d) 일반 Exception 시나리오: 예상치 못한 예외 시에도 항상 비어 있지 않은 문자열을 반환한다.

        **Validates: Requirements 4.5**
        """
        generator = _build_generator(_make_generic_exception_mock_llm())
        result = generator.generate(
            user_id="test-user",
            user_profile=user_profile,
            book=book,
        )

        assert result is not None, (
            "일반 예외 시 generate()가 None을 반환해서는 안 됩니다."
        )
        assert isinstance(result, str), (
            f"반환 타입이 str이어야 합니다. 실제: {type(result)}"
        )
        assert len(result.strip()) > 0, (
            "일반 예외 시에도 비어 있지 않은 문자열이 반환되어야 합니다."
        )

    @given(
        user_profile=_user_profile_strategy,
        book=_recommended_book_strategy,
        scenario=st.sampled_from(["success", "timeout", "http_error", "generic_error"]),
    )
    @settings(max_examples=20)
    def test_all_scenarios_combined_return_non_empty_string(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
        scenario: str,
    ) -> None:
        """(a~d) 통합 시나리오: 모든 LLM 결과 유형에서 비어 있지 않은 문자열을 반환한다.

        **Validates: Requirements 4.1, 4.4, 4.5**
        """
        mock_llm_map = {
            "success": _make_success_mock_llm(),
            "timeout": _make_timeout_mock_llm(),
            "http_error": _make_http_error_mock_llm(),
            "generic_error": _make_generic_exception_mock_llm(),
        }
        generator = _build_generator(mock_llm_map[scenario])
        result = generator.generate(
            user_id="test-user",
            user_profile=user_profile,
            book=book,
        )

        assert result is not None, (
            f"시나리오='{scenario}': generate()가 None을 반환해서는 안 됩니다."
        )
        assert isinstance(result, str), (
            f"시나리오='{scenario}': 반환 타입이 str이어야 합니다. 실제: {type(result)}"
        )
        assert len(result.strip()) > 0, (
            f"시나리오='{scenario}': 비어 있지 않은 문자열이 반환되어야 합니다."
        )
