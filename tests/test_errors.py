"""src/errors.py 커스텀 예외 클래스 단위 테스트."""

from __future__ import annotations

import pytest

from src.errors import (
    BatchProcessorError,
    BookFlowError,
    CacheStoreError,
    LLMClientError,
    RecommendationError,
    RiskClassificationError,
)


class TestBookFlowError:
    def test_message(self) -> None:
        err = BookFlowError("기본 오류 메시지")
        assert str(err) == "기본 오류 메시지"

    def test_cause_included_in_str(self) -> None:
        cause = ValueError("원인 예외")
        err = BookFlowError("래핑된 오류", cause=cause)
        assert "래핑된 오류" in str(err)
        assert "원인 예외" in str(err)

    def test_cause_is_none_by_default(self) -> None:
        err = BookFlowError("오류")
        assert err.cause is None

    def test_is_exception(self) -> None:
        with pytest.raises(BookFlowError):
            raise BookFlowError("테스트")


class TestSubclassHierarchy:
    """모든 커스텀 예외가 BookFlowError의 하위 클래스인지 확인."""

    @pytest.mark.parametrize(
        "exc_class",
        [
            RiskClassificationError,
            RecommendationError,
            LLMClientError,
            CacheStoreError,
            BatchProcessorError,
        ],
    )
    def test_is_subclass_of_bookflow_error(self, exc_class: type) -> None:
        assert issubclass(exc_class, BookFlowError)

    @pytest.mark.parametrize(
        "exc_class",
        [
            RiskClassificationError,
            RecommendationError,
            LLMClientError,
            CacheStoreError,
            BatchProcessorError,
        ],
    )
    def test_is_subclass_of_exception(self, exc_class: type) -> None:
        assert issubclass(exc_class, Exception)

    @pytest.mark.parametrize(
        "exc_class, message",
        [
            (RiskClassificationError, "분류 오류"),
            (RecommendationError, "추천 오류"),
            (LLMClientError, "LLM 오류"),
            (CacheStoreError, "캐시 오류"),
            (BatchProcessorError, "배치 오류"),
        ],
    )
    def test_can_raise_and_catch_as_bookflow_error(
        self, exc_class: type, message: str
    ) -> None:
        with pytest.raises(BookFlowError, match=message):
            raise exc_class(message)

    @pytest.mark.parametrize(
        "exc_class",
        [
            RiskClassificationError,
            RecommendationError,
            LLMClientError,
            CacheStoreError,
            BatchProcessorError,
        ],
    )
    def test_accepts_cause(self, exc_class: type) -> None:
        cause = RuntimeError("원인")
        err = exc_class("메시지", cause=cause)
        assert err.cause is cause
