"""LLMClient 추상 인터페이스 및 구체 구현체 단위 테스트.

ExaoneClient, LlamaKoreanClient의 정상 동작, 오류 처리,
인터페이스 계약을 검증한다.
httpx 응답은 MagicMock으로 대체한다.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.errors import LLMClientError
from src.llm.client import (
    ExaoneClient,
    LLMClient,
    LlamaKoreanClient,
    _build_user_prompt,
)


# ---------------------------------------------------------------------------
# 테스트 상수 및 헬퍼
# ---------------------------------------------------------------------------

FAKE_ENDPOINT = "http://vllm-test.local:8000"

SAMPLE_USER_PROFILE: dict[str, Any] = {
    "recent_books": ["채식주의자", "82년생 김지영"],
    "preferred_genres": ["소설", "문학"],
    "risk_level": "LOW",
}

SAMPLE_BOOK_METADATA: dict[str, Any] = {
    "title": "우리가 빛의 속도로 갈 수 없다면",
    "author": "김초엽",
    "genre": "SF",
    "total_pages": 310,
}


def _make_chat_completion_response(content: str) -> MagicMock:
    """OpenAI-호환 /v1/chat/completions 성공 응답 MagicMock을 생성한다."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "id": "cmpl-test-001",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
    }
    return mock_resp


def _patch_httpx_client(mock_response: MagicMock):
    """httpx.Client context manager를 패치하는 헬퍼.

    Returns:
        (mock_cls, mock_ctx) 튜플 — mock_cls를 patch 대상으로 사용한다.
    """
    mock_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
    mock_cls.return_value.__exit__ = MagicMock(return_value=False)
    mock_ctx.post.return_value = mock_response
    return mock_cls, mock_ctx


# ---------------------------------------------------------------------------
# LLMClient ABC 계약 테스트
# ---------------------------------------------------------------------------


class TestLLMClientABC:
    """LLMClient ABC 인터페이스 계약 검증."""

    def test_cannot_instantiate_abc_directly(self):
        """LLMClient를 직접 인스턴스화하면 TypeError가 발생한다."""
        with pytest.raises(TypeError):
            LLMClient()  # type: ignore[abstract]

    def test_concrete_subclass_must_implement_generate(self):
        """generate_recommendation_reason()을 구현하지 않으면 인스턴스화할 수 없다."""

        class IncompleteClient(LLMClient):
            pass

        with pytest.raises(TypeError):
            IncompleteClient()  # type: ignore[abstract]

    def test_full_implementation_can_be_instantiated(self):
        """추상 메서드를 모두 구현하면 인스턴스화가 가능하다."""

        class ConcreteClient(LLMClient):
            def generate_recommendation_reason(
                self, user_profile: dict, book_metadata: dict
            ) -> str:
                return "테스트 추천 문구"

        client = ConcreteClient()
        result = client.generate_recommendation_reason({}, {})
        assert result == "테스트 추천 문구"


# ---------------------------------------------------------------------------
# ExaoneClient 초기화 테스트
# ---------------------------------------------------------------------------


class TestExaoneClientInit:
    def test_default_timeout_is_3_seconds(self):
        """ExaoneClient 기본 타임아웃은 3.0초다."""
        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        assert client._timeout == 3.0

    def test_custom_timeout_is_stored(self):
        """명시적 타임아웃 값이 저장된다."""
        client = ExaoneClient(endpoint=FAKE_ENDPOINT, timeout=2.5)
        assert client._timeout == 2.5

    def test_trailing_slash_stripped_from_endpoint(self):
        """엔드포인트 끝의 슬래시가 제거된다."""
        client = ExaoneClient(endpoint="http://host:8000/")
        assert client._endpoint == "http://host:8000"

    def test_default_model_name(self):
        """기본 모델 이름이 EXAONE 인스트럭트 모델을 가리킨다."""
        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        assert "EXAONE" in client._model_name

    def test_custom_model_name_overrides_default(self):
        """custom model_name이 기본값을 덮어쓴다."""
        client = ExaoneClient(endpoint=FAKE_ENDPOINT, model_name="custom-exaone")
        assert client._model_name == "custom-exaone"

    def test_is_llm_client_subclass(self):
        """ExaoneClient는 LLMClient의 서브클래스다."""
        assert issubclass(ExaoneClient, LLMClient)


# ---------------------------------------------------------------------------
# LlamaKoreanClient 초기화 테스트
# ---------------------------------------------------------------------------


class TestLlamaKoreanClientInit:
    def test_default_timeout_is_5_seconds(self):
        """LlamaKoreanClient 기본 타임아웃은 5.0초다."""
        client = LlamaKoreanClient(endpoint=FAKE_ENDPOINT)
        assert client._timeout == 5.0

    def test_custom_timeout_is_stored(self):
        """명시적 타임아웃 값이 저장된다."""
        client = LlamaKoreanClient(endpoint=FAKE_ENDPOINT, timeout=4.0)
        assert client._timeout == 4.0

    def test_trailing_slash_stripped_from_endpoint(self):
        """엔드포인트 끝의 슬래시가 제거된다."""
        client = LlamaKoreanClient(endpoint="http://host:8000/")
        assert client._endpoint == "http://host:8000"

    def test_default_model_name(self):
        """기본 모델 이름이 Llama 모델을 가리킨다."""
        client = LlamaKoreanClient(endpoint=FAKE_ENDPOINT)
        assert "llama" in client._model_name.lower() or "Llama" in client._model_name

    def test_custom_model_name_overrides_default(self):
        """custom model_name이 기본값을 덮어쓴다."""
        client = LlamaKoreanClient(endpoint=FAKE_ENDPOINT, model_name="custom-llama")
        assert client._model_name == "custom-llama"

    def test_is_llm_client_subclass(self):
        """LlamaKoreanClient는 LLMClient의 서브클래스다."""
        assert issubclass(LlamaKoreanClient, LLMClient)


# ---------------------------------------------------------------------------
# ExaoneClient 정상 동작 테스트
# ---------------------------------------------------------------------------


class TestExaoneClientSuccess:
    def test_generate_returns_non_empty_string(self):
        """정상 응답에서 비어 있지 않은 문자열을 반환한다."""
        expected = "최근 읽으신 소설과 비슷한 SF 분위기예요."
        mock_resp = _make_chat_completion_response(expected)
        mock_cls, _ = _patch_httpx_client(mock_resp)

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            result = client.generate_recommendation_reason(
                SAMPLE_USER_PROFILE, SAMPLE_BOOK_METADATA
            )

        assert result == expected

    def test_generate_strips_leading_trailing_whitespace(self):
        """생성된 문구에서 앞뒤 공백이 제거된다."""
        mock_resp = _make_chat_completion_response("  추천 문구  \n")
        mock_cls, _ = _patch_httpx_client(mock_resp)

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            result = client.generate_recommendation_reason({}, {})

        assert result == "추천 문구"

    def test_generate_calls_correct_endpoint_url(self):
        """올바른 엔드포인트 URL로 POST 요청을 보낸다."""
        mock_resp = _make_chat_completion_response("문구")
        mock_cls, mock_ctx = _patch_httpx_client(mock_resp)

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            client.generate_recommendation_reason({}, {})

        call_args = mock_ctx.post.call_args
        assert call_args[0][0] == f"{FAKE_ENDPOINT}/v1/chat/completions"

    def test_generate_sends_system_and_user_messages(self):
        """payload에 system 메시지와 user 메시지가 포함된다."""
        mock_resp = _make_chat_completion_response("문구")
        mock_cls, mock_ctx = _patch_httpx_client(mock_resp)

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            client.generate_recommendation_reason(
                SAMPLE_USER_PROFILE, SAMPLE_BOOK_METADATA
            )

        payload = mock_ctx.post.call_args[1]["json"]
        roles = [m["role"] for m in payload["messages"]]
        assert "system" in roles
        assert "user" in roles

    def test_generate_uses_configured_timeout(self):
        """설정된 타임아웃 값으로 httpx.Client가 생성된다."""
        mock_resp = _make_chat_completion_response("문구")
        mock_cls, _ = _patch_httpx_client(mock_resp)

        client = ExaoneClient(endpoint=FAKE_ENDPOINT, timeout=3.0)
        with patch("httpx.Client", mock_cls):
            client.generate_recommendation_reason({}, {})

        mock_cls.assert_called_once_with(timeout=3.0)

    def test_generate_uses_model_name_in_payload(self):
        """payload의 model 필드에 클라이언트의 모델 이름이 사용된다."""
        mock_resp = _make_chat_completion_response("문구")
        mock_cls, mock_ctx = _patch_httpx_client(mock_resp)

        client = ExaoneClient(endpoint=FAKE_ENDPOINT, model_name="test-exaone")
        with patch("httpx.Client", mock_cls):
            client.generate_recommendation_reason({}, {})

        payload = mock_ctx.post.call_args[1]["json"]
        assert payload["model"] == "test-exaone"


# ---------------------------------------------------------------------------
# LlamaKoreanClient 정상 동작 테스트
# ---------------------------------------------------------------------------


class TestLlamaKoreanClientSuccess:
    def test_generate_returns_non_empty_string(self):
        """정상 응답에서 비어 있지 않은 문자열을 반환한다."""
        expected = "최근 읽으신 소설 트렌드와 잘 맞는 SF 작품입니다."
        mock_resp = _make_chat_completion_response(expected)
        mock_cls, _ = _patch_httpx_client(mock_resp)

        client = LlamaKoreanClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            result = client.generate_recommendation_reason(
                SAMPLE_USER_PROFILE, SAMPLE_BOOK_METADATA
            )

        assert result == expected

    def test_generate_uses_5s_timeout_by_default(self):
        """기본 타임아웃 5초로 httpx.Client가 생성된다."""
        mock_resp = _make_chat_completion_response("문구")
        mock_cls, _ = _patch_httpx_client(mock_resp)

        client = LlamaKoreanClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            client.generate_recommendation_reason({}, {})

        mock_cls.assert_called_once_with(timeout=5.0)

    def test_generate_sends_different_system_prompt_than_exaone(self):
        """LlamaKoreanClient의 시스템 프롬프트가 ExaoneClient와 다르다."""
        exaone = ExaoneClient(endpoint=FAKE_ENDPOINT)
        llama = LlamaKoreanClient(endpoint=FAKE_ENDPOINT)
        assert exaone._system_prompt != llama._system_prompt


# ---------------------------------------------------------------------------
# 오류 처리 테스트 — ExaoneClient (공통 로직은 _VllmClientBase에 있음)
# ---------------------------------------------------------------------------


class TestLLMClientErrorHandling:
    """오류 처리는 _VllmClientBase 공통 로직이므로 ExaoneClient로 대표 테스트한다."""

    def _make_error_client_setup(self):
        mock_cls = MagicMock()
        mock_ctx = MagicMock()
        mock_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        return mock_cls, mock_ctx

    def test_timeout_exception_raises_llm_client_error(self):
        """httpx.TimeoutException 발생 시 LLMClientError를 발생시킨다."""
        mock_cls, mock_ctx = self._make_error_client_setup()
        mock_ctx.post.side_effect = httpx.TimeoutException("read timeout")

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError) as exc_info:
                client.generate_recommendation_reason({}, {})

        assert exc_info.value.cause is not None
        assert isinstance(exc_info.value.cause, httpx.TimeoutException)

    def test_timeout_error_message_mentions_timeout(self):
        """타임아웃 오류 메시지에 'timeout' 관련 내용이 포함된다."""
        mock_cls, mock_ctx = self._make_error_client_setup()
        mock_ctx.post.side_effect = httpx.TimeoutException("timeout")

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError) as exc_info:
                client.generate_recommendation_reason({}, {})

        assert "타임아웃" in str(exc_info.value)

    def test_http_status_error_raises_llm_client_error(self):
        """HTTP 5xx 오류 시 LLMClientError를 발생시킨다."""
        mock_cls, mock_ctx = self._make_error_client_setup()

        error_response = MagicMock()
        error_response.status_code = 503
        http_error = httpx.HTTPStatusError(
            "503 Service Unavailable",
            request=httpx.Request("POST", f"{FAKE_ENDPOINT}/v1/chat/completions"),
            response=error_response,
        )
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = http_error
        mock_ctx.post.return_value = mock_resp

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError) as exc_info:
                client.generate_recommendation_reason({}, {})

        assert "503" in str(exc_info.value)

    def test_http_error_raises_llm_client_error(self):
        """일반 httpx.HTTPError(연결 오류 등) 시 LLMClientError를 발생시킨다."""
        mock_cls, mock_ctx = self._make_error_client_setup()
        mock_ctx.post.side_effect = httpx.ConnectError("connection refused")

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError) as exc_info:
                client.generate_recommendation_reason({}, {})

        assert exc_info.value.cause is not None

    def test_unexpected_exception_raises_llm_client_error(self):
        """예상치 못한 일반 예외도 LLMClientError로 래핑된다."""
        mock_cls, mock_ctx = self._make_error_client_setup()
        mock_ctx.post.side_effect = RuntimeError("unexpected")

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError) as exc_info:
                client.generate_recommendation_reason({}, {})

        assert isinstance(exc_info.value.cause, RuntimeError)

    def test_malformed_response_missing_choices_raises_llm_client_error(self):
        """응답에 choices 키가 없으면 LLMClientError를 발생시킨다."""
        mock_cls, mock_ctx = self._make_error_client_setup()
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"unexpected": "format"}
        mock_ctx.post.return_value = mock_resp

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError) as exc_info:
                client.generate_recommendation_reason({}, {})

        assert "파싱 오류" in str(exc_info.value)

    def test_empty_choices_raises_llm_client_error(self):
        """choices가 빈 리스트이면 LLMClientError를 발생시킨다."""
        mock_cls, mock_ctx = self._make_error_client_setup()
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"choices": []}
        mock_ctx.post.return_value = mock_resp

        client = ExaoneClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError):
                client.generate_recommendation_reason({}, {})

    def test_llm_client_error_is_book_flow_error(self):
        """LLMClientError는 BookFlowError의 서브클래스다."""
        from src.errors import BookFlowError

        err = LLMClientError("테스트 오류")
        assert isinstance(err, BookFlowError)

    def test_llm_client_error_with_cause_shows_in_str(self):
        """cause가 설정된 LLMClientError의 문자열 표현에 cause가 포함된다."""
        cause = httpx.TimeoutException("timeout")
        err = LLMClientError("최상위 오류", cause=cause)
        assert "caused by" in str(err)

    def test_llama_client_timeout_raises_llm_client_error(self):
        """LlamaKoreanClient도 타임아웃 시 LLMClientError를 발생시킨다."""
        mock_cls, mock_ctx = self._make_error_client_setup()
        mock_ctx.post.side_effect = httpx.TimeoutException("timeout")

        client = LlamaKoreanClient(endpoint=FAKE_ENDPOINT)
        with patch("httpx.Client", mock_cls):
            with pytest.raises(LLMClientError):
                client.generate_recommendation_reason({}, {})


# ---------------------------------------------------------------------------
# _build_user_prompt 테스트
# ---------------------------------------------------------------------------


class TestBuildUserPrompt:
    def test_includes_book_title(self):
        """도서 제목이 프롬프트에 포함된다."""
        prompt = _build_user_prompt({}, {"title": "채식주의자"})
        assert "채식주의자" in prompt

    def test_includes_book_author(self):
        """저자가 프롬프트에 포함된다."""
        prompt = _build_user_prompt({}, {"title": "책", "author": "한강"})
        assert "한강" in prompt

    def test_includes_recent_books(self):
        """최근 읽은 도서가 프롬프트에 포함된다."""
        prompt = _build_user_prompt({"recent_books": ["82년생 김지영"]}, {})
        assert "82년생 김지영" in prompt

    def test_recent_books_capped_at_3(self):
        """최근 읽은 도서는 최대 3권만 포함된다."""
        profile = {"recent_books": ["A", "B", "C", "D", "E"]}
        prompt = _build_user_prompt(profile, {})
        assert "D" not in prompt
        assert "E" not in prompt

    def test_includes_preferred_genres(self):
        """선호 장르가 프롬프트에 포함된다."""
        prompt = _build_user_prompt({"preferred_genres": ["SF", "판타지"]}, {})
        assert "SF" in prompt
        assert "판타지" in prompt

    def test_high_risk_includes_billing_days(self):
        """HIGH 위험 유저의 경우 잔여 결제일이 포함된다."""
        profile = {"risk_level": "HIGH", "next_billing_days": 5}
        prompt = _build_user_prompt(profile, {})
        assert "5" in prompt

    def test_low_risk_does_not_include_billing_days_when_none(self):
        """LOW 위험 유저이고 next_billing_days가 없으면 결제일이 포함되지 않는다."""
        profile = {"risk_level": "LOW"}
        prompt = _build_user_prompt(profile, {})
        assert "결제" not in prompt

    def test_empty_profile_and_metadata_returns_string(self):
        """빈 프로파일과 메타데이터도 오류 없이 문자열을 반환한다."""
        prompt = _build_user_prompt({}, {})
        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_none_fields_handled_gracefully(self):
        """None 값 필드가 있어도 오류 없이 처리된다."""
        profile = {
            "recent_books": None,
            "preferred_genres": None,
            "risk_level": "LOW",
        }
        prompt = _build_user_prompt(profile, {})
        assert isinstance(prompt, str)

    def test_always_includes_generation_instruction(self):
        """항상 문구 생성 지시문이 포함된다."""
        prompt = _build_user_prompt({}, {})
        assert "한 문장" in prompt

    def test_includes_total_pages(self):
        """도서 총 페이지 수가 포함된다."""
        prompt = _build_user_prompt(
            {}, {"title": "책", "author": "작가", "total_pages": 250}
        )
        assert "250" in prompt
