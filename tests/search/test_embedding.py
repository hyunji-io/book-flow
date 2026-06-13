"""임베딩 파이프라인 단위 테스트.

EmbeddingClient ABC, BgeM3EmbeddingClient, build_user_query_text,
BookEmbeddingPipeline에 대한 단위 테스트를 포함한다.
httpx 응답 mock은 MagicMock으로 처리한다
(httpx.Response 직접 사용 시 request 컨텍스트 부재로 raise_for_status 실패).
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.search.embedding import (
    BgeM3EmbeddingClient,
    BookEmbeddingPipeline,
    EmbeddingClient,
    EmbeddingClientError,
    _build_book_text,
    build_user_query_text,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_ENDPOINT = "http://localhost:8080"
FAKE_VECTOR = [0.1, 0.2, 0.3, 0.4]


def _make_mock_response(embeddings: list[list[float]]) -> MagicMock:
    """OpenAI 호환 임베딩 응답 MagicMock을 생성한다.

    httpx.Response를 직접 생성하면 request 컨텍스트가 없어
    raise_for_status()가 RuntimeError를 던지므로 MagicMock으로 대체한다.
    """
    data = [
        {"index": i, "embedding": vec, "object": "embedding"}
        for i, vec in enumerate(embeddings)
    ]
    body = {"object": "list", "data": data, "model": "BAAI/bge-m3"}

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None  # 정상 응답: 예외 없음
    mock_resp.json.return_value = body
    return mock_resp


def _patch_httpx_client(mock_response: MagicMock):
    """httpx.Client context manager를 패치하는 컨텍스트 매니저를 반환한다."""
    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
    mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
    mock_ctx.post.return_value = mock_response
    return mock_client_cls, mock_ctx


# ---------------------------------------------------------------------------
# EmbeddingClient ABC
# ---------------------------------------------------------------------------


class TestEmbeddingClientABC:
    """EmbeddingClient ABC 계약 테스트."""

    def test_cannot_instantiate_abc(self):
        """EmbeddingClient를 직접 인스턴스화할 수 없다."""
        with pytest.raises(TypeError):
            EmbeddingClient()  # type: ignore[abstract]

    def test_concrete_subclass_must_implement_embed(self):
        """embed()를 구현하지 않으면 인스턴스화할 수 없다."""

        class PartialClient(EmbeddingClient):
            def embed_batch(self, texts):
                return []

        with pytest.raises(TypeError):
            PartialClient()  # type: ignore[abstract]

    def test_concrete_subclass_must_implement_embed_batch(self):
        """embed_batch()를 구현하지 않으면 인스턴스화할 수 없다."""

        class PartialClient(EmbeddingClient):
            def embed(self, text):
                return []

        with pytest.raises(TypeError):
            PartialClient()  # type: ignore[abstract]

    def test_full_implementation_can_be_instantiated(self):
        """두 메서드를 모두 구현하면 인스턴스화가 가능하다."""

        class ConcreteClient(EmbeddingClient):
            def embed(self, text):
                return [0.0]

            def embed_batch(self, texts):
                return [[0.0] for _ in texts]

        client = ConcreteClient()
        assert client.embed("hello") == [0.0]
        assert client.embed_batch(["a", "b"]) == [[0.0], [0.0]]


# ---------------------------------------------------------------------------
# BgeM3EmbeddingClient — 초기화
# ---------------------------------------------------------------------------


class TestBgeM3EmbeddingClientInit:
    def test_default_model_name(self):
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)
        assert client._model_name == "BAAI/bge-m3"

    def test_custom_model_name(self):
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT, model_name="custom-model")
        assert client._model_name == "custom-model"

    def test_default_timeout(self):
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)
        assert client._timeout == 5.0

    def test_custom_timeout(self):
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT, timeout=10.0)
        assert client._timeout == 10.0

    def test_trailing_slash_stripped(self):
        client = BgeM3EmbeddingClient(endpoint="http://host:8080/")
        assert client._endpoint == "http://host:8080"


# ---------------------------------------------------------------------------
# BgeM3EmbeddingClient — 정상 케이스
# ---------------------------------------------------------------------------


class TestBgeM3EmbeddingClientSuccess:
    def test_embed_returns_vector(self):
        """embed()는 embed_batch() 결과의 첫 번째 요소를 반환한다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)
        mock_resp = _make_mock_response([[0.1, 0.2, 0.3]])
        mock_cls, _ = _patch_httpx_client(mock_resp)

        with patch("httpx.Client", mock_cls):
            result = client.embed("테스트 텍스트")

        assert result == [0.1, 0.2, 0.3]

    def test_embed_batch_returns_all_vectors(self):
        """embed_batch()는 모든 입력 텍스트에 대한 벡터를 반환한다."""
        texts = ["텍스트 A", "텍스트 B", "텍스트 C"]
        vectors = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
        mock_resp = _make_mock_response(vectors)
        mock_cls, _ = _patch_httpx_client(mock_resp)

        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)

        with patch("httpx.Client", mock_cls):
            result = client.embed_batch(texts)

        assert len(result) == 3
        assert result == vectors

    def test_embed_batch_preserves_order_when_response_shuffled(self):
        """응답의 index 순서가 뒤섞여 있어도 입력 순서대로 정렬하여 반환한다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)

        # index 순서가 반전된 응답 mock
        shuffled_data = [
            {"index": 2, "embedding": [0.5, 0.6], "object": "embedding"},
            {"index": 0, "embedding": [0.1, 0.2], "object": "embedding"},
            {"index": 1, "embedding": [0.3, 0.4], "object": "embedding"},
        ]
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"object": "list", "data": shuffled_data}
        mock_cls, _ = _patch_httpx_client(mock_resp)

        with patch("httpx.Client", mock_cls):
            result = client.embed_batch(["a", "b", "c"])

        assert result == [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]

    def test_embed_batch_sends_correct_payload(self):
        """embed_batch()는 올바른 payload를 엔드포인트로 전송한다."""
        texts = ["hello", "world"]
        mock_resp = _make_mock_response([[0.1], [0.2]])
        mock_cls, mock_ctx = _patch_httpx_client(mock_resp)

        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT, model_name="test-model")

        with patch("httpx.Client", mock_cls):
            client.embed_batch(texts)

        mock_ctx.post.assert_called_once_with(
            f"{FAKE_ENDPOINT}/v1/embeddings",
            json={"input": texts, "model": "test-model"},
        )

    def test_embed_uses_5s_timeout_by_default(self):
        """기본 타임아웃 5초로 httpx.Client가 생성된다."""
        mock_resp = _make_mock_response([[0.1, 0.2]])
        mock_cls, _ = _patch_httpx_client(mock_resp)
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)

        with patch("httpx.Client", mock_cls):
            client.embed("text")

        mock_cls.assert_called_once_with(timeout=5.0)


# ---------------------------------------------------------------------------
# BgeM3EmbeddingClient — 오류 처리
# ---------------------------------------------------------------------------


class TestBgeM3EmbeddingClientErrors:
    def test_embed_batch_raises_value_error_for_empty_texts(self):
        """빈 리스트를 전달하면 ValueError를 발생시킨다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)
        with pytest.raises(ValueError, match="texts must not be empty"):
            client.embed_batch([])

    def test_timeout_raises_embedding_client_error(self):
        """타임아웃 발생 시 EmbeddingClientError를 발생시킨다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)
        mock_cls = MagicMock()
        mock_ctx = MagicMock()
        mock_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.post.side_effect = httpx.TimeoutException("timeout")

        with patch("httpx.Client", mock_cls):
            with pytest.raises(EmbeddingClientError) as exc_info:
                client.embed_batch(["text"])

        assert "타임아웃" in str(exc_info.value)
        assert exc_info.value.cause is not None

    def test_http_status_error_raises_embedding_client_error(self):
        """HTTP 5xx 응답 시 EmbeddingClientError를 발생시킨다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)
        mock_cls = MagicMock()
        mock_ctx = MagicMock()
        mock_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)

        # raise_for_status()가 HTTPStatusError를 발생시키는 mock 응답
        error_response = MagicMock()
        error_response.status_code = 500
        http_error = httpx.HTTPStatusError(
            "500 Internal Server Error",
            request=httpx.Request("POST", f"{FAKE_ENDPOINT}/v1/embeddings"),
            response=error_response,
        )
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = http_error
        mock_ctx.post.return_value = mock_resp

        with patch("httpx.Client", mock_cls):
            with pytest.raises(EmbeddingClientError) as exc_info:
                client.embed_batch(["text"])

        assert "500" in str(exc_info.value)

    def test_connection_error_raises_embedding_client_error(self):
        """연결 오류 발생 시 EmbeddingClientError를 발생시킨다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)
        mock_cls = MagicMock()
        mock_ctx = MagicMock()
        mock_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.post.side_effect = httpx.ConnectError("connection refused")

        with patch("httpx.Client", mock_cls):
            with pytest.raises(EmbeddingClientError) as exc_info:
                client.embed_batch(["text"])

        assert "연결 오류" in str(exc_info.value)

    def test_malformed_response_raises_embedding_client_error(self):
        """응답 형식이 예상과 다를 때 EmbeddingClientError를 발생시킨다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"unexpected": "format"}
        mock_cls, _ = _patch_httpx_client(mock_resp)

        with patch("httpx.Client", mock_cls):
            with pytest.raises(EmbeddingClientError) as exc_info:
                client.embed_batch(["text"])

        assert "파싱 오류" in str(exc_info.value)

    def test_count_mismatch_raises_embedding_client_error(self):
        """응답 임베딩 수가 입력 텍스트 수와 다를 때 EmbeddingClientError를 발생시킨다."""
        client = BgeM3EmbeddingClient(endpoint=FAKE_ENDPOINT)

        # 2개를 요청했지만 1개만 응답
        mock_resp = _make_mock_response([[0.1, 0.2]])
        mock_cls, _ = _patch_httpx_client(mock_resp)

        with patch("httpx.Client", mock_cls):
            with pytest.raises(EmbeddingClientError) as exc_info:
                client.embed_batch(["text1", "text2"])

        assert "불일치" in str(exc_info.value)

    def test_embedding_client_error_is_book_flow_error(self):
        """EmbeddingClientError는 BookFlowError의 서브클래스다."""
        from src.errors import BookFlowError

        err = EmbeddingClientError("test error")
        assert isinstance(err, BookFlowError)

    def test_embedding_client_error_with_cause(self):
        """cause가 설정된 경우 문자열 표현에 cause가 포함된다."""
        cause = ValueError("원인 오류")
        err = EmbeddingClientError("최상위 오류", cause=cause)
        assert "caused by" in str(err)


# ---------------------------------------------------------------------------
# build_user_query_text
# ---------------------------------------------------------------------------


class TestBuildUserQueryText:
    def test_high_risk_user_includes_completion_hint(self):
        """HIGH 위험 유저는 완독 가능성 관련 문구를 포함한다."""
        profile = {
            "preferred_genres": ["소설"],
            "risk_level": "HIGH",
        }
        result = build_user_query_text(profile)
        assert "완독" in result

    def test_low_risk_user_includes_exploration_hint(self):
        """LOW 위험 유저는 탐색 관련 문구를 포함한다."""
        profile = {
            "preferred_genres": ["소설"],
            "risk_level": "LOW",
        }
        result = build_user_query_text(profile)
        assert "탐색" in result

    def test_preferred_genres_included(self):
        """선호 장르가 쿼리 텍스트에 포함된다."""
        profile = {"preferred_genres": ["추리", "SF"], "risk_level": "LOW"}
        result = build_user_query_text(profile)
        assert "추리" in result
        assert "SF" in result

    def test_preferred_authors_included(self):
        """선호 작가가 쿼리 텍스트에 포함된다."""
        profile = {"preferred_authors": ["김영하", "한강"], "risk_level": "LOW"}
        result = build_user_query_text(profile)
        assert "김영하" in result
        assert "한강" in result

    def test_recent_books_included(self):
        """최근 읽은 도서 제목이 쿼리 텍스트에 포함된다."""
        profile = {
            "recent_books": ["채식주의자", "82년생 김지영"],
            "risk_level": "LOW",
        }
        result = build_user_query_text(profile)
        assert "채식주의자" in result

    def test_recent_books_capped_at_3(self):
        """최근 읽은 도서는 최대 3권까지만 포함한다."""
        profile = {
            "recent_books": ["A", "B", "C", "D", "E"],
            "risk_level": "LOW",
        }
        result = build_user_query_text(profile)
        assert "D" not in result
        assert "E" not in result

    def test_peak_hour_commute_morning_included(self):
        """아침 출퇴근 시간대(7~9시)에는 출퇴근 관련 문구가 포함된다."""
        profile = {"risk_level": "LOW", "peak_reading_hour": 8}
        result = build_user_query_text(profile)
        assert "출퇴근" in result

    def test_peak_hour_commute_evening_included(self):
        """저녁 출퇴근 시간대(18~21시)에는 출퇴근 관련 문구가 포함된다."""
        profile = {"risk_level": "LOW", "peak_reading_hour": 19}
        result = build_user_query_text(profile)
        assert "출퇴근" in result

    def test_peak_hour_non_commute_no_commute_hint(self):
        """출퇴근 시간대가 아니면 출퇴근 문구가 없다."""
        profile = {"risk_level": "LOW", "peak_reading_hour": 14}
        result = build_user_query_text(profile)
        assert "출퇴근" not in result

    def test_empty_profile_returns_default(self):
        """프로파일이 모두 비어 있어도 기본 문장을 반환한다."""
        result = build_user_query_text({})
        assert isinstance(result, str)
        assert len(result) > 0

    def test_none_fields_handled_gracefully(self):
        """None 값 필드가 있어도 오류 없이 처리된다."""
        profile = {
            "preferred_genres": None,
            "preferred_authors": None,
            "recent_books": None,
            "risk_level": "LOW",
        }
        result = build_user_query_text(profile)
        assert isinstance(result, str)

    def test_returns_string(self):
        """항상 문자열을 반환한다."""
        result = build_user_query_text({"risk_level": "HIGH"})
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# BookEmbeddingPipeline
# ---------------------------------------------------------------------------


class TestBookEmbeddingPipeline:
    """BookEmbeddingPipeline 단위 테스트."""

    def _make_stub_client(self, vector: list[float] | None = None) -> EmbeddingClient:
        """스텁 EmbeddingClient를 생성한다."""
        vec = vector or [0.1, 0.2, 0.3]

        class StubClient(EmbeddingClient):
            def embed(self, text: str) -> list[float]:
                return vec

            def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return [vec for _ in texts]

        return StubClient()

    def test_embed_book_returns_vector(self):
        """embed_book()은 도서 메타데이터 임베딩 벡터를 반환한다."""
        stub = self._make_stub_client([0.5, 0.6, 0.7])
        pipeline = BookEmbeddingPipeline(stub)

        result = pipeline.embed_book({"title": "테스트 책", "author": "작가"})
        assert result == [0.5, 0.6, 0.7]

    def test_embed_book_raises_on_missing_title(self):
        """title 누락 시 ValueError를 발생시킨다."""
        pipeline = BookEmbeddingPipeline(self._make_stub_client())
        with pytest.raises(ValueError, match="title"):
            pipeline.embed_book({"author": "작가"})

    def test_embed_book_raises_on_missing_author(self):
        """author 누락 시 ValueError를 발생시킨다."""
        pipeline = BookEmbeddingPipeline(self._make_stub_client())
        with pytest.raises(ValueError, match="author"):
            pipeline.embed_book({"title": "책 제목"})

    def test_embed_book_raises_on_empty_title(self):
        """title이 공백 문자열이면 ValueError를 발생시킨다."""
        pipeline = BookEmbeddingPipeline(self._make_stub_client())
        with pytest.raises(ValueError, match="title"):
            pipeline.embed_book({"title": "   ", "author": "작가"})

    def test_embed_book_includes_genre_and_description(self):
        """genre와 description이 임베딩 텍스트에 포함된다."""
        received_texts: list[str] = []

        class CapturingClient(EmbeddingClient):
            def embed(self, text: str) -> list[float]:
                received_texts.append(text)
                return [0.1]

            def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return [[0.1] for _ in texts]

        pipeline = BookEmbeddingPipeline(CapturingClient())
        pipeline.embed_book(
            {
                "title": "우리가 빛의 속도로 갈 수 없다면",
                "author": "김초엽",
                "genre": "SF",
                "description": "미래 사회를 배경으로 한 소설",
            }
        )

        assert len(received_texts) == 1
        text = received_texts[0]
        assert "우리가 빛의 속도로 갈 수 없다면" in text
        assert "김초엽" in text
        assert "SF" in text
        assert "미래 사회" in text

    def test_embed_book_chunks_returns_vectors_for_all_chunks(self):
        """embed_book_chunks()는 모든 청크에 대한 벡터를 반환한다."""
        stub = self._make_stub_client([0.1, 0.2])
        pipeline = BookEmbeddingPipeline(stub)

        chunks = ["청크 A", "청크 B", "청크 C"]
        result = pipeline.embed_book_chunks("book-001", chunks)

        assert len(result) == 3
        assert all(v == [0.1, 0.2] for v in result)

    def test_embed_book_chunks_raises_on_empty_chunks(self):
        """빈 청크 리스트를 전달하면 ValueError를 발생시킨다."""
        pipeline = BookEmbeddingPipeline(self._make_stub_client())
        with pytest.raises(ValueError, match="chunks must not be empty"):
            pipeline.embed_book_chunks("book-001", [])

    def test_embed_book_chunks_delegates_to_embed_batch(self):
        """embed_book_chunks()는 내부적으로 embed_batch()를 호출한다."""
        call_log: list[list[str]] = []

        class SpyClient(EmbeddingClient):
            def embed(self, text: str) -> list[float]:
                return [0.0]

            def embed_batch(self, texts: list[str]) -> list[list[float]]:
                call_log.append(texts)
                return [[0.0] for _ in texts]

        pipeline = BookEmbeddingPipeline(SpyClient())
        chunks = ["chunk1", "chunk2"]
        pipeline.embed_book_chunks("book-xyz", chunks)

        assert call_log == [chunks]


# ---------------------------------------------------------------------------
# _build_book_text (internal helper)
# ---------------------------------------------------------------------------


class TestBuildBookText:
    def test_includes_title_and_author(self):
        result = _build_book_text({"title": "채식주의자", "author": "한강"})
        assert "채식주의자" in result
        assert "한강" in result

    def test_includes_genre_when_present(self):
        result = _build_book_text({"title": "책", "author": "작가", "genre": "소설"})
        assert "소설" in result

    def test_excludes_genre_when_absent(self):
        result = _build_book_text({"title": "책", "author": "작가"})
        assert "장르" not in result

    def test_includes_description_when_present(self):
        result = _build_book_text(
            {"title": "책", "author": "작가", "description": "아름다운 이야기"}
        )
        assert "아름다운 이야기" in result

    def test_excludes_description_when_none(self):
        result = _build_book_text(
            {"title": "책", "author": "작가", "description": None}
        )
        assert "소개" not in result
