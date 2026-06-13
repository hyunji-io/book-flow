"""임베딩 클라이언트 추상화 및 bge-m3 구현체.

EmbeddingClient ABC: embed(), embed_batch() 인터페이스 정의
BgeM3EmbeddingClient: bge-m3 자체 서빙 엔드포인트 호출 (httpx, timeout=5s)
build_user_query_text(): 유저 프로파일을 임베딩 쿼리 문장으로 변환
BookEmbeddingPipeline: embed_book(), embed_book_chunks()
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

import httpx

from src.errors import BookFlowError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 커스텀 예외
# ---------------------------------------------------------------------------


class EmbeddingClientError(BookFlowError):
    """임베딩 클라이언트 관련 오류.

    엔드포인트 호출 실패, 타임아웃, 응답 파싱 오류 등에서 발생한다.
    """


# ---------------------------------------------------------------------------
# EmbeddingClient 추상 인터페이스
# ---------------------------------------------------------------------------


class EmbeddingClient(ABC):
    """임베딩 모델 엔진과의 통신을 추상화한 인터페이스.

    PoC:        BgeM3EmbeddingClient  (bge-m3 단일 모델, 도서+유저 쿼리 모두)
    Production: 용도별 분리 서버 (bge-m3 도서용 / KoSimCSE 유저 쿼리용)
    """

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """단일 텍스트를 벡터로 변환한다.

        Args:
            text: 임베딩할 텍스트.

        Returns:
            float 리스트로 표현된 임베딩 벡터.

        Raises:
            EmbeddingClientError: 임베딩 호출 실패 시.
        """
        ...

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """텍스트 목록을 배치로 벡터 변환한다.

        Args:
            texts: 임베딩할 텍스트 리스트.

        Returns:
            각 텍스트에 대응하는 임베딩 벡터 리스트.

        Raises:
            EmbeddingClientError: 임베딩 호출 실패 시.
        """
        ...


# ---------------------------------------------------------------------------
# BgeM3EmbeddingClient 구현체
# ---------------------------------------------------------------------------


class BgeM3EmbeddingClient(EmbeddingClient):
    """bge-m3 자체 서빙 엔드포인트를 호출하는 임베딩 클라이언트.

    httpx를 사용하며 타임아웃은 5초로 고정한다.
    엔드포인트는 OpenAI 호환 /v1/embeddings API를 따른다.

    Args:
        endpoint: bge-m3 서빙 엔드포인트 base URL.
                  예: "http://embed-bge-m3.book-flow-embed.svc.cluster.local:8080"
        model_name: 엔드포인트에 전달할 모델 이름. 기본값 "BAAI/bge-m3".
        timeout: httpx 요청 타임아웃(초). 기본값 5.0.
    """

    DEFAULT_MODEL = "BAAI/bge-m3"
    EMBEDDINGS_PATH = "/v1/embeddings"

    def __init__(
        self,
        endpoint: str,
        model_name: str = DEFAULT_MODEL,
        timeout: float = 5.0,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._model_name = model_name
        self._timeout = timeout

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        """단일 텍스트를 bge-m3로 임베딩한다.

        Args:
            text: 임베딩할 텍스트.

        Returns:
            임베딩 벡터 (float 리스트).

        Raises:
            EmbeddingClientError: 네트워크 오류, 타임아웃, HTTP 에러, 파싱 오류 발생 시.
        """
        embeddings = self.embed_batch([text])
        return embeddings[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """텍스트 목록을 배치로 bge-m3 엔드포인트에 전달하여 임베딩한다.

        Args:
            texts: 임베딩할 텍스트 리스트.

        Returns:
            각 텍스트에 대응하는 임베딩 벡터 리스트 (입력 순서 유지).

        Raises:
            EmbeddingClientError: 네트워크 오류, 타임아웃, HTTP 에러, 파싱 오류 발생 시.
            ValueError: texts가 빈 리스트인 경우.
        """
        if not texts:
            raise ValueError("texts must not be empty")

        url = f"{self._endpoint}{self.EMBEDDINGS_PATH}"
        payload = {"input": texts, "model": self._model_name}

        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise EmbeddingClientError(
                f"bge-m3 임베딩 요청 타임아웃 ({self._timeout}s): {url}",
                cause=exc,
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise EmbeddingClientError(
                f"bge-m3 엔드포인트 HTTP 오류 {exc.response.status_code}: {url}",
                cause=exc,
            ) from exc
        except httpx.RequestError as exc:
            raise EmbeddingClientError(
                f"bge-m3 엔드포인트 연결 오류: {url}",
                cause=exc,
            ) from exc

        return self._parse_response(response.json(), expected_count=len(texts))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_response(
        self, data: dict[str, Any], expected_count: int
    ) -> list[list[float]]:
        """OpenAI 호환 임베딩 응답을 파싱한다.

        Args:
            data: 응답 JSON.
            expected_count: 기대하는 임베딩 개수.

        Returns:
            임베딩 벡터 리스트 (index 기준 정렬).

        Raises:
            EmbeddingClientError: 응답 형식이 예상과 다를 경우.
        """
        try:
            items: list[dict[str, Any]] = data["data"]
            # index 기준 정렬하여 입력 순서와 일치시킨다
            items_sorted = sorted(items, key=lambda x: x["index"])
            embeddings = [item["embedding"] for item in items_sorted]
        except (KeyError, TypeError) as exc:
            raise EmbeddingClientError(
                f"bge-m3 응답 파싱 오류: 예상 형식과 다름 — {data!r}",
                cause=exc,
            ) from exc

        if len(embeddings) != expected_count:
            raise EmbeddingClientError(
                f"bge-m3 응답 임베딩 수 불일치: 기대 {expected_count}, 실제 {len(embeddings)}"
            )

        return embeddings


# ---------------------------------------------------------------------------
# 유저 프로파일 임베딩 쿼리 문장 변환
# ---------------------------------------------------------------------------


def build_user_query_text(profile: dict[str, Any]) -> str:
    """유저 프로파일을 임베딩 쿼리용 자연어 문장으로 변환한다.

    bge-m3 임베딩 품질을 높이기 위해 유저의 독서 취향과 현재 상황을
    자연어로 서술한 문장을 생성한다.

    Args:
        profile: 유저 프로파일 딕셔너리. 다음 키를 사용한다:
            - preferred_genres (list[str]): 선호 장르 목록
            - preferred_authors (list[str]): 선호 작가 목록
            - recent_books (list[str]): 최근 읽은 도서 제목 목록
            - risk_level (str): 위험 등급 "HIGH" | "LOW"
            - avg_reading_speed_wpm (float | None): 평균 읽기 속도 (분당 단어 수)
            - peak_reading_hour (int | None): 집중 독서 시간대 (0~23)

    Returns:
        임베딩 쿼리용 자연어 문장.

    Examples:
        >>> profile = {
        ...     "preferred_genres": ["소설", "추리"],
        ...     "preferred_authors": ["김영하"],
        ...     "recent_books": ["채식주의자"],
        ...     "risk_level": "HIGH",
        ... }
        >>> build_user_query_text(profile)
        '소설, 추리 장르를 좋아하는 독자. 선호 작가: 김영하. 최근 읽은 책: 채식주의자. 완독하기 좋은 짧은 분량의 도서를 원함.'
    """
    parts: list[str] = []

    # 선호 장르
    genres: list[str] = profile.get("preferred_genres") or []
    if genres:
        parts.append(f"{', '.join(genres)} 장르를 좋아하는 독자.")

    # 선호 작가
    authors: list[str] = profile.get("preferred_authors") or []
    if authors:
        parts.append(f"선호 작가: {', '.join(authors)}.")

    # 최근 읽은 도서
    recent_books: list[str] = profile.get("recent_books") or []
    if recent_books:
        parts.append(f"최근 읽은 책: {', '.join(recent_books[:3])}.")

    # HIGH 위험 유저: 완독 가능성 강조
    risk_level: str = profile.get("risk_level", "LOW")
    if risk_level == "HIGH":
        parts.append("완독하기 좋은 짧은 분량의 도서를 원함.")
    else:
        parts.append("새로운 작가와 장르를 탐색하고 싶어함.")

    # 집중 독서 시간대
    peak_hour: Optional[int] = profile.get("peak_reading_hour")
    if peak_hour is not None:
        if 7 <= peak_hour <= 9 or 18 <= peak_hour <= 21:
            parts.append("출퇴근 시간대에 짧게 읽을 수 있는 책을 선호함.")

    if not parts:
        return "다양한 장르의 도서를 추천받고 싶은 독자."

    return " ".join(parts)


# ---------------------------------------------------------------------------
# BookEmbeddingPipeline
# ---------------------------------------------------------------------------


class BookEmbeddingPipeline:
    """도서 메타데이터 및 청크에 대한 임베딩 생성 파이프라인.

    Args:
        client: EmbeddingClient 구현체.
    """

    def __init__(self, client: EmbeddingClient) -> None:
        self._client = client

    def embed_book(self, book_metadata: dict[str, Any]) -> list[float]:
        """도서 메타데이터를 임베딩 벡터로 변환한다.

        title, author, genre, description 필드를 결합하여 단일 텍스트로
        만든 뒤 임베딩한다.

        Args:
            book_metadata: 도서 메타데이터. 다음 키를 사용한다:
                - title (str): 도서 제목
                - author (str): 저자
                - genre (str | None): 장르
                - description (str | None): 도서 소개

        Returns:
            도서 임베딩 벡터.

        Raises:
            EmbeddingClientError: 임베딩 호출 실패 시.
            ValueError: title 또는 author가 누락된 경우.
        """
        title: str = book_metadata.get("title", "").strip()
        author: str = book_metadata.get("author", "").strip()

        if not title:
            raise ValueError("book_metadata must contain a non-empty 'title'")
        if not author:
            raise ValueError("book_metadata must contain a non-empty 'author'")

        text = _build_book_text(book_metadata)
        logger.debug("도서 임베딩 생성: title=%s author=%s", title, author)
        return self._client.embed(text)

    def embed_book_chunks(self, book_id: str, chunks: list[str]) -> list[list[float]]:
        """도서 청크 목록을 배치로 임베딩한다.

        RAG 컨텍스트 빌더가 관련 청크를 검색할 수 있도록
        도서 본문을 청크 단위로 임베딩하여 저장한다.

        Args:
            book_id: 청크가 속한 도서 ID (로깅용).
            chunks: 임베딩할 텍스트 청크 리스트.

        Returns:
            각 청크에 대응하는 임베딩 벡터 리스트 (입력 순서 유지).

        Raises:
            EmbeddingClientError: 임베딩 호출 실패 시.
            ValueError: chunks가 빈 리스트인 경우.
        """
        if not chunks:
            raise ValueError("chunks must not be empty")

        logger.debug(
            "도서 청크 임베딩 생성: book_id=%s chunk_count=%d", book_id, len(chunks)
        )
        return self._client.embed_batch(chunks)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_book_text(book_metadata: dict[str, Any]) -> str:
    """도서 메타데이터를 임베딩용 텍스트로 조합한다."""
    parts: list[str] = []

    title: str = book_metadata.get("title", "").strip()
    author: str = book_metadata.get("author", "").strip()
    genre: str = (book_metadata.get("genre") or "").strip()
    description: str = (book_metadata.get("description") or "").strip()

    parts.append(f"제목: {title}")
    parts.append(f"저자: {author}")
    if genre:
        parts.append(f"장르: {genre}")
    if description:
        parts.append(f"소개: {description}")

    return ". ".join(parts)
