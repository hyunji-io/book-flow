"""LLM 클라이언트 추상 인터페이스 및 구체 구현체.

vLLM OpenAI-호환 엔드포인트(/v1/chat/completions)를 통해
개인화 추천 사유 문구를 생성한다.

구현체:
- ExaoneClient: EXAONE 3.5, timeout=3.0s, 짧고 자연스러운 한국어 문구 특화
- LlamaKoreanClient: Llama 3.3, timeout=5.0s, 심층 독서 이력 기반 카피라이팅 특화
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import httpx

from src.errors import LLMClientError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 시스템 프롬프트 상수
# ---------------------------------------------------------------------------

_EXAONE_SYSTEM_PROMPT = (
    "당신은 도서 추천 전문가입니다. "
    "유저의 독서 이력과 도서 정보를 바탕으로 "
    "짧고 자연스러운 한국어 추천 사유를 한 문장으로 작성하세요. "
    "문장은 간결하고 친근하며, 30자 이내로 작성하세요."
)

_LLAMA_SYSTEM_PROMPT = (
    "당신은 독서 큐레이터입니다. "
    "유저의 독서 패턴, 선호 장르, 최근 읽은 도서를 심층 분석하여 "
    "개인화된 추천 사유를 한 문장으로 작성하세요. "
    "독서 이력과 도서 특징을 구체적으로 연결하여 설명하세요."
)


# ---------------------------------------------------------------------------
# 프롬프트 빌더
# ---------------------------------------------------------------------------


def _build_user_prompt(
    user_profile: dict[str, Any], book_metadata: dict[str, Any]
) -> str:
    """유저 프로파일과 도서 메타데이터를 결합한 사용자 프롬프트를 생성한다."""
    parts: list[str] = []

    # 유저 프로파일 정보
    recent_books = user_profile.get("recent_books") or []
    preferred_genres = user_profile.get("preferred_genres") or []
    risk_level = user_profile.get("risk_level", "")

    if recent_books:
        recent_str = ", ".join(str(b) for b in recent_books[:3])
        parts.append(f"최근 읽은 도서: {recent_str}")

    if preferred_genres:
        genre_str = ", ".join(str(g) for g in preferred_genres)
        parts.append(f"선호 장르: {genre_str}")

    if risk_level == "HIGH":
        next_billing_days = user_profile.get("next_billing_days")
        if next_billing_days is not None:
            parts.append(f"다음 결제까지 {next_billing_days}일 남음")

    # 도서 메타데이터
    title = book_metadata.get("title", "")
    author = book_metadata.get("author", "")
    genre = book_metadata.get("genre", "")
    total_pages = book_metadata.get("total_pages")

    book_parts: list[str] = []
    if title:
        book_parts.append(f"제목: {title}")
    if author:
        book_parts.append(f"저자: {author}")
    if genre:
        book_parts.append(f"장르: {genre}")
    if total_pages is not None:
        book_parts.append(f"분량: {total_pages}쪽")

    if book_parts:
        parts.append("추천 도서 정보 — " + ", ".join(book_parts))

    parts.append("위 정보를 바탕으로 추천 사유를 한 문장으로 작성하세요.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 추상 기반 클래스
# ---------------------------------------------------------------------------


class LLMClient(ABC):
    """LLM 모델 엔진과의 통신을 추상화한 인터페이스.

    구체 구현체는 vLLM OpenAI-호환 엔드포인트를 호출하여
    개인화 추천 사유 문구를 생성한다.
    """

    @abstractmethod
    def generate_recommendation_reason(
        self, user_profile: dict[str, Any], book_metadata: dict[str, Any]
    ) -> str:
        """개인화 추천 사유 문구를 생성한다.

        Args:
            user_profile: 유저 프로파일 딕셔너리
                (recent_books, preferred_genres, risk_level, next_billing_days 등)
            book_metadata: 도서 메타데이터 딕셔너리
                (title, author, genre, total_pages 등)

        Returns:
            생성된 추천 사유 문구 (비어 있지 않은 문자열)

        Raises:
            LLMClientError: vLLM 엔드포인트 호출 실패, 타임아웃, 응답 파싱 오류 등
        """
        ...


# ---------------------------------------------------------------------------
# 공통 vLLM 호출 믹스인
# ---------------------------------------------------------------------------


class _VllmClientBase(LLMClient):
    """vLLM OpenAI-호환 /v1/chat/completions 엔드포인트 공통 호출 로직.

    서브클래스는 `_system_prompt`, `_model_name`, `_timeout`을 제공해야 한다.
    """

    _system_prompt: str
    _model_name: str

    def __init__(self, endpoint: str, timeout: float) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._timeout = timeout

    def generate_recommendation_reason(
        self, user_profile: dict[str, Any], book_metadata: dict[str, Any]
    ) -> str:
        """vLLM 엔드포인트를 호출하여 추천 사유 문구를 생성한다.

        Raises:
            LLMClientError: 타임아웃, HTTP 오류, 파싱 오류, 기타 오류 발생 시
        """
        url = f"{self._endpoint}/v1/chat/completions"
        user_prompt = _build_user_prompt(user_profile, book_metadata)

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 80,
            "temperature": 0.7,
        }

        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            msg = f"[{self.__class__.__name__}] vLLM 엔드포인트 타임아웃 (timeout={self._timeout}s): {exc}"
            logger.warning(msg)
            raise LLMClientError(msg, cause=exc) from exc
        except httpx.HTTPStatusError as exc:
            msg = (
                f"[{self.__class__.__name__}] vLLM 엔드포인트 HTTP 오류 "
                f"(status={exc.response.status_code}): {exc}"
            )
            logger.warning(msg)
            raise LLMClientError(msg, cause=exc) from exc
        except httpx.HTTPError as exc:
            msg = f"[{self.__class__.__name__}] vLLM 엔드포인트 연결 오류: {exc}"
            logger.warning(msg)
            raise LLMClientError(msg, cause=exc) from exc
        except Exception as exc:
            msg = f"[{self.__class__.__name__}] 예상치 못한 오류: {exc}"
            logger.error(msg, exc_info=True)
            raise LLMClientError(msg, cause=exc) from exc

        return self._parse_response(response)

    def _parse_response(self, response: httpx.Response) -> str:
        """OpenAI-호환 응답에서 생성된 텍스트를 추출한다.

        Raises:
            LLMClientError: 응답 형식이 예상과 다를 때
        """
        try:
            data = response.json()
            choices = data["choices"]
            if not choices:
                raise LLMClientError(
                    f"[{self.__class__.__name__}] 응답 파싱 오류: choices가 비어 있음"
                )
            text: str = choices[0]["message"]["content"]
            return text.strip()
        except LLMClientError:
            raise
        except Exception as exc:
            msg = f"[{self.__class__.__name__}] 응답 파싱 오류: {exc}"
            logger.warning(msg)
            raise LLMClientError(msg, cause=exc) from exc


# ---------------------------------------------------------------------------
# 구체 구현체
# ---------------------------------------------------------------------------


class ExaoneClient(_VllmClientBase):
    """EXAONE 3.5 기반 LLM 클라이언트.

    짧고 자연스러운 한국어 추천 문구 생성에 최적화되어 있다.
    기본 타임아웃은 3.0초이다.
    """

    _system_prompt = _EXAONE_SYSTEM_PROMPT
    _model_name = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"

    def __init__(
        self,
        endpoint: str,
        timeout: float = 3.0,
        model_name: str | None = None,
    ) -> None:
        super().__init__(endpoint=endpoint, timeout=timeout)
        if model_name is not None:
            self._model_name = model_name


class LlamaKoreanClient(_VllmClientBase):
    """Llama 3.3 기반 한국어 LLM 클라이언트.

    심층 독서 이력 기반 카피라이팅에 최적화되어 있다.
    기본 타임아웃은 5.0초이다.
    """

    _system_prompt = _LLAMA_SYSTEM_PROMPT
    _model_name = "meta-llama/Llama-3.3-70B-Instruct"

    def __init__(
        self,
        endpoint: str,
        timeout: float = 5.0,
        model_name: str | None = None,
    ) -> None:
        super().__init__(endpoint=endpoint, timeout=timeout)
        if model_name is not None:
            self._model_name = model_name
