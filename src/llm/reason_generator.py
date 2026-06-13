"""ReasonGenerator — 개인화 추천 사유 문구 생성 모듈.

LLMRouter와 RAGContextBuilder를 통해 유저별 개인화 추천 사유 문구를 생성한다.
3초 타임아웃을 보장하며, LLM 호출 실패 시 규칙 기반 대체 문구로 자동 전환한다.
모든 추론 요청은 Langfuse Cloud에 기록된다.

주요 동작:
- generate(): RAG 컨텍스트 구성 → LLM 호출 (3초 타임아웃) → Langfuse 로깅
- _fallback_reason(): HIGH 유저는 완독 가능 일수 기반, LOW 유저는 최근 도서 기반 문구
- LLM 실패 시 _fallback_reason() 자동 전환 + log_llm_fallback() 호출
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Any, Optional

from src.errors import LLMClientError
from src.llm.rag_builder import RAGContextBuilder
from src.llm.router import LLMRouter
from src.models import LLMInferenceLog, RecommendedBook

logger = logging.getLogger(__name__)

# LLM 호출 타임아웃 (초)
_LLM_TIMEOUT_SECONDS: float = 3.0

# 독서 속도 기반 완독 일수 계산 기본값 (wpm)
_DEFAULT_AVG_SPEED_WPM: float = 200.0
# 한 페이지 평균 단어 수 추정 (한국어 기준)
_WORDS_PER_PAGE: int = 250
# 하루 평균 독서 시간 (분)
_DEFAULT_DAILY_READING_MINUTES: float = 30.0


def log_llm_fallback(
    user_id: str,
    book_id: str,
    reason: str,
    error_message: Optional[str] = None,
) -> None:
    """LLM 호출 실패로 규칙 기반 대체 문구로 전환될 때 경고를 로깅한다.

    Args:
        user_id: 유저 식별자
        book_id: 도서 식별자
        reason: 전환 사유 (예: 타임아웃, LLMClientError, 예상치 못한 예외)
        error_message: 원본 오류 메시지 (선택 사항)
    """
    logger.warning(
        "LLM fallback triggered: user_id=%r, book_id=%r, reason=%s, error=%s",
        user_id,
        book_id,
        reason,
        error_message or "N/A",
    )


class ReasonGenerator:
    """개인화 추천 사유 문구를 생성하는 컴포넌트.

    LLMRouter를 통해 A/B 실험군에 맞는 LLMClient를 선택하고,
    RAGContextBuilder로 구성한 컨텍스트를 포함하여 문구를 생성한다.

    3초 내 응답이 보장되며, 실패 시 규칙 기반 대체 문구를 반환한다.
    모든 추론 요청은 Langfuse Cloud에 기록된다.

    Args:
        llm_router: A/B 테스트 분기를 담당하는 LLMRouter 인스턴스
        rag_builder: RAG 컨텍스트를 구성하는 RAGContextBuilder 인스턴스
        langfuse_client: Langfuse 클라이언트 (None이면 로깅 생략).
                         테스트 시 mock으로 교체 가능.
    """

    def __init__(
        self,
        llm_router: LLMRouter,
        rag_builder: RAGContextBuilder,
        langfuse_client: Optional[Any] = None,
    ) -> None:
        self._router = llm_router
        self._rag_builder = rag_builder
        self._langfuse = langfuse_client

    # ------------------------------------------------------------------
    # 공개 인터페이스
    # ------------------------------------------------------------------

    def generate(
        self,
        user_id: str,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> str:
        """개인화 추천 사유 문구를 생성한다.

        RAGContextBuilder로 컨텍스트를 구성한 후 LLMRouter가 선택한
        LLMClient를 통해 문구를 생성한다.
        3초 내 완료되지 않으면 타임아웃 처리하고 규칙 기반 대체 문구를 반환한다.

        Args:
            user_id: 유저 식별자 (A/B 그룹 배정 및 Langfuse 로깅에 사용)
            user_profile: 유저 프로파일 딕셔너리
                (risk_level, recent_books, next_billing_days, avg_reading_speed_wpm 등)
            book: 추천 도서 RecommendedBook 인스턴스

        Returns:
            생성된 추천 사유 문구 (비어 있지 않은 문자열).
            LLM 실패 시 규칙 기반 대체 문구.
        """
        start_time = time.monotonic()
        llm_client = self._router.get_client_for_user(user_id)
        ab_group = self._resolve_ab_group(user_id)

        generated_reason: Optional[str] = None
        success = True
        error_message: Optional[str] = None

        try:
            generated_reason = self._call_llm_with_timeout(
                user_id=user_id,
                user_profile=user_profile,
                book=book,
                llm_client=llm_client,
            )
        except concurrent.futures.TimeoutError:
            success = False
            error_message = f"LLM 타임아웃 ({_LLM_TIMEOUT_SECONDS}s 초과)"
            log_llm_fallback(
                user_id=user_id,
                book_id=book.book_id,
                reason="timeout",
                error_message=error_message,
            )
            generated_reason = self._fallback_reason(user_profile, book)
        except LLMClientError as exc:
            success = False
            error_message = str(exc)
            log_llm_fallback(
                user_id=user_id,
                book_id=book.book_id,
                reason="LLMClientError",
                error_message=error_message,
            )
            generated_reason = self._fallback_reason(user_profile, book)
        except Exception as exc:
            success = False
            error_message = f"예상치 못한 오류: {exc}"
            log_llm_fallback(
                user_id=user_id,
                book_id=book.book_id,
                reason="unexpected_error",
                error_message=error_message,
            )
            generated_reason = self._fallback_reason(user_profile, book)

        latency_ms = (time.monotonic() - start_time) * 1000.0
        model_name = getattr(llm_client, "_model_name", type(llm_client).__name__)

        # Langfuse 로깅
        self._log_to_langfuse(
            user_id=user_id,
            book_id=book.book_id,
            model_name=model_name,
            ab_group=ab_group,
            generated_reason=generated_reason,
            latency_ms=latency_ms,
            success=success,
            error_message=error_message,
        )

        return generated_reason

    # ------------------------------------------------------------------
    # 비공개 헬퍼
    # ------------------------------------------------------------------

    def _call_llm_with_timeout(
        self,
        user_id: str,
        user_profile: dict[str, Any],
        book: RecommendedBook,
        llm_client: Any,
    ) -> str:
        """ThreadPoolExecutor를 이용해 LLM 호출에 3초 타임아웃을 적용한다.

        Args:
            user_id: 유저 식별자
            user_profile: 유저 프로파일 딕셔너리
            book: 추천 도서
            llm_client: 사용할 LLMClient 인스턴스

        Returns:
            LLM이 생성한 추천 사유 문구

        Raises:
            concurrent.futures.TimeoutError: 3초 초과 시
            LLMClientError: LLM 호출 자체의 오류
            Exception: 그 외 예상치 못한 예외
        """
        # RAG 컨텍스트 구성
        context = self._rag_builder.build_context(profile=user_profile, book=book)

        # 도서 메타데이터 딕셔너리 구성
        book_metadata: dict[str, Any] = {
            "title": book.title,
            "author": book.author,
            "genre": book.genre,
            "total_pages": book.total_pages,
            "engagement_score": book.engagement_score,
            "context": context,
        }

        # 유저 프로파일에 컨텍스트 주입
        enriched_profile = {**user_profile, "rag_context": context}

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                llm_client.generate_recommendation_reason,
                enriched_profile,
                book_metadata,
            )
            # TimeoutError는 호출자에게 전파
            result = future.result(timeout=_LLM_TIMEOUT_SECONDS)

        if not result or not result.strip():
            # LLM이 빈 문자열을 반환한 경우 fallback
            raise LLMClientError("LLM이 빈 추천 문구를 반환했습니다.")

        return result.strip()

    def _fallback_reason(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> str:
        """규칙 기반 대체 추천 사유 문구를 생성한다.

        HIGH 위험 유저:
            "{분량}쪽 분량으로 {n}일 안에 완독하기 좋아요."
        LOW 위험 유저 (기본):
            "최근 읽으신 {최근 도서}와 비슷한 분위기예요."

        Args:
            user_profile: 유저 프로파일 딕셔너리
            book: 추천 도서

        Returns:
            규칙 기반 추천 사유 문구 (비어 있지 않은 문자열)
        """
        risk_level = user_profile.get("risk_level", "LOW")

        if risk_level == "HIGH":
            return self._fallback_high_risk(user_profile, book)
        else:
            return self._fallback_low_risk(user_profile, book)

    def _fallback_high_risk(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> str:
        """HIGH 위험 유저용 규칙 기반 대체 문구.

        "{분량}쪽 분량으로 {n}일 안에 완독하기 좋아요."

        n은 (total_pages / words_per_page) / (avg_speed * daily_minutes)로 계산한다.
        """
        total_pages = book.total_pages or 0
        avg_speed_wpm: float = float(
            user_profile.get("avg_reading_speed_wpm", _DEFAULT_AVG_SPEED_WPM)
        )
        # 0이면 기본값 사용
        if avg_speed_wpm <= 0:
            avg_speed_wpm = _DEFAULT_AVG_SPEED_WPM

        daily_reading_minutes: float = float(
            user_profile.get("daily_reading_minutes", _DEFAULT_DAILY_READING_MINUTES)
        )
        if daily_reading_minutes <= 0:
            daily_reading_minutes = _DEFAULT_DAILY_READING_MINUTES

        # 완독 소요 일수 계산
        words_in_book = total_pages * _WORDS_PER_PAGE
        words_per_day = avg_speed_wpm * daily_reading_minutes
        days_to_finish = max(1, round(words_in_book / words_per_day))

        return f"{total_pages}쪽 분량으로 {days_to_finish}일 안에 완독하기 좋아요."

    def _fallback_low_risk(
        self,
        user_profile: dict[str, Any],
        book: RecommendedBook,
    ) -> str:
        """LOW 위험 유저용 규칙 기반 대체 문구.

        "최근 읽으신 {최근 도서}와 비슷한 분위기예요."
        recent_books가 없으면 도서 장르/저자 기반 문구로 대체한다.
        """
        recent_books: list = user_profile.get("recent_books") or []
        if recent_books:
            latest_book = str(recent_books[0])
            return f"최근 읽으신 {latest_book}와 비슷한 분위기예요."

        # 최근 도서가 없는 경우 장르/저자 기반 문구
        genre = book.genre
        if genre:
            return f"{genre} 장르를 좋아하신다면 마음에 드실 거예요."
        return f"{book.author}의 작품을 좋아하신다면 추천드려요."

    def _resolve_ab_group(self, user_id: str) -> str:
        """user_id에 배정된 A/B 그룹 이름을 반환한다.

        LLMRouter의 내부 상태에서 그룹 이름을 추론한다.

        Args:
            user_id: 유저 식별자

        Returns:
            그룹 이름 문자열 (예: "exaone", "llama")
        """
        assigned_client = self._router.get_client_for_user(user_id)
        for name, client in self._router._clients.items():
            if client is assigned_client:
                return name
        return "unknown"

    def _log_to_langfuse(
        self,
        user_id: str,
        book_id: str,
        model_name: str,
        ab_group: str,
        generated_reason: str,
        latency_ms: float,
        success: bool,
        error_message: Optional[str],
    ) -> None:
        """Langfuse Cloud에 LLM 추론 로그를 기록한다.

        Requirements 10.1: model_name, ab_group, generated_reason, latency_ms
        4개 필드를 반드시 포함한다.

        Args:
            user_id: 유저 식별자
            book_id: 도서 식별자
            model_name: 사용된 LLM 모델 이름
            ab_group: A/B 실험군 이름
            generated_reason: 생성된 추천 사유 문구
            latency_ms: 응답 레이턴시 (밀리초)
            success: LLM 호출 성공 여부
            error_message: 실패 시 오류 메시지
        """
        if self._langfuse is None:
            logger.debug(
                "Langfuse 클라이언트가 설정되지 않아 추론 로그를 생략합니다. "
                "user_id=%r, book_id=%r, model_name=%r, latency_ms=%.1f",
                user_id,
                book_id,
                model_name,
                latency_ms,
            )
            return

        try:
            self._langfuse.trace(
                name="recommendation_reason_generation",
                user_id=user_id,
                metadata={
                    "model_name": model_name,
                    "ab_group": ab_group,
                    "generated_reason": generated_reason,
                    "latency_ms": latency_ms,
                    "book_id": book_id,
                    "success": success,
                    "error_message": error_message,
                },
            )
        except Exception as exc:
            # Langfuse 로깅 실패는 문구 생성 결과에 영향 주지 않음
            logger.warning(
                "Langfuse 로깅 실패 (무시): user_id=%r, book_id=%r, error=%s",
                user_id,
                book_id,
                exc,
            )
