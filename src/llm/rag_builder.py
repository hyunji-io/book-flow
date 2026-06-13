"""RAGContextBuilder — 추천 사유 생성을 위한 RAG 컨텍스트 구성 모듈.

유저 프로파일과 추천 도서 정보를 받아 LLM 프롬프트에 주입할
컨텍스트 문자열을 조립한다.

토큰 예산:
  - 유저 정보 요약  : 최대 100 tokens
  - 도서 핵심 정보  : 최대 150 tokens
  - RAG 청크       : 최대 250 tokens (초과 시 청크 수를 3→2→1로 감소)
  - 총합           : 640 tokens 이하
"""

from __future__ import annotations

from typing import Optional

from src.models import RecommendedBook
from src.search.base import SearchEngine


# ---------------------------------------------------------------------------
# 토큰 예산 상수
# ---------------------------------------------------------------------------

_BUDGET_USER_SUMMARY: int = 100
_BUDGET_BOOK_INFO: int = 150
_BUDGET_RAG_CHUNKS: int = 250
_BUDGET_TOTAL: int = 640

# 한국어 기반 토큰 추정: 1 token ≈ 2 한국어 문자 (≈ len(text) // 2)
_CHARS_PER_TOKEN: int = 2


# ---------------------------------------------------------------------------
# 토큰 추정 헬퍼
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """간단한 문자 수 기반 토큰 수 추정.

    1 token ≈ 2 한국어 문자로 간주한다.
    (영문/숫자는 보수적으로 동일 비율 적용)
    """
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _truncate_to_token_budget(text: str, budget: int) -> str:
    """토큰 예산 이내로 텍스트를 잘라낸다."""
    max_chars = budget * _CHARS_PER_TOKEN
    return text[:max_chars]


# ---------------------------------------------------------------------------
# RAGContextBuilder
# ---------------------------------------------------------------------------


class RAGContextBuilder:
    """LLM 프롬프트용 RAG 컨텍스트를 구성하는 빌더.

    Args:
        search_engine: RAG 청크 검색에 사용할 SearchEngine 구현체.
                       None이면 RAG 청크 섹션을 생략한다.
    """

    def __init__(self, search_engine: Optional[SearchEngine] = None) -> None:
        self._search = search_engine

    # ------------------------------------------------------------------
    # 공개 인터페이스
    # ------------------------------------------------------------------

    def build_context(self, profile: dict, book: RecommendedBook) -> str:
        """LLM 프롬프트에 주입할 컨텍스트 문자열을 반환한다.

        구성 순서:
          1. 유저 정보 요약 (최대 100 tokens)
          2. 도서 핵심 정보 (최대 150 tokens)
          3. RAG 청크 (최대 250 tokens, search_engine이 None이면 생략)

        총 토큰 예산은 640 tokens 이하를 보장한다.

        Args:
            profile: 유저 프로파일 딕셔너리.
                     기대 키: subscription_months, completed_books_last_30d,
                              peak_reading_hour, next_billing_days,
                              avg_reading_speed_wpm
            book: 추천 도서 RecommendedBook 인스턴스.

        Returns:
            LLM 프롬프트 컨텍스트 문자열 (총 640 tokens 이하).
        """
        # 1. 유저 정보 요약
        user_summary_raw = self._build_user_summary(profile)
        user_summary = _truncate_to_token_budget(user_summary_raw, _BUDGET_USER_SUMMARY)

        # 2. 도서 핵심 정보
        book_info_raw = self._build_book_info(book)
        book_info = _truncate_to_token_budget(book_info_raw, _BUDGET_BOOK_INFO)

        # 3. RAG 청크 (search_engine이 없으면 건너뜀)
        rag_section = ""
        if self._search is not None:
            rag_section = self._build_rag_chunks(profile, book, _BUDGET_RAG_CHUNKS)

        # 4. 섹션 조립
        parts: list[str] = [
            f"[독자 정보]\n{user_summary}",
            f"[도서 정보]\n{book_info}",
        ]
        if rag_section:
            parts.append(f"[도서 컨텍스트]\n{rag_section}")

        context = "\n\n".join(parts)

        # 5. 총 토큰 예산 검증 (보수적 보장)
        context = _truncate_to_token_budget(context, _BUDGET_TOTAL)
        return context

    # ------------------------------------------------------------------
    # 비공개 헬퍼
    # ------------------------------------------------------------------

    def _build_user_summary(self, profile: dict) -> str:
        """유저 프로파일 딕셔너리에서 요약 문자열을 생성한다.

        포함 항목: 구독 기간, 완독 수, 독서 시간대, 잔여 결제일, 평균 속도.
        각 필드가 없을 때는 기본값을 사용한다.

        Args:
            profile: 유저 프로파일 딕셔너리.

        Returns:
            유저 요약 문자열.
        """
        subscription_months: int = int(profile.get("subscription_months", 0))
        completed_books: int = int(profile.get("completed_books_last_30d", 0))
        peak_hour: Optional[int] = profile.get("peak_reading_hour")
        next_billing_days: int = int(profile.get("next_billing_days", 0))
        avg_speed_wpm: float = float(profile.get("avg_reading_speed_wpm", 0.0))

        # 독서 시간대 레이블
        time_label = _reading_time_label(peak_hour)

        return (
            f"구독 {subscription_months}개월차, "
            f"최근 30일 완독 {completed_books}권, "
            f"주로 {time_label} 독서, "
            f"잔여 결제일 {next_billing_days}일, "
            f"평균 읽기 속도 {avg_speed_wpm:.0f} wpm"
        )

    def _build_book_info(self, book: RecommendedBook) -> str:
        """RecommendedBook에서 도서 핵심 정보 문자열을 생성한다."""
        genre_str = book.genre if book.genre else "미분류"
        return (
            f"제목: {book.title}, "
            f"저자: {book.author}, "
            f"장르: {genre_str}, "
            f"분량: {book.total_pages}쪽, "
            f"몰입도: {book.engagement_score:.1f}/10"
        )

    def _build_rag_chunks(
        self,
        profile: dict,
        book: RecommendedBook,
        budget_tokens: int,
    ) -> str:
        """RAG 청크를 검색하고 토큰 예산 이내의 텍스트를 반환한다.

        청크 수를 3→2→1 순으로 줄여가며 예산 이내에 맞춘다.
        모든 청크가 예산을 초과하면 단일 청크를 잘라서 반환한다.

        Args:
            profile: 유저 프로파일 (쿼리 임베딩 생성에 활용 가능, 현재는 미사용).
            book: 청크를 검색할 도서.
            budget_tokens: 허용 최대 토큰 수.

        Returns:
            토큰 예산 이내의 청크 텍스트.
        """
        assert self._search is not None  # 호출 전에 검사됨

        # 더미 임베딩으로 청크 검색 (실제 임베딩은 EmbeddingClient 담당)
        # PoC에서는 빈 벡터로 검색하고, 구현체가 적절히 처리한다.
        query_embedding: list[float] = []

        try:
            chunks = self._search.retrieve_chunks(
                book_id=book.book_id,
                query_embedding=query_embedding,
                top_k=3,
            )
        except Exception:
            # 청크 검색 실패 시 빈 문자열 반환 (RAG 없이 진행)
            return ""

        if not chunks:
            return ""

        # 청크 텍스트 추출 (dict에서 chunk_text 키 사용)
        chunk_texts: list[str] = []
        for chunk in chunks:
            if isinstance(chunk, dict):
                text = chunk.get("chunk_text", "")
            else:
                text = str(chunk)
            if text:
                chunk_texts.append(text)

        if not chunk_texts:
            return ""

        # 청크 수를 줄여가며 예산 이내를 맞춤 (3→2→1)
        for count in range(len(chunk_texts), 0, -1):
            candidate = "\n".join(chunk_texts[:count])
            if _estimate_tokens(candidate) <= budget_tokens:
                return candidate

        # 단일 청크도 예산 초과 → 잘라서 반환
        return _truncate_to_token_budget(chunk_texts[0], budget_tokens)


# ---------------------------------------------------------------------------
# 유틸리티 함수
# ---------------------------------------------------------------------------


def _reading_time_label(peak_hour: Optional[int]) -> str:
    """peak_reading_hour 값으로 사람이 읽기 좋은 시간대 레이블을 반환한다.

    Args:
        peak_hour: 0~23 범위의 시 단위 정수. None이면 '미확인'.

    Returns:
        독서 시간대 레이블 문자열.
    """
    if peak_hour is None:
        return "미확인 시간대"
    if peak_hour in range(5, 10):  # 5~9시
        return "아침 시간대"
    if peak_hour in range(12, 14):  # 12~13시
        return "점심 시간대"
    if peak_hour in range(17, 22):  # 17~21시
        return "저녁/출퇴근 시간대"
    if peak_hour in range(22, 25) or peak_hour in range(0, 3):  # 22~02시
        return "심야 시간대"
    return "낮 시간대"
