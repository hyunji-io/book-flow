"""RecommendationEngine: 위험 등급별 도서 추천 엔진.

3단계 파이프라인:
  1. Search_Engine 하이브리드 검색 (50권 후보)
  2. 리랭킹 (상위 20권)
  3. MMR 다양성 보정 (최종 10권)

콜드 스타트 조건: read_books_total < 3
ES 검색 실패/빈 결과 시 Fallback_Handler 위임

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 6.1, 6.2, 6.3, 6.4
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from src.errors import RecommendationError
from src.models import (
    RecommendationResult,
    RecommendedBook,
    RiskAssessment,
    RiskLevel,
)
from src.recommendation.diversity import apply_diversity_filter
from src.recommendation.reranking import (
    HIGH_RISK_WEIGHTS,
    LOW_RISK_WEIGHTS,
    WORDS_PER_PAGE,
    rerank_score,
)
from src.search.base import BookSearchQuery, SearchEngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

SEARCH_CANDIDATE_SIZE: int = 50  # 1단계: ES 검색 후보 수
RERANK_TOP_K: int = 20  # 2단계: 리랭킹 후 상위 선택 수
FINAL_TOP_K: int = 10  # 3단계: MMR 다양성 적용 후 최종 수
COLD_START_THRESHOLD: int = 3  # 콜드 스타트 경계값 (read_books_total < 3)
READABLE_PAGES_MARGIN: float = 1.2  # HIGH 유저 완독 가능 분량 여유 계수


# ---------------------------------------------------------------------------
# RecommendationEngine
# ---------------------------------------------------------------------------


class RecommendationEngine:
    """위험 등급과 독서 이력을 바탕으로 도서 추천 목록을 생성한다.

    의존성 주입(DI) 방식으로 외부 컴포넌트를 주입받으며,
    비즈니스 로직은 추상 인터페이스에만 의존한다.

    Args:
        search_engine: SearchEngine ABC 구현체 (ES 하이브리드 검색).
        fallback_handler: 추천 실패 시 위임 대상. `handle(user_id, reason)` 메서드를
            가진 객체 또는 `handle` attribute를 가진 객체.
        profile_fetcher: user_id를 받아 유저 프로파일 dict를 반환하는 callable.
            반환 dict 예시:
              {
                "avg_reading_speed_wpm": float,
                "peak_session_minutes": float,
                "next_billing_days": int | float,
                "preferred_genres": list[str],
                "preferred_authors": list[str],
                "recent_books_read": list[str],
                "read_books_total": int,          # 완독+50% 이상 열람 도서 수
                "interest_genres": list[str],     # 콜드 스타트용 관심 장르
                "risk_level": str,                # "HIGH" | "LOW"
              }
        embedding_client: EmbeddingClient 구현체 (선택). 제공 시 유저 쿼리 임베딩 생성.
    """

    def __init__(
        self,
        search_engine: SearchEngine,
        fallback_handler: Any,
        profile_fetcher: Callable[[str], dict],
        embedding_client: Optional[Any] = None,
    ) -> None:
        self._search_engine = search_engine
        self._fallback_handler = fallback_handler
        self._profile_fetcher = profile_fetcher
        self._embedding_client = embedding_client

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: str,
        risk_assessment: RiskAssessment,
    ) -> RecommendationResult:
        """추천 결과를 생성한다.

        Args:
            user_id: 추천 대상 유저 ID.
            risk_assessment: Risk_Classifier가 판정한 위험 등급 결과.

        Returns:
            RecommendationResult — strategy, books, risk_level 포함.
            실패 시 Fallback_Handler 결과를 RecommendationResult로 감싸서 반환.
        """
        try:
            profile = self._profile_fetcher(user_id)

            # 콜드 스타트 우선 확인 (Req 6.1, 6.3)
            if self._is_cold_start(user_id, profile):
                books = self._recommend_cold_start(user_id, profile)
                strategy = "cold_start"
            elif risk_assessment.risk_level == RiskLevel.HIGH:
                books = self._recommend_high_risk(user_id, profile)
                strategy = "high_risk"
            else:
                books = self._recommend_low_risk(user_id, profile)
                strategy = "low_risk"

            if not books:
                logger.warning(
                    "추천 결과 없음 — Fallback 위임: user_id=%s strategy=%s",
                    user_id,
                    strategy,
                )
                return self._delegate_fallback(user_id, risk_assessment)

            return RecommendationResult(
                user_id=user_id,
                risk_level=risk_assessment.risk_level,
                strategy=strategy,
                books=books,
                generated_at=datetime.now(tz=timezone.utc),
            )

        except RecommendationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "RecommendationEngine 오류 — Fallback 위임: user_id=%s error=%r",
                user_id,
                exc,
            )
            return self._delegate_fallback(user_id, risk_assessment)

    # ------------------------------------------------------------------
    # Cold start check (Req 6.1, 6.3)
    # ------------------------------------------------------------------

    def _is_cold_start(self, user_id: str, profile: Optional[dict] = None) -> bool:
        """콜드 스타트 여부를 판정한다.

        완독 또는 50% 이상 열람 도서 수(read_books_total)가 COLD_START_THRESHOLD(3) 미만이면
        콜드 스타트로 판정한다.

        Args:
            user_id: 유저 ID.
            profile: 이미 조회된 프로파일. None이면 내부적으로 조회한다.

        Returns:
            True if cold start, False otherwise.
        """
        if profile is None:
            profile = self._profile_fetcher(user_id)
        read_books_total: int = int(profile.get("read_books_total", 0))
        return read_books_total < COLD_START_THRESHOLD

    # ------------------------------------------------------------------
    # HIGH 위험 유저 추천 (Req 3.1, 3.2)
    # ------------------------------------------------------------------

    def _recommend_high_risk(
        self,
        user_id: str,
        profile: dict,
    ) -> list[RecommendedBook]:
        """HIGH 위험 유저용 추천.

        완독 가능 분량 계산 후 후보 도서 필터 → 리랭킹 → MMR 다양성 보정.

        readable_pages 계산:
            avg_reading_speed_wpm / WORDS_PER_PAGE × peak_session_minutes × next_billing_days

        후보 필터:
            total_pages ≤ readable_pages × 1.2 (20% 여유)

        Args:
            user_id: 유저 ID.
            profile: 유저 프로파일 dict.

        Returns:
            최종 추천 도서 목록 (최대 FINAL_TOP_K권).
        """
        avg_speed_wpm: float = float(profile.get("avg_reading_speed_wpm", 0))
        peak_session_min: float = float(profile.get("peak_session_minutes", 30))
        next_billing_days: float = float(profile.get("next_billing_days", 30))

        # readable_pages 계산 (Req 3.1)
        readable_pages: float = 0.0
        if avg_speed_wpm > 0 and peak_session_min > 0 and next_billing_days > 0:
            readable_pages = (
                (avg_speed_wpm / WORDS_PER_PAGE) * peak_session_min * next_billing_days
            )

        # 최대 열람 가능 시간 기준 ES 검색
        max_reading_hours: Optional[float] = None
        if readable_pages > 0:
            # 페이지 수 → 시간: (pages × WORDS_PER_PAGE) / (avg_speed_wpm × 60)
            max_reading_hours = (
                readable_pages
                * READABLE_PAGES_MARGIN
                * WORDS_PER_PAGE
                / (avg_speed_wpm * 60)
                if avg_speed_wpm > 0
                else None
            )

        # 유저 임베딩 쿼리 생성 (EmbeddingClient가 있는 경우)
        vector_embedding = self._build_query_embedding(profile)

        query = BookSearchQuery(
            text_query=self._build_text_query(profile),
            vector_embedding=vector_embedding,
            genre_filter=profile.get("preferred_genres") or None,
            max_reading_hours=max_reading_hours,
            engagement_score_min=5.0,  # HIGH 유저: 몰입도 5.0 이상 필터
            top_k=SEARCH_CANDIDATE_SIZE,
        )

        candidates = self._execute_search(query)
        if not candidates:
            return []

        # readable_pages 기준으로 후보 필터링 (Req 3.1)
        if readable_pages > 0:
            max_pages = readable_pages * READABLE_PAGES_MARGIN
            candidates = [b for b in candidates if b.total_pages <= max_pages]

        if not candidates:
            return []

        return self._rerank_and_diversify(
            candidates, profile, weights=HIGH_RISK_WEIGHTS
        )

    # ------------------------------------------------------------------
    # LOW 위험 유저 추천 (Req 3.3)
    # ------------------------------------------------------------------

    def _recommend_low_risk(
        self,
        user_id: str,
        profile: dict,
    ) -> list[RecommendedBook]:
        """LOW 위험 유저용 탐색적 추천.

        선호 장르, 선호 작가, 독서 이력 기반으로 탐색적 도서를 추천한다.

        Args:
            user_id: 유저 ID.
            profile: 유저 프로파일 dict.

        Returns:
            최종 추천 도서 목록 (최대 FINAL_TOP_K권).
        """
        vector_embedding = self._build_query_embedding(profile)

        query = BookSearchQuery(
            text_query=self._build_text_query(profile),
            vector_embedding=vector_embedding,
            genre_filter=profile.get("preferred_genres") or None,
            max_reading_hours=None,
            engagement_score_min=None,
            top_k=SEARCH_CANDIDATE_SIZE,
        )

        candidates = self._execute_search(query)
        if not candidates:
            return []

        return self._rerank_and_diversify(candidates, profile, weights=LOW_RISK_WEIGHTS)

    # ------------------------------------------------------------------
    # 콜드 스타트 추천 (Req 6.1, 6.2, 6.4)
    # ------------------------------------------------------------------

    def _recommend_cold_start(
        self,
        user_id: str,
        profile: dict,
    ) -> list[RecommendedBook]:
        """콜드 스타트 유저용 추천.

        관심 장르 + 플랫폼 완독률 상위 도서 조합으로 추천.
        관심 장르 정보가 없으면 인기 도서만으로 구성 (Req 6.4).

        Args:
            user_id: 유저 ID.
            profile: 유저 프로파일 dict.

        Returns:
            최종 추천 도서 목록 (최대 FINAL_TOP_K권).
        """
        interest_genres: list[str] = (
            profile.get("interest_genres") or profile.get("preferred_genres") or []
        )

        # 콜드 스타트: 장르 필터 (없으면 None → 인기 도서 전체)
        query = BookSearchQuery(
            text_query=None,
            vector_embedding=None,
            genre_filter=interest_genres if interest_genres else None,
            max_reading_hours=None,
            engagement_score_min=7.0,  # 콜드 스타트: 완독률 높은 도서 우선
            top_k=SEARCH_CANDIDATE_SIZE,
        )

        candidates = self._execute_search(query)
        if not candidates:
            return []

        # 콜드 스타트는 몰입도/완독률 내림차순 정렬 후 MMR 다양성만 적용
        sorted_candidates = sorted(
            candidates,
            key=lambda b: b.engagement_score,
            reverse=True,
        )
        return apply_diversity_filter(sorted_candidates, max_results=FINAL_TOP_K)

    # ------------------------------------------------------------------
    # 공통 파이프라인 헬퍼
    # ------------------------------------------------------------------

    def _execute_search(self, query: BookSearchQuery) -> list[RecommendedBook]:
        """SearchEngine.hybrid_search를 실행하고 결과를 반환한다.

        검색 예외 발생 시 빈 리스트를 반환 (Req 3.5).

        Args:
            query: 검색 쿼리.

        Returns:
            검색 결과 도서 목록. 실패 시 빈 리스트.
        """
        try:
            return self._search_engine.hybrid_search(query)
        except Exception as exc:  # noqa: BLE001
            logger.error("SearchEngine 검색 실패: %r", exc)
            return []

    def _rerank_and_diversify(
        self,
        candidates: list[RecommendedBook],
        profile: dict,
        weights,
    ) -> list[RecommendedBook]:
        """리랭킹 → 상위 RERANK_TOP_K → MMR 다양성 보정 파이프라인.

        Args:
            candidates: ES 검색 결과 후보 도서 목록.
            profile: 유저 프로파일 dict.
            weights: RerankingWeights (HIGH_RISK_WEIGHTS 또는 LOW_RISK_WEIGHTS).

        Returns:
            최종 추천 도서 목록 (최대 FINAL_TOP_K권).
        """
        # 2단계: 리랭킹
        scored = sorted(
            candidates,
            key=lambda b: rerank_score(b, profile, weights),
            reverse=True,
        )
        top_candidates = scored[:RERANK_TOP_K]

        # 3단계: MMR 다양성 보정
        return apply_diversity_filter(top_candidates, max_results=FINAL_TOP_K)

    def _build_text_query(self, profile: dict) -> Optional[str]:
        """유저 프로파일에서 텍스트 검색 쿼리를 생성한다."""
        parts: list[str] = []

        preferred_genres: list[str] = profile.get("preferred_genres") or []
        if preferred_genres:
            parts.append(" ".join(preferred_genres))

        preferred_authors: list[str] = profile.get("preferred_authors") or []
        if preferred_authors:
            parts.append(" ".join(preferred_authors[:3]))

        return " ".join(parts) if parts else None

    def _build_query_embedding(self, profile: dict) -> Optional[list[float]]:
        """EmbeddingClient가 있는 경우 유저 쿼리 임베딩을 생성한다."""
        if self._embedding_client is None:
            return None

        try:
            from src.search.embedding import build_user_query_text

            query_text = build_user_query_text(profile)
            return self._embedding_client.embed(query_text)
        except Exception as exc:  # noqa: BLE001
            logger.warning("유저 쿼리 임베딩 생성 실패 (무시됨): %r", exc)
            return None

    def _delegate_fallback(
        self,
        user_id: str,
        risk_assessment: RiskAssessment,
    ) -> RecommendationResult:
        """Fallback_Handler에 위임하여 RecommendationResult를 반환한다.

        Fallback_Handler가 RecommendationResponse를 반환하는 경우
        RecommendationResult로 변환하여 반환한다.

        Args:
            user_id: 유저 ID.
            risk_assessment: 위험 등급 판정 결과.

        Returns:
            fallback strategy의 RecommendationResult.

        Raises:
            RecommendationError: Fallback도 실패한 경우.
        """
        try:
            result = self._fallback_handler.handle(user_id, "RECOMMENDATION_FAILURE")

            # FallbackHandler가 RecommendationResponse를 반환하는 경우 변환
            if hasattr(result, "books") and hasattr(result, "strategy"):
                # RecommendationResult-like 객체인 경우 그대로 사용
                if isinstance(result, RecommendationResult):
                    return result
                # RecommendationResponse인 경우 변환
                return RecommendationResult(
                    user_id=user_id,
                    risk_level=risk_assessment.risk_level,
                    strategy="fallback",
                    books=result.books if result.books else [],
                    generated_at=datetime.now(tz=timezone.utc),
                )

            # callable fallback_handler인 경우
            return RecommendationResult(
                user_id=user_id,
                risk_level=risk_assessment.risk_level,
                strategy="fallback",
                books=[],
                generated_at=datetime.now(tz=timezone.utc),
            )

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Fallback_Handler도 실패: user_id=%s error=%r",
                user_id,
                exc,
            )
            raise RecommendationError(
                f"추천 생성 실패 및 Fallback 위임 실패: user_id={user_id}",
                cause=exc,
            ) from exc
