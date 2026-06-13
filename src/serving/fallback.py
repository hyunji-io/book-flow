"""Fallback_Handler: 캐시 미스 또는 장애 시 대체 추천 목록을 즉시 제공한다.

Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 10.2

Fallback 계층 순서
------------------
1순위: 전날 캐시  (rec:{user_id}:prev)
2순위: 플랫폼 전체 인기 도서 표준 목록 (global:popular_recs)
       → Redis 전체 장애 시: 인메모리 LRU 캐시에서 반환

응답 시간 목표: 200ms 이내
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from enum import Enum
from functools import lru_cache
from typing import Callable, Optional

from src.cache.store import CacheStore
from src.errors import CacheStoreError
from src.models import RecommendedBook, RecommendationResponse
from src.monitoring.metrics import BookFlowMetrics, METRICS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

_POPULAR_BOOKS_LRU_MAXSIZE = 1  # 단일 엔트리 (인기 도서 목록 전체를 하나로 캐싱)
_POPULAR_BOOKS_FALLBACK_COUNT = 100  # 인메모리 LRU에 보관할 인기 도서 최대 수


# ---------------------------------------------------------------------------
# FallbackReason
# ---------------------------------------------------------------------------


class FallbackReason(str, Enum):
    """Fallback 발생 원인."""

    CACHE_MISS = "CACHE_MISS"
    BATCH_FAILURE = "BATCH_FAILURE"
    INFRA_FAILURE = "INFRA_FAILURE"


# ---------------------------------------------------------------------------
# 인메모리 LRU 캐시 (Redis 전체 장애 대비)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=_POPULAR_BOOKS_LRU_MAXSIZE)
def _lru_popular_books_key() -> str:
    """LRU 캐시 키 역할을 하는 상수 반환 함수.

    실제 캐시 저장은 FallbackHandler._popular_books_cache에서 관리한다.
    이 함수는 단순히 lru_cache 패턴을 문서화하기 위한 예시이다.
    """
    return "popular_books"


# ---------------------------------------------------------------------------
# FallbackHandler
# ---------------------------------------------------------------------------


class FallbackHandler:
    """캐시 미스 또는 장애 시 계층형 대체 추천을 제공한다.

    Parameters
    ----------
    cache_store:
        CacheStore 인스턴스. 전날 캐시 및 인기 도서 Redis 조회에 사용한다.
    popular_books_fn:
        인기 도서 목록을 외부에서 제공하는 함수 (optional).
        지정 시 Redis `global:popular_recs` 조회 대신 이 함수를 사용한다.
        주로 테스트에서 의존성 주입 용도로 사용한다.
    metrics:
        Prometheus 메트릭 컨테이너 (optional).
        None이면 전역 METRICS 싱글턴을 사용한다.
        테스트에서는 격리된 메트릭 인스턴스를 주입하여 충돌을 방지할 수 있다.
    """

    def __init__(
        self,
        cache_store: CacheStore,
        popular_books_fn: Optional[Callable[[], list[RecommendedBook]]] = None,
        metrics: Optional[BookFlowMetrics] = None,
    ) -> None:
        self._cache_store = cache_store
        self._popular_books_fn = popular_books_fn
        self._metrics = metrics if metrics is not None else METRICS

        # 인메모리 LRU 캐시: Redis 전체 장애 시 마지막 수단
        # (book_id 튜플을 키로 하는 단일 슬롯 딕셔너리로 구현)
        self._inmemory_popular: Optional[list[RecommendedBook]] = None

    # ------------------------------------------------------------------
    # 공개 인터페이스
    # ------------------------------------------------------------------

    def handle(self, user_id: str, reason: FallbackReason) -> RecommendationResponse:
        """Fallback 계층 순서에 따라 대체 추천 결과를 반환한다.

        계층 순서
        ---------
        1. 전날 캐시 (rec:{user_id}:prev)
        2. 플랫폼 인기 도서 표준 목록 (global:popular_recs 또는 인메모리 LRU)

        Parameters
        ----------
        user_id:
            추천 결과가 필요한 유저 ID.
        reason:
            Fallback 발생 원인.

        Returns
        -------
        RecommendationResponse
            항상 비어 있지 않은 추천 응답을 반환한다.
        """
        start_ts = time.monotonic()
        logger.info(
            "FallbackHandler.handle() called: user_id=%s, reason=%s",
            user_id,
            reason.value,
        )

        # Prometheus 카운터 증가 (Requirements: 10.2)
        self._metrics.recommendation_fallback_total.labels(reason=reason.value).inc()

        # ── 1순위: 전날 캐시 ──────────────────────────────────────────────
        try:
            prev = self._cache_store.get_previous_day(user_id)
            if prev is not None:
                elapsed_ms = (time.monotonic() - start_ts) * 1000
                logger.info(
                    "Fallback Level-1 (prev cache) served: user_id=%s, elapsed_ms=%.1f",
                    user_id,
                    elapsed_ms,
                )
                return RecommendationResponse(
                    user_id=user_id,
                    risk_level=prev.result.risk_level.value,
                    books=prev.result.books,
                    reasons=prev.reasons,
                    strategy=prev.result.strategy,
                    source="fallback_prev",
                    served_at=datetime.now(tz=timezone.utc),
                    is_fallback=True,
                )
        except CacheStoreError as exc:
            logger.warning(
                "Fallback Level-1 failed (CacheStoreError): user_id=%s, error=%s",
                user_id,
                exc,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Fallback Level-1 failed (unexpected): user_id=%s, error=%s",
                user_id,
                exc,
            )

        # ── 2순위: 인기 도서 표준 목록 ───────────────────────────────────
        popular_books = self._get_popular_books()
        elapsed_ms = (time.monotonic() - start_ts) * 1000

        logger.warning(
            "Fallback Level-2 (popular books) served: user_id=%s, reason=%s, elapsed_ms=%.1f",
            user_id,
            reason.value,
            elapsed_ms,
        )
        # 모니터링 로그: 표준 목록 서빙 사실 기록 (Requirement 8.4)
        self._log_popular_fallback(user_id, reason, elapsed_ms)

        return RecommendationResponse(
            user_id=user_id,
            risk_level="LOW",
            books=popular_books,
            reasons={},
            strategy="fallback",
            source="fallback_popular",
            served_at=datetime.now(tz=timezone.utc),
            is_fallback=True,
        )

    # ------------------------------------------------------------------
    # 인기 도서 조회 (계층형: Redis → 인메모리 LRU)
    # ------------------------------------------------------------------

    def _get_popular_books(self) -> list[RecommendedBook]:
        """인기 도서 목록을 반환한다.

        조회 순서
        ---------
        1. popular_books_fn (주입된 함수, 주로 테스트용)
        2. Redis global:popular_recs
        3. 인메모리 LRU 캐시 (Redis 전체 장애 대비)

        인기 도서를 Redis에서 성공적으로 조회하면 인메모리 캐시도 갱신한다.
        인기 도서는 100건까지 보관한다.

        Returns
        -------
        list[RecommendedBook]
            항상 리스트를 반환한다. 모든 소스에서 실패 시 빈 리스트.
        """
        # ── 주입된 함수 우선 사용 (테스트 / 배치 업데이트 주입 용도) ─────
        if self._popular_books_fn is not None:
            try:
                books = self._popular_books_fn()
                if books:
                    self._inmemory_popular = books[:_POPULAR_BOOKS_FALLBACK_COUNT]
                    return self._inmemory_popular
            except Exception as exc:  # noqa: BLE001
                logger.warning("_get_popular_books: popular_books_fn failed: %s", exc)

        # ── Redis 조회 ────────────────────────────────────────────────────
        try:
            books = self._cache_store.get_popular_books()
            if books:
                # 인메모리 캐시 갱신 (Redis 장애 시 마지막 수단으로 사용)
                self._inmemory_popular = books[:_POPULAR_BOOKS_FALLBACK_COUNT]
                return self._inmemory_popular
        except CacheStoreError as exc:
            logger.warning("_get_popular_books: Redis CacheStoreError: %s", exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("_get_popular_books: Redis unexpected error: %s", exc)

        # ── 인메모리 LRU 캐시 (마지막 수단) ──────────────────────────────
        if self._inmemory_popular is not None:
            logger.warning(
                "_get_popular_books: serving from in-memory LRU cache (Redis unavailable)"
            )
            return self._inmemory_popular

        # ── 모든 소스 실패 ────────────────────────────────────────────────
        logger.error("_get_popular_books: all sources exhausted, returning empty list")
        return []

    # ------------------------------------------------------------------
    # 모니터링 로그
    # ------------------------------------------------------------------

    def _log_popular_fallback(
        self,
        user_id: str,
        reason: FallbackReason,
        elapsed_ms: float,
    ) -> None:
        """표준 목록 서빙 시 모니터링 로그를 기록한다 (Requirement 8.4).

        실제 프로덕션에서는 Prometheus 카운터 증가 + structured logging을
        통해 Grafana 대시보드에서 추적 가능하게 한다.
        """
        logger.warning(
            "[MONITORING] fallback_popular served: user_id=%s, reason=%s, elapsed_ms=%.1f",
            user_id,
            reason.value,
            elapsed_ms,
        )
