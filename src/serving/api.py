"""Serving_API: FastAPI 기반 추천 서빙 레이어.

Requirements: 8.1, 8.2, 8.3, 9.1, 9.2, 9.3, 10.2

엔드포인트
----------
GET /v1/recommendations/{user_id}?top_k=10
    - Redis 캐시 히트: RecommendationResponse 즉시 반환 (P99 < 10ms 목표)
    - 캐시 미스 또는 CacheStoreError: FallbackHandler.handle() 위임
    - source 필드: "cache" | "fallback_prev" | "fallback_popular"

GET /v1/health
    - 서비스 헬스체크 (readinessProbe / livenessProbe용)

GET /metrics
    - Prometheus 스크레이프 엔드포인트
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from src.cache.store import CacheStore
from src.errors import CacheStoreError
from src.models import RecommendedBook, RecommendationResponse
from src.monitoring.metrics import BookFlowMetrics, create_metrics, METRICS
from src.serving.fallback import FallbackHandler, FallbackReason

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 응답 직렬화 헬퍼
# ---------------------------------------------------------------------------


def _response_to_dict(response: RecommendationResponse) -> dict[str, Any]:
    """RecommendationResponse 데이터클래스를 JSON 직렬화 가능한 딕셔너리로 변환한다."""
    return {
        "user_id": response.user_id,
        "risk_level": response.risk_level,
        "books": [
            {
                "book_id": b.book_id,
                "title": b.title,
                "author": b.author,
                "estimated_reading_hours": b.estimated_reading_hours,
                "engagement_score": b.engagement_score,
                "recommendation_rank": b.recommendation_rank,
                "total_pages": b.total_pages,
                "genre": b.genre,
            }
            for b in response.books
        ],
        "reasons": response.reasons,
        "strategy": response.strategy,
        "source": response.source,
        "served_at": response.served_at.isoformat(),
        "is_fallback": response.is_fallback,
    }


# ---------------------------------------------------------------------------
# 앱 팩토리
# ---------------------------------------------------------------------------


def create_app(
    cache_store: CacheStore,
    fallback_handler: FallbackHandler,
    metrics: Optional[BookFlowMetrics] = None,
) -> FastAPI:
    """FastAPI 앱 인스턴스를 생성하여 반환한다.

    테스트 가능성을 위해 의존성을 외부에서 주입받는 팩토리 패턴을 사용한다.

    Parameters
    ----------
    cache_store:
        추천 결과를 조회할 CacheStore 인스턴스.
    fallback_handler:
        캐시 미스 또는 장애 시 대체 추천을 제공하는 FallbackHandler 인스턴스.
    metrics:
        Prometheus 메트릭 컨테이너. None이면 전역 METRICS 싱글턴을 사용한다.
        테스트에서는 격리된 메트릭 인스턴스를 주입하여 충돌을 방지할 수 있다.

    Returns
    -------
    FastAPI
        엔드포인트가 등록된 FastAPI 앱.
    """
    _metrics = metrics if metrics is not None else METRICS

    app = FastAPI(
        title="Book-Flow Serving API",
        description="Churn 방어 추천 엔진 서빙 레이어",
        version="1.0.0",
    )

    # ----------------------------------------------------------------
    # 레이턴시 히스토그램 미들웨어 (Requirements: 10.2)
    # ----------------------------------------------------------------

    @app.middleware("http")
    async def record_latency(request: Request, call_next):  # type: ignore[return]
        """모든 HTTP 요청의 레이턴시를 Prometheus 히스토그램에 기록한다."""
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start

        _metrics.serving_latency_seconds.labels(
            path=request.url.path,
            method=request.method,
            status_code=str(response.status_code),
        ).observe(elapsed)

        return response

    # ----------------------------------------------------------------
    # 의존성 주입 헬퍼
    # ----------------------------------------------------------------

    def _get_cache_store() -> CacheStore:
        return cache_store

    def _get_fallback_handler() -> FallbackHandler:
        return fallback_handler

    # ----------------------------------------------------------------
    # GET /v1/recommendations/{user_id}
    # ----------------------------------------------------------------

    @app.get("/v1/recommendations/{user_id}")
    def get_recommendations(
        user_id: str,
        top_k: int = Query(default=10, ge=1, le=100, description="반환할 추천 도서 수"),
        store: CacheStore = Depends(_get_cache_store),
        fallback: FallbackHandler = Depends(_get_fallback_handler),
    ) -> JSONResponse:
        """유저 맞춤 추천 도서 목록을 반환한다.

        캐시 히트 시 P99 < 10ms를 목표로 즉시 응답한다.
        캐시 미스 또는 Redis 오류 발생 시 FallbackHandler에 위임한다.

        Parameters
        ----------
        user_id:
            추천 결과를 요청하는 유저 ID.
        top_k:
            반환할 최대 도서 수 (기본값: 10, 최소: 1, 최대: 100).
        """
        # ── 캐시 조회 ────────────────────────────────────────────────
        cached = None
        use_fallback = False
        fallback_reason = FallbackReason.CACHE_MISS

        try:
            cached = store.get(user_id)
        except CacheStoreError as exc:
            logger.warning(
                "CacheStoreError for user_id=%s, delegating to FallbackHandler: %s",
                user_id,
                exc,
            )
            use_fallback = True
            fallback_reason = FallbackReason.INFRA_FAILURE
        except Exception as exc:  # noqa: BLE001
            logger.warning("Unexpected cache error for user_id=%s: %s", user_id, exc)
            use_fallback = True
            fallback_reason = FallbackReason.INFRA_FAILURE

        # ── 캐시 미스 ────────────────────────────────────────────────
        if cached is None and not use_fallback:
            logger.info(
                "Cache miss for user_id=%s, delegating to FallbackHandler", user_id
            )
            use_fallback = True
            fallback_reason = FallbackReason.CACHE_MISS

        # ── Fallback 위임 ─────────────────────────────────────────────
        if use_fallback:
            response = fallback.handle(user_id, fallback_reason)
            # top_k 적용
            response.books = response.books[:top_k]
            return JSONResponse(content=_response_to_dict(response))

        # ── 캐시 히트 응답 (캐시 히트 카운터 증가) ───────────────────
        assert cached is not None
        _metrics.recommendation_cache_hit_total.inc()

        books: list[RecommendedBook] = cached.result.books[:top_k]

        response = RecommendationResponse(
            user_id=user_id,
            risk_level=cached.result.risk_level.value,
            books=books,
            reasons=cached.reasons,
            strategy=cached.result.strategy,
            source="cache",
            served_at=datetime.now(tz=timezone.utc),
            is_fallback=False,
        )

        logger.debug(
            "Cache hit for user_id=%s, returning %d books (top_k=%d)",
            user_id,
            len(books),
            top_k,
        )

        return JSONResponse(content=_response_to_dict(response))

    # ----------------------------------------------------------------
    # GET /v1/health
    # ----------------------------------------------------------------

    @app.get("/v1/health")
    def health_check() -> JSONResponse:
        """서비스 헬스체크 엔드포인트.

        Kubernetes readinessProbe / livenessProbe에서 사용한다.
        항상 200 OK를 반환하며, 서비스가 정상 동작 중임을 나타낸다.
        """
        return JSONResponse(
            content={
                "status": "ok",
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            }
        )

    # ----------------------------------------------------------------
    # GET /metrics — Prometheus 스크레이프 엔드포인트 (Requirements: 10.2)
    # ----------------------------------------------------------------

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        """Prometheus 스크레이프용 메트릭 엔드포인트.

        prometheus_client.generate_latest()를 사용하여 현재 등록된
        모든 메트릭을 text/plain; version=0.0.4 포맷으로 반환한다.
        """
        data = generate_latest(_metrics.registry)
        return Response(content=data, media_type=CONTENT_TYPE_LATEST)

    return app
