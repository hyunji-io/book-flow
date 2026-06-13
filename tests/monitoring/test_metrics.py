"""Prometheus 메트릭 수집 단위 테스트.

각 테스트는 격리된 CollectorRegistry를 사용하여 메트릭 충돌을 방지한다.

Requirements: 10.2
"""

from __future__ import annotations

from datetime import datetime, timezone

import fakeredis
import pytest
from httpx import ASGITransport, AsyncClient
from prometheus_client import CollectorRegistry, generate_latest

from src.cache.store import CacheStore
from src.errors import CacheStoreError
from src.models import (
    CachedRecommendation,
    RecommendedBook,
    RecommendationResult,
    RiskLevel,
)
from src.monitoring.metrics import BookFlowMetrics, create_metrics
from src.serving.api import create_app
from src.serving.fallback import FallbackHandler, FallbackReason


# ---------------------------------------------------------------------------
# 헬퍼 함수
# ---------------------------------------------------------------------------


def _isolated_metrics() -> BookFlowMetrics:
    """테스트 격리를 위한 새 CollectorRegistry를 가진 메트릭 인스턴스를 반환한다."""
    registry = CollectorRegistry()
    return create_metrics(registry=registry)


def _make_book(rank: int = 1) -> RecommendedBook:
    return RecommendedBook(
        book_id=f"book_{rank:03d}",
        title=f"책 제목 {rank}",
        author=f"작가 {rank}",
        estimated_reading_hours=3.0,
        engagement_score=round(0.9 - rank * 0.01, 4),
        recommendation_rank=rank,
        total_pages=200,
        genre="소설",
    )


def _make_cached_rec(user_id: str = "user_01") -> CachedRecommendation:
    now = datetime(2024, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    books = [_make_book(i) for i in range(1, 11)]
    result = RecommendationResult(
        user_id=user_id,
        risk_level=RiskLevel.HIGH,
        strategy="high_risk",
        books=books,
        generated_at=now,
    )
    return CachedRecommendation(
        user_id=user_id,
        result=result,
        reasons={f"book_{i:03d}": f"이유 {i}" for i in range(1, 11)},
        ab_group="exaone",
        cached_at=now,
        expires_at=now,
    )


def _make_popular_books(count: int = 5) -> list[RecommendedBook]:
    return [_make_book(i) for i in range(1, count + 1)]


def _counter_value(metrics: BookFlowMetrics, name: str) -> float:
    """CollectorRegistry에서 카운터 값을 추출한다.

    name은 prometheus 출력에서 사용되는 실제 메트릭 이름이다.
    (예: "recommendation_cache_hit_total", "batch_completion_success_total")
    """
    data = generate_latest(metrics.registry).decode("utf-8")
    for line in data.splitlines():
        # 레이블 없는 카운터: "metric_name value"
        if line.startswith(f"{name} ") and not line.startswith("#"):
            parts = line.rsplit(" ", 1)
            try:
                return float(parts[-1])
            except ValueError:
                continue
    return 0.0


def _counter_value_for_label(
    metrics: BookFlowMetrics, name: str, label_value: str
) -> float:
    """CollectorRegistry에서 특정 레이블 값을 가진 카운터 값을 추출한다.

    name은 prometheus 출력에서 사용되는 실제 메트릭 이름이다.
    (예: "recommendation_fallback_total")
    """
    data = generate_latest(metrics.registry).decode("utf-8")
    for line in data.splitlines():
        if line.startswith(name) and label_value in line and not line.startswith("#"):
            parts = line.rsplit(" ", 1)
            try:
                return float(parts[-1])
            except ValueError:
                continue
    return 0.0


# ---------------------------------------------------------------------------
# 메트릭 생성 및 구조 테스트
# ---------------------------------------------------------------------------


class TestMetricsCreation:
    def test_create_metrics_returns_bookflow_metrics(self) -> None:
        """create_metrics()가 BookFlowMetrics 인스턴스를 반환한다."""
        metrics = _isolated_metrics()
        assert isinstance(metrics, BookFlowMetrics)

    def test_all_five_metrics_are_defined(self) -> None:
        """5개 메트릭이 모두 정의되어 있다."""
        metrics = _isolated_metrics()
        assert metrics.recommendation_cache_hit_total is not None
        assert metrics.recommendation_fallback_total is not None
        assert metrics.serving_latency_seconds is not None
        assert metrics.batch_completion_success is not None
        assert metrics.batch_sla_violation_total is not None

    def test_registry_is_stored(self) -> None:
        """registry 필드가 올바르게 저장된다."""
        registry = CollectorRegistry()
        metrics = create_metrics(registry=registry)
        assert metrics.registry is registry

    def test_metrics_appear_in_registry_output(self) -> None:
        """모든 메트릭 이름이 generate_latest() 출력에 포함된다."""
        metrics = _isolated_metrics()
        output = generate_latest(metrics.registry).decode("utf-8")
        assert "recommendation_cache_hit_total" in output
        assert "recommendation_fallback_total" in output
        assert "serving_latency_seconds" in output
        assert "batch_completion_success" in output
        assert "batch_sla_violation_total" in output

    def test_isolated_registries_do_not_conflict(self) -> None:
        """격리된 레지스트리로 생성된 메트릭들이 서로 충돌하지 않는다."""
        m1 = _isolated_metrics()
        m2 = _isolated_metrics()
        m1.recommendation_cache_hit_total.inc()
        # m2의 카운터는 0을 유지해야 함
        output2 = generate_latest(m2.registry).decode("utf-8")
        for line in output2.splitlines():
            if line.startswith("recommendation_cache_hit_total "):
                assert float(line.split()[-1]) == 0.0
                return


# ---------------------------------------------------------------------------
# recommendation_cache_hit_total 카운터 테스트
# ---------------------------------------------------------------------------


class TestCacheHitCounter:
    def test_cache_hit_increments_counter(self) -> None:
        """캐시 히트 시 recommendation_cache_hit_total이 1 증가한다."""
        metrics = _isolated_metrics()
        initial = _counter_value(metrics, "recommendation_cache_hit_total")

        metrics.recommendation_cache_hit_total.inc()

        assert (
            _counter_value(metrics, "recommendation_cache_hit_total") == initial + 1.0
        )

    def test_cache_hit_counter_increments_multiple_times(self) -> None:
        """여러 번 캐시 히트 시 카운터가 누적된다."""
        metrics = _isolated_metrics()
        for _ in range(5):
            metrics.recommendation_cache_hit_total.inc()

        assert _counter_value(metrics, "recommendation_cache_hit_total") == 5.0

    @pytest.mark.asyncio
    async def test_api_cache_hit_increments_counter(self) -> None:
        """API 캐시 히트 요청 시 카운터가 증가한다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        # 캐시에 데이터 저장
        cache_store.set("user_hit", _make_cached_rec("user_hit"))

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/v1/recommendations/user_hit")

        assert response.status_code == 200
        assert response.json()["source"] == "cache"
        assert _counter_value(metrics, "recommendation_cache_hit_total") == 1.0

    @pytest.mark.asyncio
    async def test_api_cache_miss_does_not_increment_hit_counter(self) -> None:
        """캐시 미스 시 cache_hit 카운터가 증가하지 않는다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            await client.get("/v1/recommendations/no_cache_user")

        assert _counter_value(metrics, "recommendation_cache_hit_total") == 0.0


# ---------------------------------------------------------------------------
# recommendation_fallback_total 카운터 테스트
# ---------------------------------------------------------------------------


class TestFallbackCounter:
    def test_fallback_counter_has_reason_label(self) -> None:
        """recommendation_fallback_total 카운터에 reason 레이블이 있다."""
        metrics = _isolated_metrics()
        metrics.recommendation_fallback_total.labels(reason="CACHE_MISS").inc()
        output = generate_latest(metrics.registry).decode("utf-8")
        assert 'reason="CACHE_MISS"' in output

    def test_fallback_counter_increments_for_cache_miss(self) -> None:
        """CACHE_MISS reason으로 fallback 카운터가 증가한다."""
        metrics = _isolated_metrics()
        metrics.recommendation_fallback_total.labels(reason="CACHE_MISS").inc()
        assert (
            _counter_value_for_label(
                metrics, "recommendation_fallback_total", "CACHE_MISS"
            )
            == 1.0
        )

    def test_fallback_counter_increments_for_batch_failure(self) -> None:
        """BATCH_FAILURE reason으로 fallback 카운터가 증가한다."""
        metrics = _isolated_metrics()
        metrics.recommendation_fallback_total.labels(reason="BATCH_FAILURE").inc()
        assert (
            _counter_value_for_label(
                metrics, "recommendation_fallback_total", "BATCH_FAILURE"
            )
            == 1.0
        )

    def test_fallback_counter_increments_for_infra_failure(self) -> None:
        """INFRA_FAILURE reason으로 fallback 카운터가 증가한다."""
        metrics = _isolated_metrics()
        metrics.recommendation_fallback_total.labels(reason="INFRA_FAILURE").inc()
        assert (
            _counter_value_for_label(
                metrics, "recommendation_fallback_total", "INFRA_FAILURE"
            )
            == 1.0
        )

    def test_fallback_handler_increments_counter_on_cache_miss(self) -> None:
        """FallbackHandler.handle() 호출 시 recommendation_fallback_total이 증가한다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )

        fallback_handler.handle("user_001", FallbackReason.CACHE_MISS)

        assert (
            _counter_value_for_label(
                metrics, "recommendation_fallback_total", "CACHE_MISS"
            )
            == 1.0
        )

    def test_fallback_handler_increments_counter_on_infra_failure(self) -> None:
        """INFRA_FAILURE reason으로 FallbackHandler 호출 시 카운터가 증가한다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )

        fallback_handler.handle("user_002", FallbackReason.INFRA_FAILURE)

        assert (
            _counter_value_for_label(
                metrics, "recommendation_fallback_total", "INFRA_FAILURE"
            )
            == 1.0
        )

    def test_fallback_counter_accumulates_multiple_calls(self) -> None:
        """FallbackHandler.handle()을 여러 번 호출하면 카운터가 누적된다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )

        for i in range(3):
            fallback_handler.handle(f"user_{i:03d}", FallbackReason.CACHE_MISS)

        assert (
            _counter_value_for_label(
                metrics, "recommendation_fallback_total", "CACHE_MISS"
            )
            == 3.0
        )

    @pytest.mark.asyncio
    async def test_api_cache_miss_increments_fallback_counter(self) -> None:
        """API 캐시 미스 시 recommendation_fallback_total이 증가한다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            await client.get("/v1/recommendations/new_user_xyz")

        # CACHE_MISS reason으로 카운터가 1 증가해야 함
        assert (
            _counter_value_for_label(
                metrics, "recommendation_fallback_total", "CACHE_MISS"
            )
            == 1.0
        )


# ---------------------------------------------------------------------------
# serving_latency_seconds 히스토그램 테스트
# ---------------------------------------------------------------------------


class TestServingLatencyHistogram:
    def test_latency_histogram_records_observation(self) -> None:
        """serving_latency_seconds 히스토그램에 값을 기록할 수 있다."""
        metrics = _isolated_metrics()
        metrics.serving_latency_seconds.labels(
            path="/v1/recommendations/user_01",
            method="GET",
            status_code="200",
        ).observe(0.005)
        output = generate_latest(metrics.registry).decode("utf-8")
        assert "serving_latency_seconds" in output

    def test_latency_histogram_has_path_label(self) -> None:
        """레이턴시 히스토그램에 path 레이블이 있다."""
        metrics = _isolated_metrics()
        metrics.serving_latency_seconds.labels(
            path="/v1/health",
            method="GET",
            status_code="200",
        ).observe(0.001)
        output = generate_latest(metrics.registry).decode("utf-8")
        assert 'path="/v1/health"' in output

    def test_latency_histogram_has_method_and_status_labels(self) -> None:
        """레이턴시 히스토그램에 method, status_code 레이블이 있다."""
        metrics = _isolated_metrics()
        metrics.serving_latency_seconds.labels(
            path="/v1/recommendations/user_01",
            method="GET",
            status_code="200",
        ).observe(0.003)
        output = generate_latest(metrics.registry).decode("utf-8")
        assert 'method="GET"' in output
        assert 'status_code="200"' in output

    @pytest.mark.asyncio
    async def test_middleware_records_latency_for_recommendation_request(
        self,
    ) -> None:
        """추천 엔드포인트 요청 시 레이턴시 히스토그램이 기록된다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            await client.get("/v1/recommendations/user_latency_test")

        output = generate_latest(metrics.registry).decode("utf-8")
        # 히스토그램 sum이 0보다 커야 함 (레이턴시가 기록됨)
        assert "serving_latency_seconds_bucket" in output
        assert "serving_latency_seconds_count" in output
        assert "serving_latency_seconds_sum" in output

    @pytest.mark.asyncio
    async def test_middleware_records_latency_for_health_request(self) -> None:
        """헬스체크 엔드포인트 요청 시 레이턴시가 기록된다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            await client.get("/v1/health")

        output = generate_latest(metrics.registry).decode("utf-8")
        assert 'path="/v1/health"' in output


# ---------------------------------------------------------------------------
# batch_completion_success 및 batch_sla_violation_total 테스트
# ---------------------------------------------------------------------------


class TestBatchMetrics:
    def test_batch_completion_success_increments(self) -> None:
        """batch_completion_success 카운터가 올바르게 증가한다."""
        metrics = _isolated_metrics()
        metrics.batch_completion_success.inc()
        assert _counter_value(metrics, "batch_completion_success_total") == 1.0

    def test_batch_sla_violation_increments(self) -> None:
        """batch_sla_violation_total 카운터가 올바르게 증가한다."""
        metrics = _isolated_metrics()
        metrics.batch_sla_violation_total.inc()
        assert _counter_value(metrics, "batch_sla_violation_total") == 1.0

    def test_batch_completion_and_sla_independent(self) -> None:
        """배치 완료 성공과 SLA 위반 카운터는 독립적이다."""
        metrics = _isolated_metrics()
        metrics.batch_completion_success.inc()
        metrics.batch_completion_success.inc()
        metrics.batch_sla_violation_total.inc()

        assert _counter_value(metrics, "batch_completion_success_total") == 2.0
        assert _counter_value(metrics, "batch_sla_violation_total") == 1.0


# ---------------------------------------------------------------------------
# GET /metrics 엔드포인트 테스트
# ---------------------------------------------------------------------------


class TestMetricsEndpoint:
    @pytest.mark.asyncio
    async def test_metrics_endpoint_returns_200(self) -> None:
        """GET /metrics는 200 OK를 반환한다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/metrics")

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_metrics_endpoint_returns_prometheus_content_type(self) -> None:
        """GET /metrics 응답의 Content-Type이 Prometheus 포맷이다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/metrics")

        assert "text/plain" in response.headers["content-type"]

    @pytest.mark.asyncio
    async def test_metrics_endpoint_contains_metric_names(self) -> None:
        """GET /metrics 응답에 Book-Flow 메트릭 이름이 포함된다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/metrics")

        body = response.text
        assert "recommendation_cache_hit_total" in body
        assert "recommendation_fallback_total" in body
        assert "serving_latency_seconds" in body
        assert "batch_completion_success" in body
        assert "batch_sla_violation_total" in body

    @pytest.mark.asyncio
    async def test_metrics_endpoint_reflects_counter_increments(self) -> None:
        """GET /metrics 응답에 증가된 카운터 값이 반영된다."""
        metrics = _isolated_metrics()
        fake_redis = fakeredis.FakeRedis()
        cache_store = CacheStore(fake_redis)
        fallback_handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: _make_popular_books(),
            metrics=metrics,
        )
        app = create_app(
            cache_store=cache_store,
            fallback_handler=fallback_handler,
            metrics=metrics,
        )

        # 캐시에 데이터 저장 후 요청
        cache_store.set("user_reflect", _make_cached_rec("user_reflect"))

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            await client.get("/v1/recommendations/user_reflect")
            response = await client.get("/metrics")

        body = response.text
        # cache_hit 카운터가 1.0이어야 함
        assert "recommendation_cache_hit_total 1.0" in body
