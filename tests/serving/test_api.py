"""Serving_API 단위 테스트.

httpx TestClient + fakeredis를 사용하여 외부 서비스 없이 테스트한다.

Requirements: 8.1, 8.2, 8.3, 9.1, 9.2, 9.3
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import fakeredis
import pytest
from httpx import ASGITransport, AsyncClient

from src.cache.store import CacheStore
from src.errors import CacheStoreError
from src.models import (
    CachedRecommendation,
    RecommendedBook,
    RecommendationResult,
    RiskLevel,
)
from src.serving.api import create_app
from src.serving.fallback import FallbackHandler


# ---------------------------------------------------------------------------
# 헬퍼 함수
# ---------------------------------------------------------------------------


def _make_book(rank: int = 1, genre: str = "소설") -> RecommendedBook:
    return RecommendedBook(
        book_id=f"book_{rank:03d}",
        title=f"책 제목 {rank}",
        author=f"작가 {rank}",
        estimated_reading_hours=3.0,
        engagement_score=round(0.95 - rank * 0.01, 4),
        recommendation_rank=rank,
        total_pages=200,
        genre=genre,
    )


def _make_cached_rec(
    user_id: str = "user_01",
    strategy: str = "high_risk",
    risk_level: RiskLevel = RiskLevel.HIGH,
    num_books: int = 15,
) -> CachedRecommendation:
    now = datetime(2024, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    books = [_make_book(i) for i in range(1, num_books + 1)]
    result = RecommendationResult(
        user_id=user_id,
        risk_level=risk_level,
        strategy=strategy,
        books=books,
        generated_at=now,
    )
    return CachedRecommendation(
        user_id=user_id,
        result=result,
        reasons={f"book_{i:03d}": f"추천 이유 {i}" for i in range(1, num_books + 1)},
        ab_group="exaone",
        cached_at=now,
        expires_at=now,
    )


def _make_popular_books(count: int = 10) -> list[RecommendedBook]:
    return [_make_book(i) for i in range(1, count + 1)]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_redis() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis()


@pytest.fixture()
def cache_store(fake_redis: fakeredis.FakeRedis) -> CacheStore:
    return CacheStore(fake_redis)


@pytest.fixture()
def fallback_handler(cache_store: CacheStore) -> FallbackHandler:
    return FallbackHandler(
        cache_store=cache_store,
        popular_books_fn=lambda: _make_popular_books(10),
    )


@pytest.fixture()
def app(cache_store: CacheStore, fallback_handler: FallbackHandler):  # type: ignore[return]
    return create_app(cache_store=cache_store, fallback_handler=fallback_handler)


@pytest.fixture()
async def client(app) -> AsyncClient:  # type: ignore[return]
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


# ---------------------------------------------------------------------------
# GET /v1/health 헬스체크 엔드포인트 (Requirement 9.3)
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_returns_200(self, client: AsyncClient) -> None:
        """GET /v1/health는 200 OK를 반환한다."""
        response = await client.get("/v1/health")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_health_returns_ok_status(self, client: AsyncClient) -> None:
        """GET /v1/health 응답 바디에 status='ok'가 포함된다."""
        response = await client.get("/v1/health")
        body = response.json()
        assert body["status"] == "ok"

    @pytest.mark.asyncio
    async def test_health_returns_timestamp(self, client: AsyncClient) -> None:
        """GET /v1/health 응답 바디에 timestamp가 포함된다."""
        response = await client.get("/v1/health")
        body = response.json()
        assert "timestamp" in body
        # ISO 포맷 파싱 가능해야 함
        datetime.fromisoformat(body["timestamp"])


# ---------------------------------------------------------------------------
# GET /v1/recommendations/{user_id} — 캐시 히트 (Requirement 9.1, 9.2)
# ---------------------------------------------------------------------------


class TestRecommendationsCacheHit:
    @pytest.mark.asyncio
    async def test_cache_hit_returns_200(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 시 200 OK를 반환한다."""
        cache_store.set("user_001", _make_cached_rec("user_001"))
        response = await client.get("/v1/recommendations/user_001")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_cache_hit_source_is_cache(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 시 source='cache'이다."""
        cache_store.set("user_002", _make_cached_rec("user_002"))
        response = await client.get("/v1/recommendations/user_002")
        assert response.json()["source"] == "cache"

    @pytest.mark.asyncio
    async def test_cache_hit_is_fallback_false(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 시 is_fallback=False이다."""
        cache_store.set("user_003", _make_cached_rec("user_003"))
        response = await client.get("/v1/recommendations/user_003")
        assert response.json()["is_fallback"] is False

    @pytest.mark.asyncio
    async def test_cache_hit_returns_correct_user_id(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """응답 바디의 user_id가 요청한 user_id와 일치한다."""
        cache_store.set("user_004", _make_cached_rec("user_004"))
        response = await client.get("/v1/recommendations/user_004")
        assert response.json()["user_id"] == "user_004"

    @pytest.mark.asyncio
    async def test_cache_hit_returns_correct_risk_level(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 시 risk_level이 캐시에 저장된 값과 일치한다."""
        cache_store.set(
            "user_005",
            _make_cached_rec("user_005", risk_level=RiskLevel.HIGH),
        )
        response = await client.get("/v1/recommendations/user_005")
        assert response.json()["risk_level"] == "HIGH"

    @pytest.mark.asyncio
    async def test_cache_hit_returns_strategy(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 시 strategy가 캐시에 저장된 값과 일치한다."""
        cache_store.set(
            "user_006",
            _make_cached_rec("user_006", strategy="low_risk"),
        )
        response = await client.get("/v1/recommendations/user_006")
        assert response.json()["strategy"] == "low_risk"

    @pytest.mark.asyncio
    async def test_cache_hit_returns_reasons(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 시 추천 사유가 응답에 포함된다."""
        cache_store.set("user_007", _make_cached_rec("user_007", num_books=3))
        response = await client.get("/v1/recommendations/user_007?top_k=3")
        body = response.json()
        assert "book_001" in body["reasons"]

    @pytest.mark.asyncio
    async def test_cache_hit_served_at_is_recent(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 응답의 served_at은 요청 시각 근처여야 한다."""
        cache_store.set("user_008", _make_cached_rec("user_008"))
        before = datetime.now(tz=timezone.utc)
        response = await client.get("/v1/recommendations/user_008")
        after = datetime.now(tz=timezone.utc)
        served_at = datetime.fromisoformat(response.json()["served_at"])
        assert before <= served_at <= after


# ---------------------------------------------------------------------------
# top_k 파라미터 필터링
# ---------------------------------------------------------------------------


class TestTopKFilter:
    @pytest.mark.asyncio
    async def test_default_top_k_returns_10_books(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """top_k 미지정 시 기본값 10권이 반환된다."""
        cache_store.set("user_topk_01", _make_cached_rec("user_topk_01", num_books=15))
        response = await client.get("/v1/recommendations/user_topk_01")
        assert len(response.json()["books"]) == 10

    @pytest.mark.asyncio
    async def test_top_k_filters_books(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """top_k=5 시 5권만 반환된다."""
        cache_store.set("user_topk_02", _make_cached_rec("user_topk_02", num_books=15))
        response = await client.get("/v1/recommendations/user_topk_02?top_k=5")
        assert len(response.json()["books"]) == 5

    @pytest.mark.asyncio
    async def test_top_k_larger_than_available_books(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """top_k가 캐시 도서 수보다 크면 캐시에 있는 모든 도서를 반환한다."""
        cache_store.set("user_topk_03", _make_cached_rec("user_topk_03", num_books=3))
        response = await client.get("/v1/recommendations/user_topk_03?top_k=10")
        assert len(response.json()["books"]) == 3

    @pytest.mark.asyncio
    async def test_top_k_1_returns_single_book(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """top_k=1 시 1권만 반환된다."""
        cache_store.set("user_topk_04", _make_cached_rec("user_topk_04", num_books=15))
        response = await client.get("/v1/recommendations/user_topk_04?top_k=1")
        assert len(response.json()["books"]) == 1

    @pytest.mark.asyncio
    async def test_top_k_applied_to_fallback_response(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 미스(Fallback) 응답에도 top_k가 적용된다."""
        # 캐시에 데이터 없음 → Fallback → popular_books_fn 반환 (10권)
        response = await client.get("/v1/recommendations/no_cache_user?top_k=3")
        body = response.json()
        assert len(body["books"]) <= 3


# ---------------------------------------------------------------------------
# 캐시 미스 → Fallback (Requirement 8.1, 8.2)
# ---------------------------------------------------------------------------


class TestRecommendationsCacheMiss:
    @pytest.mark.asyncio
    async def test_cache_miss_returns_200(self, client: AsyncClient) -> None:
        """캐시 미스 시에도 200 OK를 반환한다."""
        response = await client.get("/v1/recommendations/new_user_no_cache")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_cache_miss_source_is_fallback(self, client: AsyncClient) -> None:
        """캐시 미스 시 source가 fallback 계열이다."""
        response = await client.get("/v1/recommendations/new_user_no_cache_2")
        body = response.json()
        assert body["source"] in ("fallback_prev", "fallback_popular")

    @pytest.mark.asyncio
    async def test_cache_miss_is_fallback_true(self, client: AsyncClient) -> None:
        """캐시 미스 시 is_fallback=True이다."""
        response = await client.get("/v1/recommendations/new_user_no_cache_3")
        body = response.json()
        assert body["is_fallback"] is True

    @pytest.mark.asyncio
    async def test_cache_miss_uses_prev_cache_first(
        self, client: AsyncClient, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """캐시 미스 시 prev 캐시가 있으면 source='fallback_prev'로 반환한다."""
        # prev 키에 직접 데이터를 삽입하여 prev 캐시 존재 상태 시뮬레이션
        # (current는 없어서 캐시 미스 유도)
        import json
        from dataclasses import asdict
        from src.cache.store import _serialize

        prev_rec = _make_cached_rec("user_prev_01", num_books=3)
        payload = _serialize(prev_rec)
        fake_redis.setex("rec:user_prev_01:prev", 3600 * 60, payload)
        # current 키는 설정하지 않아 캐시 미스 유도

        # 이 테스트는 고유한 cache_store / app 인스턴스가 필요하므로 직접 생성
        store = CacheStore(fake_redis)
        fallback = FallbackHandler(
            cache_store=store,
            popular_books_fn=lambda: _make_popular_books(10),
        )
        test_app = create_app(cache_store=store, fallback_handler=fallback)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as ac:
            response = await ac.get("/v1/recommendations/user_prev_01")
        body = response.json()
        assert body["source"] == "fallback_prev"
        assert body["is_fallback"] is True

    @pytest.mark.asyncio
    async def test_cache_miss_falls_through_to_popular(
        self, client: AsyncClient
    ) -> None:
        """prev 캐시도 없으면 source='fallback_popular'로 반환한다."""
        # 완전히 새 유저 → prev 캐시 없음 → popular books
        response = await client.get("/v1/recommendations/brand_new_user_xyz")
        body = response.json()
        assert body["source"] == "fallback_popular"

    @pytest.mark.asyncio
    async def test_cache_miss_response_has_required_fields(
        self, client: AsyncClient
    ) -> None:
        """캐시 미스 응답에 필수 필드가 모두 포함된다."""
        response = await client.get("/v1/recommendations/miss_user_fields")
        body = response.json()
        required_fields = {
            "user_id",
            "risk_level",
            "books",
            "reasons",
            "strategy",
            "source",
            "served_at",
            "is_fallback",
        }
        assert required_fields <= set(body.keys())


# ---------------------------------------------------------------------------
# CacheStoreError → Fallback (Requirement 8.1, 8.3)
# ---------------------------------------------------------------------------


class TestCacheStoreErrorFallback:
    @pytest.mark.asyncio
    async def test_cache_store_error_returns_200(self) -> None:
        """CacheStoreError 발생 시에도 200 OK를 반환한다."""

        class _BrokenCacheStore(CacheStore):
            def get(self, user_id: str):  # type: ignore[override]
                raise CacheStoreError("Redis 연결 실패")

        broken_store = _BrokenCacheStore(fakeredis.FakeRedis())
        fallback = FallbackHandler(
            cache_store=broken_store,
            popular_books_fn=lambda: _make_popular_books(5),
        )
        test_app = create_app(cache_store=broken_store, fallback_handler=fallback)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as ac:
            response = await ac.get("/v1/recommendations/error_user")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_cache_store_error_source_is_fallback(self) -> None:
        """CacheStoreError 발생 시 source가 fallback 계열이다."""

        class _BrokenCacheStore(CacheStore):
            def get(self, user_id: str):  # type: ignore[override]
                raise CacheStoreError("Redis 타임아웃")

        broken_store = _BrokenCacheStore(fakeredis.FakeRedis())
        fallback = FallbackHandler(
            cache_store=broken_store,
            popular_books_fn=lambda: _make_popular_books(5),
        )
        test_app = create_app(cache_store=broken_store, fallback_handler=fallback)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as ac:
            response = await ac.get("/v1/recommendations/error_user_2")
        body = response.json()
        assert body["source"] in ("fallback_prev", "fallback_popular")
        assert body["is_fallback"] is True

    @pytest.mark.asyncio
    async def test_unexpected_exception_also_uses_fallback(self) -> None:
        """예상치 못한 예외도 Fallback으로 처리된다."""

        class _PanicCacheStore(CacheStore):
            def get(self, user_id: str):  # type: ignore[override]
                raise RuntimeError("예상치 못한 오류")

        broken_store = _PanicCacheStore(fakeredis.FakeRedis())
        fallback = FallbackHandler(
            cache_store=broken_store,
            popular_books_fn=lambda: _make_popular_books(5),
        )
        test_app = create_app(cache_store=broken_store, fallback_handler=fallback)

        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as ac:
            response = await ac.get("/v1/recommendations/panic_user")
        assert response.status_code == 200
        assert response.json()["is_fallback"] is True


# ---------------------------------------------------------------------------
# 응답 구조 검증
# ---------------------------------------------------------------------------


class TestResponseStructure:
    @pytest.mark.asyncio
    async def test_books_have_required_fields(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """각 도서 항목에 필수 필드가 모두 포함된다."""
        cache_store.set(
            "user_struct_01", _make_cached_rec("user_struct_01", num_books=1)
        )
        response = await client.get("/v1/recommendations/user_struct_01?top_k=1")
        books = response.json()["books"]
        assert len(books) == 1
        book = books[0]
        required_book_fields = {
            "book_id",
            "title",
            "author",
            "estimated_reading_hours",
            "engagement_score",
            "recommendation_rank",
            "total_pages",
            "genre",
        }
        assert required_book_fields <= set(book.keys())

    @pytest.mark.asyncio
    async def test_top_k_invalid_returns_422(self, client: AsyncClient) -> None:
        """top_k=0은 유효성 검사 오류(422)를 반환한다."""
        response = await client.get("/v1/recommendations/some_user?top_k=0")
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_top_k_too_large_returns_422(self, client: AsyncClient) -> None:
        """top_k=101은 유효성 검사 오류(422)를 반환한다."""
        response = await client.get("/v1/recommendations/some_user?top_k=101")
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# 캐시 히트 레이턴시 (Requirement 9.1, 9.2 — 단위 테스트 수준 검증)
# ---------------------------------------------------------------------------


class TestCacheHitLatency:
    @pytest.mark.asyncio
    async def test_cache_hit_response_within_10ms(
        self, client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 경로에서 응답 시간이 10ms 이내여야 한다.

        fakeredis를 사용한 로컬 테스트이므로 실제 Redis 환경보다 빠를 수 있다.
        이 테스트는 애플리케이션 레이어의 처리 오버헤드를 측정한다.
        """
        # 워밍업
        cache_store.set("latency_user", _make_cached_rec("latency_user"))
        await client.get("/v1/recommendations/latency_user")

        # 실제 측정
        start = time.monotonic()
        response = await client.get("/v1/recommendations/latency_user")
        elapsed_ms = (time.monotonic() - start) * 1000

        assert response.status_code == 200
        assert response.json()["source"] == "cache"
        assert elapsed_ms < 10, (
            f"캐시 히트 응답 시간 초과: {elapsed_ms:.2f}ms (목표: 10ms 이내)"
        )

    @pytest.mark.asyncio
    async def test_health_response_within_10ms(self, client: AsyncClient) -> None:
        """GET /v1/health 응답 시간이 10ms 이내여야 한다."""
        # 워밍업
        await client.get("/v1/health")

        start = time.monotonic()
        response = await client.get("/v1/health")
        elapsed_ms = (time.monotonic() - start) * 1000

        assert response.status_code == 200
        assert elapsed_ms < 10, (
            f"헬스체크 응답 시간 초과: {elapsed_ms:.2f}ms (목표: 10ms 이내)"
        )


# ---------------------------------------------------------------------------
# create_app 팩토리 테스트
# ---------------------------------------------------------------------------


class TestCreateApp:
    def test_create_app_returns_fastapi_instance(
        self, cache_store: CacheStore, fallback_handler: FallbackHandler
    ) -> None:
        """create_app()이 FastAPI 인스턴스를 반환한다."""
        from fastapi import FastAPI

        app = create_app(cache_store=cache_store, fallback_handler=fallback_handler)
        assert isinstance(app, FastAPI)

    def test_create_app_independent_instances(
        self, cache_store: CacheStore, fallback_handler: FallbackHandler
    ) -> None:
        """create_app()을 두 번 호출하면 독립적인 앱 인스턴스가 생성된다."""
        from fastapi import FastAPI

        app1 = create_app(cache_store=cache_store, fallback_handler=fallback_handler)
        app2 = create_app(cache_store=cache_store, fallback_handler=fallback_handler)
        assert app1 is not app2
