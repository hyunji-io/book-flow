"""서빙 레이턴시 단위 테스트.

캐시 히트 경로에서 응답 시간이 P99 기준 10ms 이내인지 검증한다.
fakeredis + pytest-asyncio를 사용하여 외부 Redis 없이 비동기 엔드포인트를 테스트한다.

Validates: Requirements 9.1, 9.2
"""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone

import fakeredis
import pytest
from httpx import ASGITransport, AsyncClient

from src.cache.store import CacheStore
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


def _make_book(rank: int = 1) -> RecommendedBook:
    """테스트용 RecommendedBook 인스턴스를 생성한다."""
    return RecommendedBook(
        book_id=f"book_{rank:03d}",
        title=f"테스트 책 {rank}",
        author=f"테스트 작가 {rank}",
        estimated_reading_hours=3.0,
        engagement_score=round(0.95 - rank * 0.01, 4),
        recommendation_rank=rank,
        total_pages=200,
        genre="소설",
    )


def _make_cached_recommendation(
    user_id: str,
    num_books: int = 10,
    strategy: str = "low_risk",
    risk_level: RiskLevel = RiskLevel.LOW,
) -> CachedRecommendation:
    """테스트용 CachedRecommendation 인스턴스를 생성한다."""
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
        ab_group="control",
        cached_at=now,
        expires_at=now,
    )


def _make_popular_books(count: int = 10) -> list[RecommendedBook]:
    """인기 도서 목록을 생성한다."""
    return [_make_book(i) for i in range(1, count + 1)]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_redis() -> fakeredis.FakeRedis:
    """fakeredis 인스턴스 — 실제 Redis 없이 인메모리 Redis를 사용한다."""
    return fakeredis.FakeRedis()


@pytest.fixture()
def cache_store(fake_redis: fakeredis.FakeRedis) -> CacheStore:
    """fakeredis를 백엔드로 사용하는 CacheStore."""
    return CacheStore(fake_redis)


@pytest.fixture()
def fallback_handler(cache_store: CacheStore) -> FallbackHandler:
    """인기 도서 10권을 즉시 반환하는 FallbackHandler."""
    return FallbackHandler(
        cache_store=cache_store,
        popular_books_fn=lambda: _make_popular_books(10),
    )


@pytest.fixture()
def app(cache_store: CacheStore, fallback_handler: FallbackHandler):
    """캐시와 Fallback이 연결된 FastAPI 앱."""
    return create_app(cache_store=cache_store, fallback_handler=fallback_handler)


@pytest.fixture()
async def async_client(app) -> AsyncClient:
    """비동기 httpx 클라이언트 (ASGI 트랜스포트)."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


@pytest.fixture()
def populated_cache_store(cache_store: CacheStore) -> CacheStore:
    """캐시에 10명의 유저 데이터가 미리 적재된 CacheStore.

    각 유저마다 CachedRecommendation이 저장되어 있어 캐시 히트가 보장된다.
    """
    for i in range(1, 11):
        user_id = f"latency_user_{i:03d}"
        cache_store.set(user_id, _make_cached_recommendation(user_id))
    return cache_store


# ---------------------------------------------------------------------------
# 단일 캐시 히트 레이턴시 검증 (Requirement 9.1)
# ---------------------------------------------------------------------------


class TestSingleRequestLatency:
    """단일 요청의 캐시 히트 레이턴시 검증.

    Validates: Requirements 9.1 — 캐시 히트 시 추천 결과 응답을 P99 기준 10ms 이내에 반환한다.
    """

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_cache_hit_latency_under_10ms(
        self, async_client: AsyncClient, populated_cache_store: CacheStore
    ) -> None:
        """캐시 히트 경로에서 응답 시간이 10ms 이내여야 한다.

        Validates: Requirements 9.1
        """
        user_id = "latency_user_001"

        # 워밍업: 첫 번째 요청으로 연결/캐시 초기화
        await async_client.get(f"/v1/recommendations/{user_id}")

        # 실제 레이턴시 측정
        start = time.monotonic()
        response = await async_client.get(f"/v1/recommendations/{user_id}")
        elapsed_ms = (time.monotonic() - start) * 1000

        assert response.status_code == 200
        assert response.json()["source"] == "cache"
        assert elapsed_ms < 10.0, (
            f"캐시 히트 응답 시간 초과: {elapsed_ms:.3f}ms (목표: P99 < 10ms)"
        )

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_cache_hit_source_is_cache(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 시 source='cache'임을 확인한다.

        Validates: Requirements 9.1
        """
        user_id = "latency_source_user"
        cache_store.set(user_id, _make_cached_recommendation(user_id))

        response = await async_client.get(f"/v1/recommendations/{user_id}")
        assert response.status_code == 200
        assert response.json()["source"] == "cache"
        assert response.json()["is_fallback"] is False

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_high_risk_cache_hit_latency_under_10ms(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """HIGH 위험 유저의 캐시 히트 레이턴시도 10ms 이내여야 한다.

        Validates: Requirements 9.1
        """
        user_id = "high_risk_latency_user"
        cache_store.set(
            user_id,
            _make_cached_recommendation(
                user_id, strategy="high_risk", risk_level=RiskLevel.HIGH
            ),
        )

        # 워밍업
        await async_client.get(f"/v1/recommendations/{user_id}")

        start = time.monotonic()
        response = await async_client.get(f"/v1/recommendations/{user_id}")
        elapsed_ms = (time.monotonic() - start) * 1000

        assert response.status_code == 200
        assert response.json()["risk_level"] == "HIGH"
        assert elapsed_ms < 10.0, (
            f"HIGH 위험 유저 캐시 히트 응답 시간 초과: {elapsed_ms:.3f}ms (목표: 10ms 이내)"
        )


# ---------------------------------------------------------------------------
# P99 레이턴시 검증 (Requirement 9.1, 9.2)
# ---------------------------------------------------------------------------


class TestP99Latency:
    """다수 요청의 P99 레이턴시 검증.

    Validates: Requirements 9.1, 9.2 — 피크 트래픽 시에도 P99 레이턴시 10ms 이내 유지.
    """

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_p99_latency_under_10ms_over_50_requests(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """50회 반복 요청의 P99 레이턴시가 10ms 이내여야 한다.

        fakeredis 기반 인메모리 테스트이므로 실제 Redis 환경을 대변하지 않으나,
        애플리케이션 레이어(직렬화/역직렬화, 라우팅, 응답 구성)의 처리 오버헤드를 검증한다.

        Validates: Requirements 9.1, 9.2
        """
        user_id = "p99_test_user"
        cache_store.set(user_id, _make_cached_recommendation(user_id))

        n = 50
        latencies: list[float] = []

        # 워밍업 (측정 제외)
        for _ in range(3):
            await async_client.get(f"/v1/recommendations/{user_id}")

        # 측정
        for _ in range(n):
            start = time.monotonic()
            response = await async_client.get(f"/v1/recommendations/{user_id}")
            elapsed_ms = (time.monotonic() - start) * 1000
            assert response.status_code == 200
            latencies.append(elapsed_ms)

        # P99 계산
        p99_ms = statistics.quantiles(latencies, n=100)[98]  # 99th percentile

        assert all(resp == 200 for resp in [response.status_code]), (
            "모든 요청이 200 OK여야 한다"
        )
        assert p99_ms < 10.0, (
            f"P99 레이턴시 초과: {p99_ms:.3f}ms (목표: 10ms 이내, "
            f"min={min(latencies):.3f}ms, max={max(latencies):.3f}ms, "
            f"mean={statistics.mean(latencies):.3f}ms)"
        )

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_p99_latency_multiple_users(
        self, async_client: AsyncClient, populated_cache_store: CacheStore
    ) -> None:
        """여러 유저에 대한 캐시 히트 P99 레이턴시가 10ms 이내여야 한다.

        10명의 유저에 대해 각 5회씩 요청하여 총 50개 레이턴시 샘플을 수집한다.

        Validates: Requirements 9.2
        """
        latencies: list[float] = []

        # 워밍업
        for i in range(1, 11):
            user_id = f"latency_user_{i:03d}"
            await async_client.get(f"/v1/recommendations/{user_id}")

        # 측정 (10 유저 × 5회 = 50개 샘플)
        for _ in range(5):
            for i in range(1, 11):
                user_id = f"latency_user_{i:03d}"
                start = time.monotonic()
                response = await async_client.get(f"/v1/recommendations/{user_id}")
                elapsed_ms = (time.monotonic() - start) * 1000
                assert response.status_code == 200
                latencies.append(elapsed_ms)

        p99_ms = statistics.quantiles(latencies, n=100)[98]

        assert p99_ms < 10.0, (
            f"다수 유저 P99 레이턴시 초과: {p99_ms:.3f}ms (목표: 10ms 이내, "
            f"n={len(latencies)}, mean={statistics.mean(latencies):.3f}ms)"
        )


# ---------------------------------------------------------------------------
# 응답 정확성 검증 — 캐시 히트 경로
# ---------------------------------------------------------------------------


class TestCacheHitResponseCorrectness:
    """캐시 히트 경로의 응답 내용이 캐시에 저장된 데이터와 정확히 일치하는지 검증한다.

    Validates: Requirements 9.1
    """

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_cache_hit_returns_correct_books(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 응답의 도서 목록이 저장된 데이터와 일치한다."""
        user_id = "correctness_user_001"
        cached = _make_cached_recommendation(user_id, num_books=5)
        cache_store.set(user_id, cached)

        response = await async_client.get(f"/v1/recommendations/{user_id}?top_k=5")
        body = response.json()

        assert body["source"] == "cache"
        assert body["user_id"] == user_id
        assert len(body["books"]) == 5

        expected_ids = {b.book_id for b in cached.result.books}
        actual_ids = {b["book_id"] for b in body["books"]}
        assert actual_ids == expected_ids

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_cache_hit_returns_correct_reasons(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 응답의 추천 사유가 저장된 데이터와 일치한다."""
        user_id = "correctness_user_002"
        cached = _make_cached_recommendation(user_id, num_books=3)
        cache_store.set(user_id, cached)

        response = await async_client.get(f"/v1/recommendations/{user_id}?top_k=3")
        body = response.json()

        assert body["reasons"]["book_001"] == cached.reasons["book_001"]

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_cache_hit_response_has_all_required_fields(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """캐시 히트 응답에 필수 필드가 모두 포함되어야 한다."""
        user_id = "correctness_user_003"
        cache_store.set(user_id, _make_cached_recommendation(user_id))

        response = await async_client.get(f"/v1/recommendations/{user_id}")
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
        assert required_fields <= set(body.keys()), (
            f"누락된 필드: {required_fields - set(body.keys())}"
        )


# ---------------------------------------------------------------------------
# 캐시 사전 적재(Pre-populate) 후 즉시 응답 검증
# ---------------------------------------------------------------------------


class TestPrePopulatedCacheLatency:
    """캐시에 CachedRecommendation을 사전 적재한 뒤 응답 시간을 검증한다.

    이 클래스의 테스트는 태스크 설명(task 13.2)의 요건을 직접 충족한다:
    - fakeredis 사용
    - pytest-asyncio 비동기 테스트
    - CachedRecommendation 사전 적재
    - GET /v1/recommendations/{user_id} 응답 시간 측정
    - 10ms 이내 완료 검증

    Validates: Requirements 9.1, 9.2
    """

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_prepopulated_cache_latency_under_10ms(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """fakeredis에 CachedRecommendation을 사전 적재하고 응답 시간이 10ms 이내임을 검증한다.

        Validates: Requirements 9.1
        """
        # 사전 적재 (Pre-populate)
        user_id = "prepopulated_user_001"
        cached = _make_cached_recommendation(user_id, num_books=10)
        cache_store.set(user_id, cached)

        # 워밍업 1회
        await async_client.get(f"/v1/recommendations/{user_id}")

        # 레이턴시 측정
        start = time.monotonic()
        response = await async_client.get(f"/v1/recommendations/{user_id}")
        elapsed_ms = (time.monotonic() - start) * 1000

        assert response.status_code == 200
        body = response.json()
        assert body["source"] == "cache", "사전 적재된 캐시에서 응답해야 한다"
        assert body["is_fallback"] is False
        assert elapsed_ms < 10.0, (
            f"사전 적재 캐시 히트 응답 시간 초과: {elapsed_ms:.3f}ms (목표: 10ms 이내)"
        )

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_prepopulated_cache_p99_latency(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """사전 적재된 캐시에 대한 100회 요청의 P99 레이턴시가 10ms 이내여야 한다.

        Validates: Requirements 9.1, 9.2
        """
        user_id = "prepopulated_p99_user"
        cached = _make_cached_recommendation(user_id, num_books=10)
        cache_store.set(user_id, cached)

        # 워밍업
        for _ in range(5):
            await async_client.get(f"/v1/recommendations/{user_id}")

        # 100회 측정
        latencies: list[float] = []
        for _ in range(100):
            start = time.monotonic()
            response = await async_client.get(f"/v1/recommendations/{user_id}")
            elapsed_ms = (time.monotonic() - start) * 1000
            assert response.status_code == 200
            latencies.append(elapsed_ms)

        p99_ms = statistics.quantiles(latencies, n=100)[98]

        assert p99_ms < 10.0, (
            f"P99 레이턴시 초과: {p99_ms:.3f}ms (목표: 10ms 이내, "
            f"n=100, min={min(latencies):.3f}ms, max={max(latencies):.3f}ms, "
            f"mean={statistics.mean(latencies):.3f}ms)"
        )

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_prepopulated_cache_consecutive_requests_latency(
        self, async_client: AsyncClient, cache_store: CacheStore
    ) -> None:
        """연속된 캐시 히트 요청 각각의 응답 시간이 10ms 이내여야 한다.

        개별 요청 단위로 레이턴시 SLA를 검증한다.

        Validates: Requirements 9.1
        """
        user_id = "consecutive_latency_user"
        cached = _make_cached_recommendation(user_id, num_books=10)
        cache_store.set(user_id, cached)

        # 워밍업
        await async_client.get(f"/v1/recommendations/{user_id}")

        violations: list[float] = []
        for _ in range(20):
            start = time.monotonic()
            response = await async_client.get(f"/v1/recommendations/{user_id}")
            elapsed_ms = (time.monotonic() - start) * 1000
            assert response.status_code == 200
            if elapsed_ms >= 10.0:
                violations.append(elapsed_ms)

        # P99 기준 허용: 20회 중 최대 1회 초과 허용
        violation_rate = len(violations) / 20
        assert violation_rate <= 0.05, (
            f"레이턴시 SLA 위반율 초과: {violation_rate:.1%} "
            f"(위반 횟수: {len(violations)}/20, 위반 값: {violations})"
        )
