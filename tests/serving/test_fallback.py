"""FallbackHandler 단위 테스트.

fakeredis를 사용하여 Redis 없이 테스트한다.

Requirements: 8.1, 8.2, 8.3, 8.4, 8.5
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock, patch

import fakeredis
import pytest

from src.cache.store import CacheStore
from src.errors import CacheStoreError
from src.models import (
    CachedRecommendation,
    RecommendedBook,
    RecommendationResult,
    RiskLevel,
)
from src.serving.fallback import FallbackHandler, FallbackReason


# ---------------------------------------------------------------------------
# 헬퍼 함수
# ---------------------------------------------------------------------------


def _make_book(rank: int = 1, genre: str = "소설") -> RecommendedBook:
    return RecommendedBook(
        book_id=f"book_{rank}",
        title=f"책 제목 {rank}",
        author=f"작가 {rank}",
        estimated_reading_hours=3.0,
        engagement_score=0.9 - rank * 0.01,
        recommendation_rank=rank,
        total_pages=200,
        genre=genre,
    )


def _make_cached_rec(
    user_id: str = "user_01",
    strategy: str = "high_risk",
    risk_level: RiskLevel = RiskLevel.HIGH,
    num_books: int = 3,
) -> CachedRecommendation:
    now = datetime(2024, 6, 1, 0, 0, 0)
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
        reasons={f"book_{i}": f"이유 {i}" for i in range(1, num_books + 1)},
        ab_group="exaone",
        cached_at=now,
        expires_at=now,
    )


def _make_popular_books(count: int = 5) -> list[RecommendedBook]:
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
def handler(cache_store: CacheStore) -> FallbackHandler:
    """기본 FallbackHandler (popular_books_fn 없음)."""
    return FallbackHandler(cache_store=cache_store)


@pytest.fixture()
def handler_with_popular_fn(cache_store: CacheStore) -> FallbackHandler:
    """popular_books_fn이 주입된 FallbackHandler."""
    return FallbackHandler(
        cache_store=cache_store,
        popular_books_fn=lambda: _make_popular_books(10),
    )


# ---------------------------------------------------------------------------
# Level-1: 전날 캐시 반환 (Requirement 8.1)
# ---------------------------------------------------------------------------


class TestFallbackLevel1PrevCache:
    def test_returns_prev_cache_when_available(
        self, cache_store: CacheStore, handler: FallbackHandler
    ) -> None:
        """전날 캐시가 있으면 source='fallback_prev'로 반환한다."""
        # 두 번 set하여 prev 캐시 생성
        cached_v1 = _make_cached_rec("user_01", num_books=3)
        cache_store.set("user_01", cached_v1)
        cached_v2 = _make_cached_rec("user_01", strategy="low_risk", num_books=2)
        cache_store.set("user_01", cached_v2)

        response = handler.handle("user_01", FallbackReason.CACHE_MISS)

        assert response.source == "fallback_prev"
        assert response.is_fallback is True
        assert response.user_id == "user_01"
        assert len(response.books) == 3  # v1의 책 3권

    def test_prev_cache_preserves_risk_level(
        self, cache_store: CacheStore, handler: FallbackHandler
    ) -> None:
        """전날 캐시의 risk_level이 응답에 보존된다."""
        cached_v1 = _make_cached_rec("user_02", risk_level=RiskLevel.HIGH)
        cache_store.set("user_02", cached_v1)
        cached_v2 = _make_cached_rec("user_02", risk_level=RiskLevel.LOW)
        cache_store.set("user_02", cached_v2)

        response = handler.handle("user_02", FallbackReason.BATCH_FAILURE)

        assert response.risk_level == RiskLevel.HIGH.value

    def test_prev_cache_preserves_reasons(
        self, cache_store: CacheStore, handler: FallbackHandler
    ) -> None:
        """전날 캐시의 추천 사유가 응답에 보존된다."""
        cached_v1 = _make_cached_rec("user_03", num_books=2)
        cache_store.set("user_03", cached_v1)
        cached_v2 = _make_cached_rec("user_03", num_books=1)
        cache_store.set("user_03", cached_v2)

        response = handler.handle("user_03", FallbackReason.CACHE_MISS)

        assert "book_1" in response.reasons
        assert response.reasons["book_1"] == "이유 1"

    def test_prev_cache_served_at_is_recent(
        self, cache_store: CacheStore, handler: FallbackHandler
    ) -> None:
        """반환된 응답의 served_at은 현재 시각 근처여야 한다."""
        cached_v1 = _make_cached_rec("user_04")
        cache_store.set("user_04", cached_v1)
        cached_v2 = _make_cached_rec("user_04")
        cache_store.set("user_04", cached_v2)

        before = datetime.now(tz=timezone.utc)
        response = handler.handle("user_04", FallbackReason.CACHE_MISS)
        after = datetime.now(tz=timezone.utc)

        assert before <= response.served_at <= after

    def test_all_fallback_reasons_use_prev_cache(
        self, cache_store: CacheStore, handler: FallbackHandler
    ) -> None:
        """모든 FallbackReason에서 전날 캐시가 우선 반환된다."""
        for i, reason in enumerate(FallbackReason):
            user_id = f"user_reason_{i}"
            cached_v1 = _make_cached_rec(user_id)
            cache_store.set(user_id, cached_v1)
            cached_v2 = _make_cached_rec(user_id)
            cache_store.set(user_id, cached_v2)

            response = handler.handle(user_id, reason)
            assert response.source == "fallback_prev", (
                f"reason={reason} should use prev cache"
            )


# ---------------------------------------------------------------------------
# Level-2: 인기 도서 표준 목록 (Requirement 8.2, 8.3)
# ---------------------------------------------------------------------------


class TestFallbackLevel2PopularBooks:
    def test_returns_popular_books_when_no_prev_cache(
        self, cache_store: CacheStore
    ) -> None:
        """전날 캐시가 없으면 인기 도서를 source='fallback_popular'로 반환한다."""
        popular = _make_popular_books(5)
        cache_store.set_popular_books(popular)
        handler = FallbackHandler(cache_store=cache_store)

        response = handler.handle("no_cache_user", FallbackReason.CACHE_MISS)

        assert response.source == "fallback_popular"
        assert response.is_fallback is True
        assert len(response.books) == 5

    def test_popular_books_response_strategy_is_fallback(
        self, cache_store: CacheStore
    ) -> None:
        """인기 도서 반환 시 strategy='fallback'이어야 한다."""
        cache_store.set_popular_books(_make_popular_books(3))
        handler = FallbackHandler(cache_store=cache_store)

        response = handler.handle("user_strat", FallbackReason.BATCH_FAILURE)

        assert response.strategy == "fallback"

    def test_popular_books_fn_takes_priority_over_redis(
        self, cache_store: CacheStore
    ) -> None:
        """popular_books_fn이 주입되면 Redis보다 우선 사용된다."""
        # Redis에도 인기 도서 저장
        cache_store.set_popular_books(_make_popular_books(10))
        # 함수는 다른 도서 반환
        injected_books = [_make_book(99)]
        handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: injected_books,
        )

        response = handler.handle("user_fn", FallbackReason.INFRA_FAILURE)

        assert response.source == "fallback_popular"
        assert len(response.books) == 1
        assert response.books[0].book_id == "book_99"

    def test_infra_failure_uses_popular_books(self, cache_store: CacheStore) -> None:
        """INFRA_FAILURE 시에도 인기 도서를 즉시 반환한다 (Requirement 8.3)."""
        cache_store.set_popular_books(_make_popular_books(5))
        handler = FallbackHandler(cache_store=cache_store)

        response = handler.handle("infra_user", FallbackReason.INFRA_FAILURE)

        assert response.source == "fallback_popular"
        assert response.is_fallback is True

    def test_reasons_is_empty_for_popular_fallback(
        self, cache_store: CacheStore
    ) -> None:
        """인기 도서 반환 시 reasons는 빈 딕셔너리이다."""
        cache_store.set_popular_books(_make_popular_books(5))
        handler = FallbackHandler(cache_store=cache_store)

        response = handler.handle("user_reasons", FallbackReason.CACHE_MISS)

        assert response.reasons == {}


# ---------------------------------------------------------------------------
# Level-3: 인메모리 LRU 캐시 (Redis 전체 장애 대비)
# ---------------------------------------------------------------------------


class TestInMemoryLRUCache:
    def test_falls_back_to_inmemory_when_redis_unavailable(self) -> None:
        """Redis가 완전히 다운되어 있어도 인메모리 LRU 캐시로 응답한다."""

        class _BrokenRedis:
            def get(self, key: str) -> None:
                raise ConnectionError("Redis 연결 실패")

            def setex(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

            def delete(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

            def rename(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

        broken_store = CacheStore(_BrokenRedis())  # type: ignore[arg-type]
        handler = FallbackHandler(cache_store=broken_store)

        # 인메모리 캐시에 미리 데이터 삽입
        handler._inmemory_popular = _make_popular_books(5)

        response = handler.handle("user_redis_down", FallbackReason.INFRA_FAILURE)

        assert response.source == "fallback_popular"
        assert len(response.books) == 5

    def test_popular_books_fn_updates_inmemory_cache(
        self, cache_store: CacheStore
    ) -> None:
        """popular_books_fn 호출 시 인메모리 캐시가 갱신된다."""
        books = _make_popular_books(7)
        handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: books,
        )

        handler._get_popular_books()

        assert handler._inmemory_popular is not None
        assert len(handler._inmemory_popular) == 7

    def test_redis_success_updates_inmemory_cache(
        self, cache_store: CacheStore
    ) -> None:
        """Redis에서 인기 도서를 성공적으로 조회하면 인메모리 캐시가 갱신된다."""
        books = _make_popular_books(8)
        cache_store.set_popular_books(books)
        handler = FallbackHandler(cache_store=cache_store)

        handler._get_popular_books()

        assert handler._inmemory_popular is not None
        assert len(handler._inmemory_popular) == 8

    def test_inmemory_cache_capped_at_100(self, cache_store: CacheStore) -> None:
        """인메모리 캐시는 최대 100건까지만 보관한다."""
        books = _make_popular_books(150)
        handler = FallbackHandler(
            cache_store=cache_store,
            popular_books_fn=lambda: books,
        )

        result = handler._get_popular_books()

        assert len(result) == 100
        assert handler._inmemory_popular is not None
        assert len(handler._inmemory_popular) == 100

    def test_returns_empty_list_when_all_sources_fail(self) -> None:
        """모든 소스가 실패하면 빈 리스트를 반환한다."""

        class _BrokenRedis:
            def get(self, key: str) -> None:
                raise ConnectionError("Redis 연결 실패")

        broken_store = CacheStore(_BrokenRedis())  # type: ignore[arg-type]
        handler = FallbackHandler(
            cache_store=broken_store,
            popular_books_fn=lambda: [],
        )
        handler._inmemory_popular = None  # 인메모리도 비어 있음

        result = handler._get_popular_books()

        assert result == []


# ---------------------------------------------------------------------------
# 응답 시간 200ms 이내 (Requirement 8.5)
# ---------------------------------------------------------------------------


class TestResponseTimeWithinLimit:
    def test_prev_cache_response_within_200ms(
        self, cache_store: CacheStore, handler: FallbackHandler
    ) -> None:
        """전날 캐시 경로의 응답 시간이 200ms 이내여야 한다."""
        cached_v1 = _make_cached_rec("user_latency_1")
        cache_store.set("user_latency_1", cached_v1)
        cached_v2 = _make_cached_rec("user_latency_1")
        cache_store.set("user_latency_1", cached_v2)

        start = time.monotonic()
        handler.handle("user_latency_1", FallbackReason.CACHE_MISS)
        elapsed_ms = (time.monotonic() - start) * 1000

        assert elapsed_ms < 200, f"응답 시간 초과: {elapsed_ms:.1f}ms"

    def test_popular_books_response_within_200ms(self, cache_store: CacheStore) -> None:
        """인기 도서 경로의 응답 시간이 200ms 이내여야 한다."""
        cache_store.set_popular_books(_make_popular_books(100))
        handler = FallbackHandler(cache_store=cache_store)

        start = time.monotonic()
        handler.handle("user_latency_2", FallbackReason.CACHE_MISS)
        elapsed_ms = (time.monotonic() - start) * 1000

        assert elapsed_ms < 200, f"응답 시간 초과: {elapsed_ms:.1f}ms"

    def test_inmemory_fallback_response_within_200ms(self) -> None:
        """인메모리 LRU 캐시 경로의 응답 시간이 200ms 이내여야 한다."""

        class _BrokenRedis:
            def get(self, key: str) -> None:
                raise ConnectionError("Redis 연결 실패")

        broken_store = CacheStore(_BrokenRedis())  # type: ignore[arg-type]
        handler = FallbackHandler(cache_store=broken_store)
        handler._inmemory_popular = _make_popular_books(100)

        start = time.monotonic()
        handler.handle("user_latency_3", FallbackReason.INFRA_FAILURE)
        elapsed_ms = (time.monotonic() - start) * 1000

        assert elapsed_ms < 200, f"응답 시간 초과: {elapsed_ms:.1f}ms"


# ---------------------------------------------------------------------------
# 모니터링 로그 기록 (Requirement 8.4)
# ---------------------------------------------------------------------------


class TestMonitoringLog:
    def test_popular_fallback_logs_warning(
        self, cache_store: CacheStore, caplog: pytest.LogCaptureFixture
    ) -> None:
        """표준 목록 반환 시 MONITORING 경고 로그가 기록된다."""
        cache_store.set_popular_books(_make_popular_books(3))
        handler = FallbackHandler(cache_store=cache_store)

        with caplog.at_level(logging.WARNING, logger="src.serving.fallback"):
            handler.handle("monitor_user", FallbackReason.BATCH_FAILURE)

        monitoring_logs = [
            r.message for r in caplog.records if "[MONITORING]" in r.message
        ]
        assert len(monitoring_logs) >= 1
        assert "fallback_popular" in monitoring_logs[0]
        assert "monitor_user" in monitoring_logs[0]

    def test_prev_cache_does_not_log_monitoring(
        self, cache_store: CacheStore, caplog: pytest.LogCaptureFixture
    ) -> None:
        """전날 캐시 반환 시 MONITORING 로그가 기록되지 않는다."""
        cached_v1 = _make_cached_rec("user_no_monitor")
        cache_store.set("user_no_monitor", cached_v1)
        cached_v2 = _make_cached_rec("user_no_monitor")
        cache_store.set("user_no_monitor", cached_v2)
        handler = FallbackHandler(cache_store=cache_store)

        with caplog.at_level(logging.WARNING, logger="src.serving.fallback"):
            handler.handle("user_no_monitor", FallbackReason.CACHE_MISS)

        monitoring_logs = [
            r.message for r in caplog.records if "[MONITORING]" in r.message
        ]
        assert len(monitoring_logs) == 0

    def test_popular_fallback_logs_reason(
        self, cache_store: CacheStore, caplog: pytest.LogCaptureFixture
    ) -> None:
        """모니터링 로그에 FallbackReason이 포함된다."""
        cache_store.set_popular_books(_make_popular_books(2))
        handler = FallbackHandler(cache_store=cache_store)

        with caplog.at_level(logging.WARNING, logger="src.serving.fallback"):
            handler.handle("user_reason_log", FallbackReason.INFRA_FAILURE)

        monitoring_logs = [
            r.message for r in caplog.records if "[MONITORING]" in r.message
        ]
        assert any("INFRA_FAILURE" in msg for msg in monitoring_logs)


# ---------------------------------------------------------------------------
# is_fallback 플래그
# ---------------------------------------------------------------------------


class TestIsFallbackFlag:
    def test_prev_cache_sets_is_fallback_true(
        self, cache_store: CacheStore, handler: FallbackHandler
    ) -> None:
        """전날 캐시 반환 시 is_fallback=True이다."""
        cached_v1 = _make_cached_rec("user_flag_1")
        cache_store.set("user_flag_1", cached_v1)
        cached_v2 = _make_cached_rec("user_flag_1")
        cache_store.set("user_flag_1", cached_v2)

        response = handler.handle("user_flag_1", FallbackReason.CACHE_MISS)

        assert response.is_fallback is True

    def test_popular_books_sets_is_fallback_true(self, cache_store: CacheStore) -> None:
        """인기 도서 반환 시 is_fallback=True이다."""
        cache_store.set_popular_books(_make_popular_books(3))
        handler = FallbackHandler(cache_store=cache_store)

        response = handler.handle("user_flag_2", FallbackReason.BATCH_FAILURE)

        assert response.is_fallback is True


# ---------------------------------------------------------------------------
# CacheStoreError 처리 — Level-1 실패 시 Level-2로 넘어가는지 확인
# ---------------------------------------------------------------------------


class TestCacheStoreErrorHandling:
    def test_prev_cache_error_falls_through_to_popular(self) -> None:
        """CacheStoreError 발생 시 Level-2(인기 도서)로 폴백한다."""

        class _BrokenPrevRedis:
            """get()이 항상 예외를 던지는 Redis mock."""

            def get(self, key: str) -> None:
                raise ConnectionError("Redis 연결 실패")

        broken_store = CacheStore(_BrokenPrevRedis())  # type: ignore[arg-type]
        popular_books = _make_popular_books(5)
        handler = FallbackHandler(
            cache_store=broken_store,
            popular_books_fn=lambda: popular_books,
        )

        response = handler.handle("user_broken", FallbackReason.INFRA_FAILURE)

        assert response.source == "fallback_popular"
        assert len(response.books) == 5

    def test_level1_error_still_returns_valid_response(self) -> None:
        """Level-1 Redis 오류에도 항상 유효한 응답이 반환된다."""

        class _BrokenPrevRedis:
            def get(self, key: str) -> None:
                raise RuntimeError("예상치 못한 오류")

        broken_store = CacheStore(_BrokenPrevRedis())  # type: ignore[arg-type]
        handler = FallbackHandler(
            cache_store=broken_store,
            popular_books_fn=lambda: _make_popular_books(3),
        )

        response = handler.handle("user_unexpected", FallbackReason.CACHE_MISS)

        assert response is not None
        assert response.user_id == "user_unexpected"
        assert response.is_fallback is True


# ---------------------------------------------------------------------------
# FallbackReason Enum 기본 검증
# ---------------------------------------------------------------------------


class TestFallbackReasonEnum:
    def test_all_reasons_are_string_enum(self) -> None:
        """모든 FallbackReason 값이 문자열 Enum이다."""
        for reason in FallbackReason:
            assert isinstance(reason.value, str)

    def test_reason_values(self) -> None:
        """FallbackReason 값이 올바르게 정의되어 있다."""
        assert FallbackReason.CACHE_MISS == "CACHE_MISS"
        assert FallbackReason.BATCH_FAILURE == "BATCH_FAILURE"
        assert FallbackReason.INFRA_FAILURE == "INFRA_FAILURE"
