"""CacheStore 단위 테스트.

fakeredis를 사용하여 Redis 없이 테스트한다.
"""

from __future__ import annotations

import pytest
import fakeredis

from datetime import datetime, timezone

from src.cache.store import (
    CacheStore,
    _TTL_CURRENT_SECONDS,
    _TTL_PREV_SECONDS,
    _TTL_POPULAR_SECONDS,
)
from src.errors import CacheStoreError
from src.models import (
    CachedRecommendation,
    RecommendedBook,
    RecommendationResult,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# 픽스처 헬퍼
# ---------------------------------------------------------------------------


def _make_book(rank: int = 1) -> RecommendedBook:
    return RecommendedBook(
        book_id=f"book_{rank}",
        title=f"책 제목 {rank}",
        author=f"작가 {rank}",
        estimated_reading_hours=3.0,
        engagement_score=0.9,
        recommendation_rank=rank,
        total_pages=200,
        genre="소설",
    )


def _make_cached(user_id: str = "user_01") -> CachedRecommendation:
    now = datetime(2024, 6, 1, 0, 0, 0)
    result = RecommendationResult(
        user_id=user_id,
        risk_level=RiskLevel.HIGH,
        strategy="high_risk",
        books=[_make_book(1), _make_book(2)],
        generated_at=now,
    )
    return CachedRecommendation(
        user_id=user_id,
        result=result,
        reasons={"book_1": "완독하기 좋은 분량이에요.", "book_2": "몰입도가 높아요."},
        ab_group="exaone",
        cached_at=now,
        expires_at=now,
    )


@pytest.fixture()
def store() -> CacheStore:
    """fakeredis 기반 CacheStore 픽스처."""
    client = fakeredis.FakeRedis()
    return CacheStore(client)


# ---------------------------------------------------------------------------
# set / get 라운드 트립
# ---------------------------------------------------------------------------


class TestSetGet:
    def test_set_and_get_returns_same_data(self, store: CacheStore) -> None:
        """set() 후 get()으로 조회하면 동일한 데이터가 반환된다."""
        cached = _make_cached("user_01")
        store.set("user_01", cached)

        result = store.get("user_01")

        assert result is not None
        assert result.user_id == "user_01"
        assert result.ab_group == "exaone"
        assert result.result.strategy == "high_risk"
        assert result.result.risk_level == RiskLevel.HIGH
        assert len(result.result.books) == 2
        assert result.reasons["book_1"] == "완독하기 좋은 분량이에요."

    def test_get_returns_none_on_cache_miss(self, store: CacheStore) -> None:
        """캐시가 없으면 get()은 None을 반환한다."""
        assert store.get("nonexistent_user") is None

    def test_get_preserves_book_fields(self, store: CacheStore) -> None:
        """직렬화/역직렬화 후 RecommendedBook 필드가 보존된다."""
        cached = _make_cached("user_02")
        store.set("user_02", cached)

        result = store.get("user_02")
        assert result is not None

        book = result.result.books[0]
        assert book.book_id == "book_1"
        assert book.title == "책 제목 1"
        assert book.engagement_score == pytest.approx(0.9)
        assert book.total_pages == 200
        assert book.genre == "소설"

    def test_set_overwrites_existing_cache(self, store: CacheStore) -> None:
        """동일 user_id로 두 번 set()하면 최신 데이터가 반환된다."""
        cached_v1 = _make_cached("user_03")
        store.set("user_03", cached_v1)

        # 두 번째 저장 — ab_group 변경
        now = datetime(2024, 6, 2, 0, 0, 0)
        result2 = RecommendationResult(
            user_id="user_03",
            risk_level=RiskLevel.LOW,
            strategy="low_risk",
            books=[_make_book(3)],
            generated_at=now,
        )
        cached_v2 = CachedRecommendation(
            user_id="user_03",
            result=result2,
            reasons={"book_3": "취향에 맞아요."},
            ab_group="llama",
            cached_at=now,
            expires_at=now,
        )
        store.set("user_03", cached_v2)

        result = store.get("user_03")
        assert result is not None
        assert result.ab_group == "llama"
        assert result.result.strategy == "low_risk"


# ---------------------------------------------------------------------------
# 원자적 교체 — prev 키 생성 확인
# ---------------------------------------------------------------------------


class TestAtomicSwap:
    def test_first_set_creates_current_key(self, store: CacheStore) -> None:
        """첫 번째 set()은 current 키를 생성한다."""
        cached = _make_cached("user_10")
        store.set("user_10", cached)

        assert store.get("user_10") is not None
        assert store.get_previous_day("user_10") is None

    def test_second_set_promotes_current_to_prev(self, store: CacheStore) -> None:
        """두 번째 set()은 기존 current를 prev로 이동하고 새 current를 생성한다."""
        cached_v1 = _make_cached("user_11")
        store.set("user_11", cached_v1)

        # 새로운 데이터
        now = datetime(2024, 6, 2, 0, 0, 0)
        result2 = RecommendationResult(
            user_id="user_11",
            risk_level=RiskLevel.LOW,
            strategy="low_risk",
            books=[_make_book(5)],
            generated_at=now,
        )
        cached_v2 = CachedRecommendation(
            user_id="user_11",
            result=result2,
            reasons={},
            ab_group="llama",
            cached_at=now,
            expires_at=now,
        )
        store.set("user_11", cached_v2)

        current = store.get("user_11")
        prev = store.get_previous_day("user_11")

        assert current is not None
        assert current.ab_group == "llama"  # 최신

        assert prev is not None
        assert prev.ab_group == "exaone"  # 이전


# ---------------------------------------------------------------------------
# get_previous_day
# ---------------------------------------------------------------------------


class TestGetPreviousDay:
    def test_get_previous_day_returns_none_when_no_prev(
        self, store: CacheStore
    ) -> None:
        """prev 캐시가 없으면 None을 반환한다."""
        assert store.get_previous_day("no_prev_user") is None

    def test_get_previous_day_preserves_data(self, store: CacheStore) -> None:
        """prev 캐시의 데이터가 정확히 보존된다."""
        cached_v1 = _make_cached("user_20")
        store.set("user_20", cached_v1)

        now2 = datetime(2024, 6, 2, 0, 0, 0)
        result2 = RecommendationResult(
            user_id="user_20",
            risk_level=RiskLevel.LOW,
            strategy="low_risk",
            books=[_make_book(9)],
            generated_at=now2,
        )
        cached_v2 = CachedRecommendation(
            user_id="user_20",
            result=result2,
            reasons={},
            ab_group="llama",
            cached_at=now2,
            expires_at=now2,
        )
        store.set("user_20", cached_v2)

        prev = store.get_previous_day("user_20")
        assert prev is not None
        assert prev.result.strategy == "high_risk"
        assert len(prev.result.books) == 2


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


class TestDelete:
    def test_delete_removes_current_and_prev(self, store: CacheStore) -> None:
        """delete()는 current와 prev 키를 모두 삭제한다."""
        cached_v1 = _make_cached("user_30")
        store.set("user_30", cached_v1)

        # prev 생성
        now2 = datetime(2024, 6, 2, 0, 0, 0)
        result2 = RecommendationResult(
            user_id="user_30",
            risk_level=RiskLevel.LOW,
            strategy="low_risk",
            books=[_make_book(2)],
            generated_at=now2,
        )
        cached_v2 = CachedRecommendation(
            user_id="user_30",
            result=result2,
            reasons={},
            ab_group="llama",
            cached_at=now2,
            expires_at=now2,
        )
        store.set("user_30", cached_v2)

        store.delete("user_30")

        assert store.get("user_30") is None
        assert store.get_previous_day("user_30") is None

    def test_delete_nonexistent_does_not_raise(self, store: CacheStore) -> None:
        """존재하지 않는 유저를 delete()해도 예외가 발생하지 않는다."""
        store.delete("ghost_user")  # 예외 없이 통과


# ---------------------------------------------------------------------------
# 인기 도서 표준 목록
# ---------------------------------------------------------------------------


class TestPopularBooks:
    def test_set_and_get_popular_books(self, store: CacheStore) -> None:
        """set_popular_books() 후 get_popular_books()로 동일 데이터를 조회한다."""
        books = [_make_book(i) for i in range(1, 6)]
        store.set_popular_books(books)

        result = store.get_popular_books()
        assert result is not None
        assert len(result) == 5
        assert result[0].book_id == "book_1"
        assert result[4].book_id == "book_5"

    def test_get_popular_books_returns_none_on_miss(self, store: CacheStore) -> None:
        """인기 도서 캐시가 없으면 None을 반환한다."""
        assert store.get_popular_books() is None

    def test_set_popular_books_overwrites(self, store: CacheStore) -> None:
        """두 번 set_popular_books()하면 최신 데이터가 반환된다."""
        store.set_popular_books([_make_book(1)])
        store.set_popular_books([_make_book(10), _make_book(11)])

        result = store.get_popular_books()
        assert result is not None
        assert len(result) == 2
        assert result[0].book_id == "book_10"

    def test_popular_books_preserves_fields(self, store: CacheStore) -> None:
        """직렬화/역직렬화 후 RecommendedBook 필드가 보존된다."""
        book = _make_book(99)
        store.set_popular_books([book])

        result = store.get_popular_books()
        assert result is not None
        assert result[0].book_id == "book_99"
        assert result[0].engagement_score == pytest.approx(0.9)
        assert result[0].total_pages == 200


# ---------------------------------------------------------------------------
# CacheStoreError 발생 확인
# ---------------------------------------------------------------------------


class TestCacheStoreError:
    def test_get_raises_cache_store_error_on_redis_failure(self) -> None:
        """Redis 오류 발생 시 CacheStoreError가 raise된다."""

        class _BrokenRedis:
            def get(self, key: str) -> None:
                raise ConnectionError("Redis 연결 실패")

            def setex(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

            def delete(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

        store = CacheStore(_BrokenRedis())  # type: ignore[arg-type]

        with pytest.raises(CacheStoreError):
            store.get("any_user")

    def test_set_raises_cache_store_error_on_redis_failure(self) -> None:
        """Redis setex 오류 발생 시 CacheStoreError가 raise된다."""

        class _BrokenRedis:
            def setex(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

            def rename(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

        store = CacheStore(_BrokenRedis())  # type: ignore[arg-type]
        cached = _make_cached("user_err")

        with pytest.raises(CacheStoreError):
            store.set("user_err", cached)

    def test_delete_raises_cache_store_error_on_redis_failure(self) -> None:
        """Redis delete 오류 발생 시 CacheStoreError가 raise된다."""

        class _BrokenRedis:
            def delete(self, *a, **kw) -> None:
                raise ConnectionError("Redis 연결 실패")

        store = CacheStore(_BrokenRedis())  # type: ignore[arg-type]

        with pytest.raises(CacheStoreError):
            store.delete("user_err")
