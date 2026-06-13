"""Cache_Store: Redis 기반 추천 결과 캐시 저장소.

Requirements: 7.2

Redis 키 네이밍 규칙:
- rec:{user_id}:current  — 오늘 배치 결과 (TTL: 36h)
- rec:{user_id}:prev     — 전날 배치 결과  (TTL: 60h)
- rec:{user_id}:new      — 원자적 교체용 임시 키
- global:popular_recs    — 인기 도서 표준 목록 (TTL: 6h)

원자적 캐시 교체:
  1. SETEX rec:{user_id}:new  (새 데이터)
  2. RENAME rec:{user_id}:current → rec:{user_id}:prev
  3. RENAME rec:{user_id}:new     → rec:{user_id}:current
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from src.errors import CacheStoreError
from src.models import (
    CachedRecommendation,
    RecommendedBook,
    RecommendationResult,
    RiskLevel,
)

if TYPE_CHECKING:
    import redis as redis_module

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TTL 상수
# ---------------------------------------------------------------------------

_TTL_CURRENT_SECONDS: int = 36 * 3600  # 36시간
_TTL_PREV_SECONDS: int = 60 * 3600  # 60시간
_TTL_POPULAR_SECONDS: int = 6 * 3600  # 6시간


# ---------------------------------------------------------------------------
# JSON 직렬화 / 역직렬화 헬퍼
# ---------------------------------------------------------------------------


def _serialize(obj: CachedRecommendation) -> str:
    """CachedRecommendation → JSON 문자열."""

    def _default(o: object) -> object:
        if isinstance(o, datetime):
            return o.isoformat()
        if isinstance(o, RiskLevel):
            return o.value
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    return json.dumps(asdict(obj), default=_default, ensure_ascii=False)


def _deserialize(raw: str) -> CachedRecommendation:
    """JSON 문자열 → CachedRecommendation."""
    data = json.loads(raw)

    # RecommendedBook 리스트 복원
    books = [
        RecommendedBook(
            book_id=b["book_id"],
            title=b["title"],
            author=b["author"],
            estimated_reading_hours=b["estimated_reading_hours"],
            engagement_score=b["engagement_score"],
            recommendation_rank=b["recommendation_rank"],
            total_pages=b.get("total_pages", 0),
            genre=b.get("genre"),
        )
        for b in data["result"]["books"]
    ]

    result = RecommendationResult(
        user_id=data["result"]["user_id"],
        risk_level=RiskLevel(data["result"]["risk_level"]),
        strategy=data["result"]["strategy"],
        books=books,
        generated_at=datetime.fromisoformat(data["result"]["generated_at"]),
    )

    return CachedRecommendation(
        user_id=data["user_id"],
        result=result,
        reasons=data["reasons"],
        ab_group=data["ab_group"],
        cached_at=datetime.fromisoformat(data["cached_at"]),
        expires_at=datetime.fromisoformat(data["expires_at"]),
    )


def _serialize_books(books: list[RecommendedBook]) -> str:
    """RecommendedBook 리스트 → JSON 문자열."""

    def _default(o: object) -> object:
        if isinstance(o, datetime):
            return o.isoformat()
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    return json.dumps([asdict(b) for b in books], default=_default, ensure_ascii=False)


def _deserialize_books(raw: str) -> list[RecommendedBook]:
    """JSON 문자열 → RecommendedBook 리스트."""
    data = json.loads(raw)
    return [
        RecommendedBook(
            book_id=b["book_id"],
            title=b["title"],
            author=b["author"],
            estimated_reading_hours=b["estimated_reading_hours"],
            engagement_score=b["engagement_score"],
            recommendation_rank=b["recommendation_rank"],
            total_pages=b.get("total_pages", 0),
            genre=b.get("genre"),
        )
        for b in data
    ]


# ---------------------------------------------------------------------------
# CacheStore
# ---------------------------------------------------------------------------


class CacheStore:
    """Redis 기반 추천 결과 캐시 저장소.

    Parameters
    ----------
    redis_client:
        redis.Redis 또는 redis.sentinel.Sentinel.master_for() 결과.
        Sentinel 연결 시 호출 측에서 master 클라이언트를 전달한다.

        예시 (Sentinel):
            from redis.sentinel import Sentinel
            sentinel = Sentinel([("sentinel-host", 26379)], socket_timeout=0.1)
            master = sentinel.master_for("mymaster", socket_timeout=0.1)
            store = CacheStore(master)

        예시 (직접 연결):
            import redis
            client = redis.Redis(host="localhost", port=6379, db=0)
            store = CacheStore(client)
    """

    def __init__(self, redis_client: "redis_module.Redis") -> None:  # type: ignore[type-arg]
        self._redis = redis_client

    # ------------------------------------------------------------------
    # 키 네이밍 헬퍼
    # ------------------------------------------------------------------

    @staticmethod
    def _key_current(user_id: str) -> str:
        return f"rec:{user_id}:current"

    @staticmethod
    def _key_prev(user_id: str) -> str:
        return f"rec:{user_id}:prev"

    @staticmethod
    def _key_new(user_id: str) -> str:
        return f"rec:{user_id}:new"

    # ------------------------------------------------------------------
    # 공개 인터페이스
    # ------------------------------------------------------------------

    def set(
        self,
        user_id: str,
        data: CachedRecommendation,
        ttl_seconds: int = _TTL_CURRENT_SECONDS,
    ) -> None:
        """추천 결과를 원자적으로 교체하여 저장한다.

        원자적 교체 순서:
          1. SETEX rec:{user_id}:new      (새 데이터, ttl_seconds)
          2. RENAME rec:{user_id}:current → rec:{user_id}:prev  (없으면 skip)
          3. EXPIRE rec:{user_id}:prev    (_TTL_PREV_SECONDS)
          4. RENAME rec:{user_id}:new     → rec:{user_id}:current

        Raises
        ------
        CacheStoreError
            Redis 오류 발생 시. Serving_API/Batch_Processor가 잡아서
            Fallback_Handler를 활성화해야 한다.
        """
        try:
            payload = _serialize(data)
            key_new = self._key_new(user_id)
            key_current = self._key_current(user_id)
            key_prev = self._key_prev(user_id)

            # 1. 새 데이터를 임시 키에 저장
            self._redis.setex(key_new, ttl_seconds, payload)

            # 2. 기존 current → prev 로 이동 (current 가 없으면 RENAME 실패 → 무시)
            try:
                self._redis.rename(key_current, key_prev)
                self._redis.expire(key_prev, _TTL_PREV_SECONDS)
            except Exception:  # noqa: BLE001  # current 가 없을 때 발생하는 ResponseError 포함
                pass

            # 3. 새 데이터를 current 로 승격
            self._redis.rename(key_new, key_current)

        except CacheStoreError:
            raise
        except Exception as exc:
            logger.error("CacheStore.set() failed for user_id=%s: %s", user_id, exc)
            raise CacheStoreError(
                f"Failed to set cache for user_id={user_id}", cause=exc
            ) from exc

    def get(self, user_id: str) -> Optional[CachedRecommendation]:
        """오늘 배치 결과(`rec:{user_id}:current`)를 조회한다.

        Returns
        -------
        CachedRecommendation or None
            캐시 미스 시 None 반환.

        Raises
        ------
        CacheStoreError
            Redis 오류 발생 시.
        """
        try:
            raw = self._redis.get(self._key_current(user_id))
            if raw is None:
                return None
            return _deserialize(raw if isinstance(raw, str) else raw.decode("utf-8"))
        except CacheStoreError:
            raise
        except Exception as exc:
            logger.error("CacheStore.get() failed for user_id=%s: %s", user_id, exc)
            raise CacheStoreError(
                f"Failed to get cache for user_id={user_id}", cause=exc
            ) from exc

    def get_previous_day(self, user_id: str) -> Optional[CachedRecommendation]:
        """전날 배치 결과(`rec:{user_id}:prev`)를 조회한다.

        Fallback_Handler가 우선적으로 시도하는 계층이다.

        Returns
        -------
        CachedRecommendation or None
            전날 캐시가 없으면 None 반환.

        Raises
        ------
        CacheStoreError
            Redis 오류 발생 시.
        """
        try:
            raw = self._redis.get(self._key_prev(user_id))
            if raw is None:
                return None
            return _deserialize(raw if isinstance(raw, str) else raw.decode("utf-8"))
        except CacheStoreError:
            raise
        except Exception as exc:
            logger.error(
                "CacheStore.get_previous_day() failed for user_id=%s: %s", user_id, exc
            )
            raise CacheStoreError(
                f"Failed to get previous day cache for user_id={user_id}", cause=exc
            ) from exc

    def delete(self, user_id: str) -> None:
        """유저의 current/prev 캐시를 모두 삭제한다.

        Raises
        ------
        CacheStoreError
            Redis 오류 발생 시.
        """
        try:
            self._redis.delete(
                self._key_current(user_id),
                self._key_prev(user_id),
                self._key_new(user_id),  # 혹시 남아 있는 임시 키도 정리
            )
        except Exception as exc:
            logger.error("CacheStore.delete() failed for user_id=%s: %s", user_id, exc)
            raise CacheStoreError(
                f"Failed to delete cache for user_id={user_id}", cause=exc
            ) from exc

    # ------------------------------------------------------------------
    # 인기 도서 표준 목록 (global:popular_recs)
    # ------------------------------------------------------------------

    def set_popular_books(
        self,
        books: list[RecommendedBook],
        ttl: int = _TTL_POPULAR_SECONDS,
    ) -> None:
        """인기 도서 표준 목록을 `global:popular_recs` 키에 저장한다.

        Parameters
        ----------
        books:
            저장할 RecommendedBook 리스트.
        ttl:
            TTL(초). 기본값 6시간(21600초).

        Raises
        ------
        CacheStoreError
            Redis 오류 발생 시.
        """
        try:
            payload = _serialize_books(books)
            self._redis.setex("global:popular_recs", ttl, payload)
        except Exception as exc:
            logger.error("CacheStore.set_popular_books() failed: %s", exc)
            raise CacheStoreError(
                "Failed to set popular books cache", cause=exc
            ) from exc

    def get_popular_books(self) -> Optional[list[RecommendedBook]]:
        """인기 도서 표준 목록을 조회한다.

        Returns
        -------
        list[RecommendedBook] or None
            캐시 미스 시 None 반환.

        Raises
        ------
        CacheStoreError
            Redis 오류 발생 시.
        """
        try:
            raw = self._redis.get("global:popular_recs")
            if raw is None:
                return None
            return _deserialize_books(
                raw if isinstance(raw, str) else raw.decode("utf-8")
            )
        except CacheStoreError:
            raise
        except Exception as exc:
            logger.error("CacheStore.get_popular_books() failed: %s", exc)
            raise CacheStoreError(
                "Failed to get popular books cache", cause=exc
            ) from exc
