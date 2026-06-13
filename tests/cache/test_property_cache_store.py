"""Property 12: 배치 결과 캐시 저장 라운드 트립.

**Validates: Requirements 7.2**

임의의 CachedRecommendation에 대해 CacheStore.set() 후 동일 user_id로
get()을 호출하면 저장된 결과와 동일한 내용이 반환되는지 검증한다.
데이터 손실 또는 변형 없이 직렬화 → 역직렬화가 완전히 라운드 트립되어야 한다.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

import fakeredis
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from src.cache.store import CacheStore
from src.models import (
    CachedRecommendation,
    RecommendedBook,
    RecommendationResult,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# Hypothesis 전략(Strategy) 정의
# ---------------------------------------------------------------------------

# user_id: 비어있지 않은 안전한 ASCII 문자열 (Redis 키에 삽입되므로 제어문자 제외)
user_id_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="-_",
    ),
    min_size=1,
    max_size=50,
)

# book_id: 비어있지 않은 안전한 문자열
book_id_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="-_",
    ),
    min_size=1,
    max_size=30,
)

# datetime: 직렬화/역직렬화가 가능한 범위 내 datetime (마이크로초 포함, UTC naive)
datetime_strategy = st.datetimes(
    min_value=datetime(2000, 1, 1),
    max_value=datetime(2099, 12, 31, 23, 59, 59),
).map(lambda dt: dt.replace(microsecond=0))  # 마이크로초 제거로 isoformat 비교 단순화

# RecommendedBook 전략
recommended_book_strategy = st.builds(
    RecommendedBook,
    book_id=book_id_strategy,
    title=st.text(min_size=1, max_size=100),
    author=st.text(min_size=1, max_size=50),
    estimated_reading_hours=st.floats(
        min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    engagement_score=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    recommendation_rank=st.integers(min_value=1, max_value=100),
    total_pages=st.integers(min_value=1, max_value=5000),
    genre=st.one_of(
        st.none(),
        st.sampled_from(["소설", "에세이", "자기계발", "과학", "역사", "판타지", "SF"]),
    ),
)


# RecommendationResult 전략
@st.composite
def recommendation_result_strategy(
    draw: st.DrawFn, user_id: str
) -> RecommendationResult:
    books = draw(st.lists(recommended_book_strategy, min_size=0, max_size=10))
    risk_level = draw(st.sampled_from(list(RiskLevel)))
    strategy = draw(
        st.sampled_from(["high_risk", "low_risk", "cold_start", "fallback"])
    )
    generated_at = draw(datetime_strategy)
    return RecommendationResult(
        user_id=user_id,
        risk_level=risk_level,
        strategy=strategy,
        books=books,
        generated_at=generated_at,
    )


@st.composite
def cached_recommendation_strategy(draw: st.DrawFn) -> CachedRecommendation:
    user_id = draw(user_id_strategy)
    result = draw(recommendation_result_strategy(user_id))

    # reasons: book_id별 추천 사유 (도서가 있을 때만 생성)
    reasons: dict[str, str] = {}
    for book in result.books:
        reason = draw(st.text(min_size=0, max_size=200))
        reasons[book.book_id] = reason

    ab_group = draw(st.sampled_from(["exaone", "llama", "control", "experiment"]))
    cached_at = draw(datetime_strategy)
    expires_at = draw(datetime_strategy)

    return CachedRecommendation(
        user_id=user_id,
        result=result,
        reasons=reasons,
        ab_group=ab_group,
        cached_at=cached_at,
        expires_at=expires_at,
    )


# ---------------------------------------------------------------------------
# Property 12: 배치 결과 캐시 저장 라운드 트립
# ---------------------------------------------------------------------------


@given(cached=cached_recommendation_strategy())
@settings(max_examples=20)
@pytest.mark.pbt
def test_cache_store_round_trip(cached: CachedRecommendation) -> None:
    """**Validates: Requirements 7.2**

    임의의 CachedRecommendation에 대해 CacheStore.set() 후 동일 user_id로
    get()을 호출하면 저장된 결과와 동일한 내용이 반환된다.
    데이터 손실/변형 없이 직렬화 → 역직렬화가 완전히 라운드 트립되어야 한다.
    """
    client = fakeredis.FakeRedis()
    store = CacheStore(client)

    user_id = cached.user_id

    # set() 후 get() 라운드 트립
    store.set(user_id, cached)
    retrieved = store.get(user_id)

    # 반드시 결과가 존재해야 한다
    assert retrieved is not None, f"get()이 None을 반환했다: user_id={user_id!r}"

    # user_id 보존
    assert retrieved.user_id == cached.user_id

    # ab_group 보존
    assert retrieved.ab_group == cached.ab_group

    # reasons 보존
    assert retrieved.reasons == cached.reasons

    # cached_at 보존
    assert retrieved.cached_at == cached.cached_at

    # expires_at 보존
    assert retrieved.expires_at == cached.expires_at

    # result.user_id 보존
    assert retrieved.result.user_id == cached.result.user_id

    # result.risk_level 보존
    assert retrieved.result.risk_level == cached.result.risk_level

    # result.strategy 보존
    assert retrieved.result.strategy == cached.result.strategy

    # result.generated_at 보존
    assert retrieved.result.generated_at == cached.result.generated_at

    # result.books 수 보존
    assert len(retrieved.result.books) == len(cached.result.books)

    # 각 도서 필드 보존
    for original_book, retrieved_book in zip(
        cached.result.books, retrieved.result.books
    ):
        assert retrieved_book.book_id == original_book.book_id
        assert retrieved_book.title == original_book.title
        assert retrieved_book.author == original_book.author
        assert retrieved_book.estimated_reading_hours == pytest.approx(
            original_book.estimated_reading_hours, abs=1e-9
        )
        assert retrieved_book.engagement_score == pytest.approx(
            original_book.engagement_score, abs=1e-9
        )
        assert retrieved_book.recommendation_rank == original_book.recommendation_rank
        assert retrieved_book.total_pages == original_book.total_pages
        assert retrieved_book.genre == original_book.genre
