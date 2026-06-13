"""Property-Based Tests for Signal_Collector — 독서 중간 신호 수집 라운드 트립.

**Validates: Requirements 2.1**

Property 3: 독서 중간 신호 수집 라운드 트립
  - (user_id, book_id, page_number) 조합에 대해 `collect_page_exit()` 호출 후
    `get_signals()`로 조회하면 해당 신호가 결과 목록에 포함되는지 검증한다.
  - fakeredis로 Redis를 모킹한다.
"""

from __future__ import annotations

import fakeredis
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis import HealthCheck

from src.signals.collector import SignalCollector


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# user_id / book_id: 비어 있지 않은 텍스트 (Redis key safe)
_text_ids = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_"
    ),
    min_size=1,
    max_size=64,
)

# page_number: 1 이상 10,000 이하 (실제 도서 범위)
_page_numbers = st.integers(min_value=1, max_value=10_000)


# ---------------------------------------------------------------------------
# Property 3: 독서 중간 신호 수집 라운드 트립
# ---------------------------------------------------------------------------


@given(
    user_id=_text_ids,
    book_id=_text_ids,
    page_number=_page_numbers,
)
@settings(max_examples=20, deadline=None)
def test_property3_page_exit_signal_round_trip(
    user_id: str,
    book_id: str,
    page_number: int,
) -> None:
    """**Validates: Requirements 2.1**

    Property 3: (user_id, book_id, page_number) 조합에 대해
    collect_page_exit() 신호 수집 후 get_signals()로 조회하면
    해당 신호가 결과 목록에 포함되어야 한다.
    """
    fake_redis = fakeredis.FakeRedis()
    collector = SignalCollector(redis_client=fake_redis)

    # 신호 수집
    collector.collect_page_exit(user_id=user_id, book_id=book_id, page=page_number)

    # 조회
    signals = collector.get_signals(user_id=user_id)

    # 수집한 신호가 결과에 포함되어야 한다
    assert len(signals) >= 1, (
        f"신호가 조회되지 않음: user_id={user_id!r}, book_id={book_id!r}, "
        f"page_number={page_number}"
    )

    # 해당 신호의 내용이 보존되어야 한다
    matching = [
        s
        for s in signals
        if s.user_id == user_id
        and s.book_id == book_id
        and s.event_type == "page_exit"
        and s.page_number == page_number
    ]
    assert len(matching) >= 1, (
        f"수집한 신호와 일치하는 항목 없음: user_id={user_id!r}, "
        f"book_id={book_id!r}, page_number={page_number}, "
        f"signals={signals}"
    )


@given(
    user_id=_text_ids,
    other_user_id=_text_ids,
    book_id=_text_ids,
    page_number=_page_numbers,
)
@settings(max_examples=20, deadline=None)
def test_property3_get_signals_isolation(
    user_id: str,
    other_user_id: str,
    book_id: str,
    page_number: int,
) -> None:
    """**Validates: Requirements 2.1**

    Property 3 (격리 보장): 다른 user_id의 신호는 조회 결과에 포함되지 않아야 한다.
    user_id != other_user_id 일 때, other_user_id 신호는 user_id 조회에 나타나지 않는다.
    """
    # user_id와 other_user_id가 동일하면 격리 검증이 불가하므로 스킵
    if user_id == other_user_id:
        return

    fake_redis = fakeredis.FakeRedis()
    collector = SignalCollector(redis_client=fake_redis)

    # other_user_id 신호만 수집
    collector.collect_page_exit(
        user_id=other_user_id, book_id=book_id, page=page_number
    )

    # user_id로 조회
    signals = collector.get_signals(user_id=user_id)

    # user_id의 신호가 없으므로 빈 리스트여야 한다
    assert signals == [], (
        f"다른 유저 신호가 섞임: query_user={user_id!r}, "
        f"other_user={other_user_id!r}, signals={signals}"
    )
