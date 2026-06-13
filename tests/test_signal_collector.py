"""SignalCollector 단위 테스트.

fakeredis를 사용하여 Redis 의존성을 격리한다.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import fakeredis
import pytest

from src.models import ReadingSignal
from src.signals.collector import SignalCollector, _deserialize, _serialize
from src.signals.speed import is_speed_drop


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    """독립적인 fakeredis 인스턴스."""
    return fakeredis.FakeRedis()


@pytest.fixture
def collector(fake_redis: fakeredis.FakeRedis) -> SignalCollector:
    return SignalCollector(redis_client=fake_redis)


@pytest.fixture
def now() -> datetime:
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# collect_page_exit 테스트
# ---------------------------------------------------------------------------


class TestCollectPageExit:
    def test_publishes_to_stream(
        self, collector: SignalCollector, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """페이지 이탈 신호가 Redis Streams에 발행되어야 한다."""
        collector.collect_page_exit("user-1", "book-1", page=42)

        entries = fake_redis.xrange("reading_signals", "-", "+")
        assert len(entries) == 1

    def test_correct_fields_stored(
        self, collector: SignalCollector, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """발행된 신호에 올바른 필드가 포함되어야 한다."""
        collector.collect_page_exit("user-1", "book-1", page=42)

        entries = fake_redis.xrange("reading_signals", "-", "+")
        _, fields = entries[0]
        decoded = {k.decode(): v.decode() for k, v in fields.items()}

        assert decoded["user_id"] == "user-1"
        assert decoded["book_id"] == "book-1"
        assert decoded["event_type"] == "page_exit"
        assert decoded["page_number"] == "42"

    def test_multiple_signals_accumulate(
        self, collector: SignalCollector, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """여러 신호가 순서대로 스트림에 쌓여야 한다."""
        collector.collect_page_exit("user-1", "book-1", page=10)
        collector.collect_page_exit("user-1", "book-1", page=20)
        collector.collect_page_exit("user-2", "book-2", page=5)

        entries = fake_redis.xrange("reading_signals", "-", "+")
        assert len(entries) == 3


# ---------------------------------------------------------------------------
# collect_speed_drop 테스트
# ---------------------------------------------------------------------------


class TestCollectSpeedDrop:
    def test_publishes_when_drop_exceeds_threshold(
        self, collector: SignalCollector, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """50% 이상 속도 감소 시 신호가 발행되어야 한다."""
        # current=20, avg=100 → 80% 감소 → True
        collector.collect_speed_drop(
            "user-1", "book-1", current_speed=20.0, avg_speed=100.0
        )

        entries = fake_redis.xrange("reading_signals", "-", "+")
        assert len(entries) == 1
        _, fields = entries[0]
        decoded = {k.decode(): v.decode() for k, v in fields.items()}
        assert decoded["event_type"] == "speed_drop"

    def test_no_publish_when_drop_below_threshold(
        self, collector: SignalCollector, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """50% 미만 속도 감소 시 신호가 발행되지 않아야 한다."""
        # current=60, avg=100 → 40% 감소 → False
        collector.collect_speed_drop(
            "user-1", "book-1", current_speed=60.0, avg_speed=100.0
        )

        entries = fake_redis.xrange("reading_signals", "-", "+")
        assert len(entries) == 0

    def test_exactly_50_percent_drop_not_published(
        self, collector: SignalCollector, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """정확히 50% 감소(current/avg == 0.5)는 임계값 미달로 발행되지 않아야 한다."""
        # current=50, avg=100 → 50% 감소 → current/avg = 0.5 (< 0.5 이 아님)
        collector.collect_speed_drop(
            "user-1", "book-1", current_speed=50.0, avg_speed=100.0
        )

        entries = fake_redis.xrange("reading_signals", "-", "+")
        assert len(entries) == 0


# ---------------------------------------------------------------------------
# collect_session 테스트
# ---------------------------------------------------------------------------


class TestCollectSession:
    def test_publishes_session_signal(
        self, collector: SignalCollector, fake_redis: fakeredis.FakeRedis, now: datetime
    ) -> None:
        """세션 신호가 Redis Streams에 발행되어야 한다."""
        from datetime import timedelta

        start = now
        end = now + timedelta(minutes=30)
        collector.collect_session("user-1", "book-1", start=start, end=end)

        entries = fake_redis.xrange("reading_signals", "-", "+")
        assert len(entries) == 1
        _, fields = entries[0]
        decoded = {k.decode(): v.decode() for k, v in fields.items()}

        assert decoded["event_type"] == "session_end"
        assert decoded["session_start"] == start.isoformat()
        assert decoded["session_end"] == end.isoformat()


# ---------------------------------------------------------------------------
# get_signals 테스트
# ---------------------------------------------------------------------------


class TestGetSignals:
    def test_returns_signals_for_user(self, collector: SignalCollector) -> None:
        """수집된 신호가 get_signals()로 조회되어야 한다."""
        collector.collect_page_exit("user-1", "book-1", page=10)
        collector.collect_page_exit("user-1", "book-2", page=20)
        collector.collect_page_exit("user-2", "book-3", page=30)

        signals = collector.get_signals("user-1")

        assert len(signals) == 2
        assert all(s.user_id == "user-1" for s in signals)

    def test_returns_empty_for_unknown_user(self, collector: SignalCollector) -> None:
        """없는 유저에 대해 빈 리스트를 반환해야 한다."""
        collector.collect_page_exit("user-1", "book-1", page=10)

        signals = collector.get_signals("user-999")

        assert signals == []

    def test_signal_roundtrip_preserves_data(self, collector: SignalCollector) -> None:
        """수집 후 조회 시 신호 데이터가 보존되어야 한다."""
        collector.collect_page_exit("user-1", "book-42", page=77)

        signals = collector.get_signals("user-1")

        assert len(signals) == 1
        sig = signals[0]
        assert sig.user_id == "user-1"
        assert sig.book_id == "book-42"
        assert sig.event_type == "page_exit"
        assert sig.page_number == 77

    def test_returns_empty_on_redis_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Redis 오류 발생 시 빈 리스트를 반환하고 오류를 로깅해야 한다."""
        import redis as redis_lib

        class ErrorRedis:
            def xrange(self, *args, **kwargs):  # noqa: ANN001
                raise redis_lib.RedisError("connection refused")

        collector = SignalCollector(redis_client=ErrorRedis())  # type: ignore[arg-type]

        with caplog.at_level(logging.ERROR, logger="src.signals.collector"):
            signals = collector.get_signals("user-1")

        assert signals == []
        assert "Redis 조회 실패" in caplog.text


# ---------------------------------------------------------------------------
# 오류 처리 (Requirements 2.5) 테스트
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_redis_error_on_publish_is_logged_not_raised(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Redis XADD 실패 시 예외가 전파되지 않고 오류가 로깅되어야 한다."""
        import redis as redis_lib

        class BrokenRedis:
            def xadd(self, *args, **kwargs):  # noqa: ANN001
                raise redis_lib.RedisError("stream write failed")

        collector = SignalCollector(redis_client=BrokenRedis())  # type: ignore[arg-type]

        with caplog.at_level(logging.ERROR, logger="src.signals.collector"):
            # 예외가 발생하지 않아야 한다
            collector.collect_page_exit("user-1", "book-1", page=5)

        assert "XADD 실패" in caplog.text
        assert "다음 사이클에서 재시도 예정" in caplog.text

    def test_collect_speed_drop_redis_error_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """속도 저하 신호 발행 시 Redis 오류가 로깅되고 예외가 전파되지 않아야 한다."""
        import redis as redis_lib

        class BrokenRedis:
            def xadd(self, *args, **kwargs):  # noqa: ANN001
                raise redis_lib.RedisError("connection lost")

        collector = SignalCollector(redis_client=BrokenRedis())  # type: ignore[arg-type]

        with caplog.at_level(logging.ERROR, logger="src.signals.collector"):
            collector.collect_speed_drop(
                "user-1", "book-1", current_speed=10.0, avg_speed=100.0
            )

        assert "XADD 실패" in caplog.text

    def test_collect_session_redis_error_logged(
        self, caplog: pytest.LogCaptureFixture, now: datetime
    ) -> None:
        """세션 신호 발행 시 Redis 오류가 로깅되고 예외가 전파되지 않아야 한다."""
        import redis as redis_lib
        from datetime import timedelta

        class BrokenRedis:
            def xadd(self, *args, **kwargs):  # noqa: ANN001
                raise redis_lib.RedisError("timeout")

        collector = SignalCollector(redis_client=BrokenRedis())  # type: ignore[arg-type]

        with caplog.at_level(logging.ERROR, logger="src.signals.collector"):
            collector.collect_session(
                "user-1", "book-1", start=now, end=now + timedelta(minutes=10)
            )

        assert "XADD 실패" in caplog.text


# ---------------------------------------------------------------------------
# 직렬화 / 역직렬화 단위 테스트
# ---------------------------------------------------------------------------


class TestSerializeDeserialize:
    def test_page_exit_roundtrip(self, now: datetime) -> None:
        signal = ReadingSignal(
            user_id="u1",
            book_id="b1",
            event_type="page_exit",
            timestamp=now,
            page_number=10,
        )
        serialized = _serialize(signal)
        restored = _deserialize(serialized)

        assert restored.user_id == signal.user_id
        assert restored.book_id == signal.book_id
        assert restored.event_type == signal.event_type
        assert restored.page_number == signal.page_number
        # isoformat 왕복 후 동일한 시각
        assert restored.timestamp.isoformat() == signal.timestamp.isoformat()

    def test_session_roundtrip(self, now: datetime) -> None:
        from datetime import timedelta

        start = now
        end = now + timedelta(hours=1)
        signal = ReadingSignal(
            user_id="u1",
            book_id="b1",
            event_type="session_end",
            timestamp=now,
            session_start=start,
            session_end=end,
        )
        serialized = _serialize(signal)
        restored = _deserialize(serialized)

        assert restored.session_start is not None
        assert restored.session_end is not None
        assert restored.session_start.isoformat() == start.isoformat()
        assert restored.session_end.isoformat() == end.isoformat()

    def test_optional_fields_absent_when_none(self, now: datetime) -> None:
        signal = ReadingSignal(
            user_id="u1",
            book_id="b1",
            event_type="page_exit",
            timestamp=now,
        )
        serialized = _serialize(signal)

        assert "page_number" not in serialized
        assert "reading_speed_wpm" not in serialized
        assert "session_start" not in serialized
        assert "session_end" not in serialized


# ---------------------------------------------------------------------------
# is_speed_drop 단위 테스트
# ---------------------------------------------------------------------------


class TestIsSpeedDrop:
    def test_greater_than_50_percent_drop_returns_true(self) -> None:
        assert is_speed_drop(current_wpm=20.0, avg_wpm=100.0) is True

    def test_less_than_50_percent_drop_returns_false(self) -> None:
        assert is_speed_drop(current_wpm=60.0, avg_wpm=100.0) is False

    def test_exactly_50_percent_drop_returns_false(self) -> None:
        # 0.5 < 0.5 는 False
        assert is_speed_drop(current_wpm=50.0, avg_wpm=100.0) is False

    def test_just_below_50_percent_returns_true(self) -> None:
        # 49.9 / 100 = 0.499 < 0.5 → True
        assert is_speed_drop(current_wpm=49.9, avg_wpm=100.0) is True

    def test_zero_avg_returns_false(self) -> None:
        """avg_wpm이 0이면 비교 불가 → False."""
        assert is_speed_drop(current_wpm=10.0, avg_wpm=0.0) is False

    def test_negative_avg_returns_false(self) -> None:
        assert is_speed_drop(current_wpm=10.0, avg_wpm=-5.0) is False

    def test_negative_current_returns_false(self) -> None:
        assert is_speed_drop(current_wpm=-1.0, avg_wpm=100.0) is False
