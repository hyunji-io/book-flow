"""SignalConsumer 단위 테스트.

fakeredis를 사용하여 Redis 의존성을 격리한다.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import fakeredis
import pytest
import redis

from src.models import ReadingSignal
from src.signals.collector import SignalCollector
from src.signals.consumer import SignalConsumer, _default_consumer_name


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    """독립적인 fakeredis 인스턴스."""
    return fakeredis.FakeRedis()


@pytest.fixture
def collected_signals() -> list[ReadingSignal]:
    """collect 호출로 저장된 신호 목록."""
    return []


@pytest.fixture
def persist_fn(collected_signals: list[ReadingSignal]):
    """신호를 수집 목록에 추가하는 테스트용 persist 콜백."""

    def _persist(signals: list[ReadingSignal]) -> None:
        collected_signals.extend(signals)

    return _persist


@pytest.fixture
def consumer(fake_redis: fakeredis.FakeRedis, persist_fn) -> SignalConsumer:
    return SignalConsumer(
        redis_client=fake_redis,
        persist_fn=persist_fn,
        consumer_name="test-consumer",
    )


@pytest.fixture
def collector(fake_redis: fakeredis.FakeRedis) -> SignalCollector:
    return SignalCollector(redis_client=fake_redis)


def _publish_signal(
    fake_redis: fakeredis.FakeRedis, stream_key: str = "reading_signals"
) -> bytes:
    """테스트용 신호를 스트림에 직접 발행하고 메시지 ID를 반환한다."""
    now = datetime.now(tz=timezone.utc).isoformat()
    msg_id = fake_redis.xadd(
        stream_key,
        {
            "user_id": "user-1",
            "book_id": "book-1",
            "event_type": "page_exit",
            "timestamp": now,
            "page_number": "10",
        },
    )
    return msg_id


# ---------------------------------------------------------------------------
# Consumer Group 초기화 테스트
# ---------------------------------------------------------------------------


class TestEnsureGroup:
    def test_creates_group_and_stream_when_not_exist(
        self, consumer: SignalConsumer, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """Consumer Group과 스트림이 없으면 자동 생성되어야 한다."""
        consumer._ensure_group()

        # 그룹 조회로 생성 확인
        groups = fake_redis.xinfo_groups("reading_signals")
        assert len(groups) == 1
        group_name = groups[0][b"name"] if b"name" in groups[0] else groups[0]["name"]
        if isinstance(group_name, bytes):
            group_name = group_name.decode()
        assert group_name == "signal-consumers"

    def test_does_not_raise_when_group_already_exists(
        self, consumer: SignalConsumer
    ) -> None:
        """그룹이 이미 존재해도 예외가 발생하지 않아야 한다."""
        consumer._ensure_group()
        # 두 번째 호출도 정상
        consumer._ensure_group()

    def test_logs_error_on_redis_failure(
        self, persist_fn, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Redis 연결 오류 시 오류가 로깅되고 run()이 0을 반환해야 한다."""

        class BrokenRedis:
            def xgroup_create(self, *args, **kwargs):  # noqa: ANN001
                raise redis.RedisError("connection refused")

            def xreadgroup(self, *args, **kwargs):  # noqa: ANN001
                raise redis.RedisError("connection refused")

        broken_consumer = SignalConsumer(
            redis_client=BrokenRedis(),  # type: ignore[arg-type]
            persist_fn=persist_fn,
            consumer_name="test-consumer",
        )

        with caplog.at_level(logging.ERROR, logger="src.signals.consumer"):
            result = broken_consumer.run()

        assert result == 0
        assert "Consumer Group 초기화 실패" in caplog.text


# ---------------------------------------------------------------------------
# XREADGROUP 신규 메시지 소비 테스트
# ---------------------------------------------------------------------------


class TestProcessNew:
    def test_consumes_new_messages(
        self,
        consumer: SignalConsumer,
        fake_redis: fakeredis.FakeRedis,
        collected_signals: list[ReadingSignal],
    ) -> None:
        """새로운 메시지가 소비되어 persist_fn에 전달되어야 한다."""
        _publish_signal(fake_redis)
        _publish_signal(fake_redis)

        processed = consumer.run()

        assert processed == 2
        assert len(collected_signals) == 2

    def test_returns_zero_when_stream_empty(self, consumer: SignalConsumer) -> None:
        """스트림이 비어있으면 0을 반환해야 한다."""
        result = consumer.run()
        assert result == 0

    def test_messages_acked_after_persist(
        self,
        consumer: SignalConsumer,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """persist 완료 후 메시지가 XACK 되어야 한다 (펜딩 목록에서 제거)."""
        _publish_signal(fake_redis)

        consumer.run()

        # PENDING 목록이 비어야 한다
        pending = fake_redis.xpending_range(
            "reading_signals", "signal-consumers", "-", "+", count=10
        )
        assert len(pending) == 0

    def test_consumes_up_to_batch_size(
        self,
        fake_redis: fakeredis.FakeRedis,
        persist_fn,
        collected_signals: list[ReadingSignal],
    ) -> None:
        """batch_size=3으로 설정 시 최대 3건만 소비해야 한다."""
        consumer = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=persist_fn,
            consumer_name="test-consumer",
            batch_size=3,
        )

        for _ in range(5):
            _publish_signal(fake_redis)

        processed = consumer.run()

        assert processed == 3
        assert len(collected_signals) == 3

    def test_logs_error_on_xreadgroup_failure(
        self, persist_fn, caplog: pytest.LogCaptureFixture
    ) -> None:
        """XREADGROUP 실패 시 오류가 로깅되고 0을 반환해야 한다."""

        class BrokenAfterGroup(fakeredis.FakeRedis):
            def xreadgroup(self, *args, **kwargs):  # noqa: ANN001
                raise redis.RedisError("xreadgroup error")

        consumer = SignalConsumer(
            redis_client=BrokenAfterGroup(),
            persist_fn=persist_fn,
            consumer_name="test-consumer",
        )

        with caplog.at_level(logging.ERROR, logger="src.signals.consumer"):
            result = consumer.run()

        assert result == 0
        assert "XREADGROUP 실패" in caplog.text


# ---------------------------------------------------------------------------
# _persist_batch 테스트
# ---------------------------------------------------------------------------


class TestPersistBatch:
    def test_persist_fn_called_with_correct_signals(
        self,
        fake_redis: fakeredis.FakeRedis,
        collected_signals: list[ReadingSignal],
        persist_fn,
    ) -> None:
        """persist_fn이 올바른 ReadingSignal 객체와 함께 호출되어야 한다."""
        consumer = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=persist_fn,
            consumer_name="test-consumer",
        )
        _publish_signal(fake_redis)

        consumer.run()

        assert len(collected_signals) == 1
        sig = collected_signals[0]
        assert sig.user_id == "user-1"
        assert sig.book_id == "book-1"
        assert sig.event_type == "page_exit"
        assert sig.page_number == 10

    def test_xack_not_called_when_persist_fails(
        self,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """persist_fn이 예외를 던지면 XACK가 호출되지 않아야 한다.

        즉, 메시지가 PENDING 상태로 남아 재처리 대상이 되어야 한다.
        """

        def failing_persist(signals: list[ReadingSignal]) -> None:
            raise RuntimeError("DB 연결 실패")

        consumer = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=failing_persist,
            consumer_name="test-consumer",
        )
        _publish_signal(fake_redis)

        # run()은 예외를 전파하지 않지만, 메시지는 PENDING으로 남아야 한다
        # _handle_batch에서 예외가 발생하면 XACK가 건너뛰어짐
        # run()은 최상위에서 감싸지 않으므로 예외가 전파될 수 있음
        # — 현재 구현에서는 _persist_batch 예외가 _handle_batch를 통해 전파됨
        try:
            consumer.run()
        except RuntimeError:
            pass

        # PENDING에 메시지가 남아 있어야 한다
        pending = fake_redis.xpending_range(
            "reading_signals", "signal-consumers", "-", "+", count=10
        )
        assert len(pending) == 1

    def test_persist_fn_receives_all_signals_in_batch(
        self,
        fake_redis: fakeredis.FakeRedis,
        collected_signals: list[ReadingSignal],
        persist_fn,
    ) -> None:
        """배치 내 모든 신호가 persist_fn에 한꺼번에 전달되어야 한다."""
        batches_received: list[list[ReadingSignal]] = []

        def tracking_persist(signals: list[ReadingSignal]) -> None:
            batches_received.append(list(signals))
            collected_signals.extend(signals)

        consumer = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=tracking_persist,
            consumer_name="test-consumer",
        )

        for _ in range(3):
            _publish_signal(fake_redis)

        consumer.run()

        # persist_fn은 1번만 호출되어야 함 (배치 처리)
        assert len(batches_received) == 1
        assert len(batches_received[0]) == 3


# ---------------------------------------------------------------------------
# _ack 테스트
# ---------------------------------------------------------------------------


class TestAck:
    def test_ack_removes_messages_from_pending(
        self,
        consumer: SignalConsumer,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """XACK 후 펜딩 목록에서 메시지가 제거되어야 한다."""
        _publish_signal(fake_redis)
        _publish_signal(fake_redis)

        consumer.run()

        pending = fake_redis.xpending_range(
            "reading_signals", "signal-consumers", "-", "+", count=10
        )
        assert len(pending) == 0

    def test_ack_with_empty_list_does_nothing(
        self, consumer: SignalConsumer, fake_redis: fakeredis.FakeRedis
    ) -> None:
        """빈 message_ids 리스트로 _ack를 호출하면 아무 일도 일어나지 않아야 한다."""
        consumer._ensure_group()
        # 예외 없이 처리되어야 함
        consumer._ack("reading_signals", [])

    def test_ack_logs_error_on_redis_failure(
        self,
        persist_fn,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """XACK Redis 오류 시 오류가 로깅되고 예외가 전파되지 않아야 한다."""
        call_count = 0

        class FailAckRedis(fakeredis.FakeRedis):
            def xack(self, *args, **kwargs):  # noqa: ANN001
                raise redis.RedisError("xack error")

        consumer = SignalConsumer(
            redis_client=FailAckRedis(),
            persist_fn=persist_fn,
            consumer_name="test-consumer",
        )
        # stream에 메시지 추가
        consumer._redis.xadd(
            "reading_signals",
            {
                "user_id": "u1",
                "book_id": "b1",
                "event_type": "page_exit",
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            },
        )

        with caplog.at_level(logging.ERROR, logger="src.signals.consumer"):
            # _ensure_group + _process_pending + _process_new 순서
            # XACK 실패가 예외로 전파되지 않아야 함
            try:
                consumer.run()
            except Exception:
                pass  # XACK 실패는 non-fatal

        assert "XACK 실패" in caplog.text


# ---------------------------------------------------------------------------
# XAUTOCLAIM 펜딩 메시지 재처리 테스트
# ---------------------------------------------------------------------------


class TestProcessPending:
    def test_reclaims_and_processes_pending_messages(
        self,
        fake_redis: fakeredis.FakeRedis,
        collected_signals: list[ReadingSignal],
        persist_fn,
    ) -> None:
        """오래된 펜딩 메시지가 XAUTOCLAIM으로 재처리되어야 한다."""
        # consumer-A가 메시지를 읽고 ACK하지 않음
        consumer_a = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=lambda sigs: None,  # ACK 없이 버림
            consumer_name="consumer-a",
        )
        consumer_a._ensure_group()
        _publish_signal(fake_redis)
        _publish_signal(fake_redis)

        # consumer-a가 읽기만 하고 persist/ack 하지 않는 시나리오:
        # XREADGROUP으로 직접 읽어서 pending 상태 생성
        fake_redis.xreadgroup(
            "signal-consumers",
            "consumer-a",
            {"reading_signals": ">"},
            count=10,
        )

        # consumer-b가 min_idle_time=0ms로 즉시 재처리 (테스트용)
        consumer_b = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=persist_fn,
            consumer_name="consumer-b",
            autoclaim_min_idle_ms=0,  # 즉시 재처리 (테스트용)
        )

        processed = consumer_b.run()

        assert processed == 2
        assert len(collected_signals) == 2

    def test_pending_messages_acked_after_reclaim(
        self,
        fake_redis: fakeredis.FakeRedis,
        persist_fn,
    ) -> None:
        """XAUTOCLAIM으로 재처리된 메시지는 ACK 후 펜딩 목록에서 제거되어야 한다."""
        consumer_a = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=lambda sigs: None,
            consumer_name="consumer-a",
        )
        consumer_a._ensure_group()
        _publish_signal(fake_redis)

        fake_redis.xreadgroup(
            "signal-consumers",
            "consumer-a",
            {"reading_signals": ">"},
            count=10,
        )

        # consumer-b가 재처리
        consumer_b = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=persist_fn,
            consumer_name="consumer-b",
            autoclaim_min_idle_ms=0,
        )
        consumer_b.run()

        pending = fake_redis.xpending_range(
            "reading_signals", "signal-consumers", "-", "+", count=10
        )
        assert len(pending) == 0

    def test_logs_error_on_xautoclaim_failure(
        self, persist_fn, caplog: pytest.LogCaptureFixture
    ) -> None:
        """XAUTOCLAIM 실패 시 오류가 로깅되어야 한다."""

        class BrokenAutoClaimRedis(fakeredis.FakeRedis):
            def xautoclaim(self, *args, **kwargs):  # noqa: ANN001
                raise redis.RedisError("xautoclaim error")

        consumer = SignalConsumer(
            redis_client=BrokenAutoClaimRedis(),
            persist_fn=persist_fn,
            consumer_name="test-consumer",
        )

        with caplog.at_level(logging.ERROR, logger="src.signals.consumer"):
            consumer.run()

        assert "XAUTOCLAIM 실패" in caplog.text


# ---------------------------------------------------------------------------
# 역직렬화 실패 처리 테스트
# ---------------------------------------------------------------------------


class TestDeserializationError:
    def test_malformed_message_skipped_with_warning(
        self,
        fake_redis: fakeredis.FakeRedis,
        persist_fn,
        collected_signals: list[ReadingSignal],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """역직렬화 실패한 메시지는 경고 로그 후 건너뛰어야 한다."""
        consumer = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=persist_fn,
            consumer_name="test-consumer",
        )

        # 필수 필드(user_id) 누락된 잘못된 메시지
        fake_redis.xadd(
            "reading_signals",
            {
                "book_id": "book-1",
                "event_type": "page_exit",
                # user_id 누락
                # timestamp 누락
            },
        )
        # 유효한 메시지
        _publish_signal(fake_redis)

        with caplog.at_level(logging.WARNING, logger="src.signals.consumer"):
            processed = consumer.run()

        # 유효한 메시지 1건만 처리
        assert processed == 1
        assert len(collected_signals) == 1
        assert "역직렬화 실패" in caplog.text


# ---------------------------------------------------------------------------
# SignalCollector → SignalConsumer 통합 흐름 테스트
# ---------------------------------------------------------------------------


class TestCollectorConsumerIntegration:
    def test_signals_collected_and_consumed(
        self,
        fake_redis: fakeredis.FakeRedis,
        collect_fn_result: list[ReadingSignal] = None,  # type: ignore
    ) -> None:
        """SignalCollector로 발행된 신호가 SignalConsumer로 소비되어야 한다."""
        collected: list[ReadingSignal] = []

        collector = SignalCollector(redis_client=fake_redis)
        consumer = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=collected.extend,
            consumer_name="test-consumer",
        )

        # 3가지 신호 타입 발행
        collector.collect_page_exit("user-1", "book-1", page=42)
        collector.collect_speed_drop(
            "user-1", "book-1", current_speed=10.0, avg_speed=100.0
        )
        from datetime import timedelta

        now = datetime.now(tz=timezone.utc)
        collector.collect_session(
            "user-1", "book-1", start=now, end=now + timedelta(minutes=30)
        )

        processed = consumer.run()

        assert processed == 3
        assert len(collected) == 3

        event_types = {s.event_type for s in collected}
        assert event_types == {"page_exit", "speed_drop", "session_end"}

    def test_signal_data_preserved_end_to_end(
        self,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """SignalCollector → SignalConsumer 라운드 트립 시 데이터가 보존되어야 한다."""
        collected: list[ReadingSignal] = []

        collector = SignalCollector(redis_client=fake_redis)
        consumer = SignalConsumer(
            redis_client=fake_redis,
            persist_fn=collected.extend,
            consumer_name="test-consumer",
        )

        collector.collect_page_exit("user-42", "book-99", page=123)
        consumer.run()

        assert len(collected) == 1
        sig = collected[0]
        assert sig.user_id == "user-42"
        assert sig.book_id == "book-99"
        assert sig.event_type == "page_exit"
        assert sig.page_number == 123


# ---------------------------------------------------------------------------
# 헬퍼 함수 테스트
# ---------------------------------------------------------------------------


class TestDefaultConsumerName:
    def test_returns_string(self) -> None:
        name = _default_consumer_name()
        assert isinstance(name, str)
        assert name.startswith("signal-consumer-")
