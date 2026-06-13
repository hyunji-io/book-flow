"""SignalConsumer — Redis Streams XREADGROUP 기반 독서 신호 소비자."""

from __future__ import annotations

import logging
import os
import socket
from typing import Callable, Optional

import redis

from src.models import ReadingSignal
from src.signals.collector import _deserialize

logger = logging.getLogger(__name__)

_STREAM_KEY = "reading_signals"
_GROUP_NAME = "signal-consumers"
_BATCH_SIZE = 100
_AUTOCLAIM_MIN_IDLE_MS = 300_000  # 5분 (밀리초)
_AUTOCLAIM_START_ID = "0-0"


class SignalConsumer:
    """Redis Streams XREADGROUP 기반 독서 신호 소비자.

    Consumer Group ``signal-consumers`` 를 사용하여 XREADGROUP으로 최대 100건씩
    배치 소비하고, DB INSERT 완료 후 XACK를 호출한다.

    XAUTOCLAIM으로 5분 이상 펜딩 중인 메시지를 재처리한다.

    Args:
        redis_client:   redis.Redis 또는 fakeredis.FakeRedis 인스턴스
        persist_fn:     신호 배치를 영속화하는 콜백 (DI). 서명: (list[ReadingSignal]) -> None
        stream_key:     소비할 Redis Stream 키 (기본: "reading_signals")
        group_name:     Consumer Group 이름 (기본: "signal-consumers")
        consumer_name:  개별 Consumer 이름 (기본: hostname 기반 자동 생성)
        batch_size:     XREADGROUP 1회 소비 최대 건수 (기본: 100)
        autoclaim_min_idle_ms:  XAUTOCLAIM 재처리 최소 유휴 시간 ms (기본: 300000 = 5분)
    """

    def __init__(
        self,
        redis_client: redis.Redis,
        persist_fn: Callable[[list[ReadingSignal]], None],
        stream_key: str = _STREAM_KEY,
        group_name: str = _GROUP_NAME,
        consumer_name: Optional[str] = None,
        batch_size: int = _BATCH_SIZE,
        autoclaim_min_idle_ms: int = _AUTOCLAIM_MIN_IDLE_MS,
    ) -> None:
        self._redis = redis_client
        self._persist_fn = persist_fn
        self._stream_key = stream_key
        self._group_name = group_name
        self._consumer_name = consumer_name or _default_consumer_name()
        self._batch_size = batch_size
        self._autoclaim_min_idle_ms = autoclaim_min_idle_ms

    # ------------------------------------------------------------------
    # 공개 메서드
    # ------------------------------------------------------------------

    def run(self) -> int:
        """한 번의 소비 사이클을 실행한다.

        1. Consumer Group 초기화 (존재하지 않으면 생성)
        2. XAUTOCLAIM으로 오래된 펜딩 메시지 재처리
        3. XREADGROUP으로 신규 메시지 배치 소비

        Returns:
            처리된 메시지 총 건수 (성공/실패 모두 포함).

        연결 오류 등 치명적 예외는 호출자에게 전파하지 않고 로깅한다.
        """
        try:
            self._ensure_group()
        except redis.RedisError as exc:
            logger.error(
                "SignalConsumer: Consumer Group 초기화 실패 — group=%s, error=%s",
                self._group_name,
                exc,
            )
            return 0

        total_processed = 0

        # 1단계: 오래된 펜딩 메시지 재처리 (XAUTOCLAIM)
        total_processed += self._process_pending()

        # 2단계: 신규 메시지 소비 (XREADGROUP)
        total_processed += self._process_new()

        return total_processed

    # ------------------------------------------------------------------
    # 내부 메서드
    # ------------------------------------------------------------------

    def _ensure_group(self) -> None:
        """Consumer Group이 없으면 생성한다 (XGROUP CREATE MKSTREAM).

        이미 그룹이 존재하면 BUSYGROUP 오류가 발생하는데, 이는 정상이므로 무시한다.
        """
        try:
            self._redis.xgroup_create(
                self._stream_key,
                self._group_name,
                id="0",
                mkstream=True,
            )
            logger.info(
                "SignalConsumer: Consumer Group 생성 완료 — stream=%s, group=%s",
                self._stream_key,
                self._group_name,
            )
        except redis.exceptions.ResponseError as exc:
            if "BUSYGROUP" in str(exc):
                # 이미 존재하는 그룹 — 정상 상황
                pass
            else:
                raise

    def _process_pending(self) -> int:
        """XAUTOCLAIM으로 오래된 펜딩 메시지를 재처리한다.

        5분 이상 ACK 되지 않은 메시지를 현재 Consumer로 재할당하고 처리한다.

        Returns:
            재처리된 메시지 건수.
        """
        processed = 0
        next_start_id = _AUTOCLAIM_START_ID

        while True:
            try:
                result = self._redis.xautoclaim(
                    self._stream_key,
                    self._group_name,
                    self._consumer_name,
                    min_idle_time=self._autoclaim_min_idle_ms,
                    start_id=next_start_id,
                    count=self._batch_size,
                )
            except redis.RedisError as exc:
                logger.error(
                    "SignalConsumer: XAUTOCLAIM 실패 — stream=%s, error=%s",
                    self._stream_key,
                    exc,
                )
                break

            # result = [next_start_id, [(msg_id, fields), ...], [deleted_ids, ...]]
            next_cursor: bytes = result[0]
            messages: list[tuple[bytes, dict]] = result[1]

            if not messages:
                break

            logger.debug(
                "SignalConsumer: XAUTOCLAIM %d건 재처리 시작 — stream=%s",
                len(messages),
                self._stream_key,
            )
            count = self._handle_batch(messages)
            processed += count

            # 다음 커서가 "0-0" 이면 순회 완료
            cursor_str = (
                next_cursor.decode() if isinstance(next_cursor, bytes) else next_cursor
            )
            if cursor_str == "0-0":
                break
            next_start_id = cursor_str

        return processed

    def _process_new(self) -> int:
        """XREADGROUP으로 신규 미확인 메시지를 배치 소비한다.

        ">" 는 해당 Consumer Group에서 아직 배달되지 않은 신규 메시지를 의미한다.

        Returns:
            처리된 메시지 건수.
        """
        try:
            result = self._redis.xreadgroup(
                self._group_name,
                self._consumer_name,
                {self._stream_key: ">"},
                count=self._batch_size,
                block=None,  # non-blocking
            )
        except redis.RedisError as exc:
            logger.error(
                "SignalConsumer: XREADGROUP 실패 — stream=%s, error=%s",
                self._stream_key,
                exc,
            )
            return 0

        if not result:
            return 0

        # result = [[stream_key, [(msg_id, fields), ...]]]
        messages: list[tuple[bytes, dict]] = result[0][1]
        if not messages:
            return 0

        logger.debug(
            "SignalConsumer: XREADGROUP %d건 소비 시작 — stream=%s",
            len(messages),
            self._stream_key,
        )
        return self._handle_batch(messages)

    def _handle_batch(self, messages: list[tuple[bytes, dict]]) -> int:
        """메시지 배치를 역직렬화 → persist → ack 순서로 처리한다.

        Args:
            messages: [(msg_id_bytes, fields_dict), ...] 형태의 메시지 리스트

        Returns:
            성공적으로 처리(ACK)된 메시지 건수.
        """
        signals: list[ReadingSignal] = []
        msg_ids: list[bytes] = []
        skip_ids: list[bytes] = []

        for msg_id, fields in messages:
            # bytes 키/값 → str 디코딩
            decoded = {
                (k.decode() if isinstance(k, bytes) else k): (
                    v.decode() if isinstance(v, bytes) else v
                )
                for k, v in fields.items()
            }
            try:
                signal = _deserialize(decoded)
                signals.append(signal)
                msg_ids.append(msg_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "SignalConsumer: 메시지 역직렬화 실패 — msg_id=%s, error=%s",
                    msg_id,
                    exc,
                )
                skip_ids.append(msg_id)

        if not signals:
            return 0

        # DB INSERT — 완료 후에만 XACK 호출 보장
        self._persist_batch(signals)

        # ACK — persist 성공 후 실행
        self._ack(self._stream_key, msg_ids)

        return len(msg_ids)

    def _persist_batch(self, signals: list[ReadingSignal]) -> None:
        """신호 배치를 신호 저장소(DB)에 저장한다.

        주입된 persist_fn 콜백을 호출한다.  오류 발생 시 예외를 그대로 전파하여
        XACK가 호출되지 않도록 보장한다 (메시지 재처리 보장).

        Requirements: 2.4, 2.5
        """
        try:
            self._persist_fn(signals)
            logger.debug(
                "SignalConsumer: %d건 DB 저장 완료",
                len(signals),
            )
        except Exception as exc:
            logger.error(
                "SignalConsumer: DB 저장 실패 — %d건, error=%s",
                len(signals),
                exc,
            )
            # 예외를 전파하여 XACK가 호출되지 않도록 보장
            # → 해당 메시지는 PENDING 상태로 남아 XAUTOCLAIM 재처리 대상이 됨
            raise

    def _ack(self, stream_key: str, message_ids: list[bytes]) -> None:
        """처리 완료된 메시지를 XACK로 확인한다.

        DB INSERT 완료 후에만 호출되어야 한다.

        Requirements: 2.5
        """
        if not message_ids:
            return
        try:
            acked = self._redis.xack(stream_key, self._group_name, *message_ids)
            logger.debug(
                "SignalConsumer: XACK %d/%d건 완료 — stream=%s",
                acked,
                len(message_ids),
                stream_key,
            )
        except redis.RedisError as exc:
            logger.error(
                "SignalConsumer: XACK 실패 — stream=%s, ids=%s, error=%s",
                stream_key,
                message_ids,
                exc,
            )
            # XACK 실패는 치명적이지 않음 — 메시지가 PENDING으로 남아 재처리됨


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------


def _default_consumer_name() -> str:
    """K8s Pod 이름 또는 호스트명 기반 Consumer 이름 생성."""
    pod_name = os.environ.get("HOSTNAME") or socket.gethostname()
    return f"signal-consumer-{pod_name}"
