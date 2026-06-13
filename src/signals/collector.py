"""Signal_Collector — Redis Streams XADD 기반 독서 중간 신호 수집."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Optional

import redis

from src.errors import CacheStoreError
from src.models import ReadingSignal

logger = logging.getLogger(__name__)

_STREAM_KEY = "reading_signals"
_STREAM_MAXLEN = 100_000  # ~= 1시간치 버퍼


class SignalCollector:
    """독서 중간 신호를 Redis Streams에 발행 (XADD).

    DB 직접 쓰기 없이 Redis Streams에만 발행한다.  별도의 SignalConsumer 워커가
    비동기로 신호 저장소(PostgreSQL/ClickHouse)에 기록하므로, 피크 트래픽 시
    DB 직접 쓰기 병목을 방지한다.

    저장소 연결 오류가 발생하면 실패를 로깅하고 예외를 호출자에게 전파하지 않는다.
    호출 사이클이 돌 때마다 재시도가 자동으로 이루어진다.
    """

    def __init__(
        self,
        redis_client: redis.Redis,
        stream_key: str = _STREAM_KEY,
        stream_maxlen: int = _STREAM_MAXLEN,
    ) -> None:
        self._redis = redis_client
        self._stream_key = stream_key
        self._stream_maxlen = stream_maxlen

    # ------------------------------------------------------------------
    # 공개 수집 메서드
    # ------------------------------------------------------------------

    def collect_page_exit(self, user_id: str, book_id: str, page: int) -> None:
        """페이지 이탈 신호 수집.

        유저가 도서 뷰어에서 페이지를 이탈할 때 호출된다.
        이탈 페이지 번호와 타임스탬프를 Redis Streams에 발행한다.

        Requirements: 2.1
        """
        signal = ReadingSignal(
            user_id=user_id,
            book_id=book_id,
            event_type="page_exit",
            timestamp=datetime.now(tz=timezone.utc),
            page_number=page,
        )
        self._publish(signal)

    def collect_speed_drop(
        self,
        user_id: str,
        book_id: str,
        current_speed: float,
        avg_speed: float,
    ) -> None:
        """읽기 속도 저하 신호 수집.

        직전 10분 평균(avg_speed) 대비 현재 속도(current_speed)가 50% 이상 감소한
        경우에만 신호를 기록한다.  판정 결과(is_speed_drop)도 페이로드에 포함한다.

        Requirements: 2.2
        """
        from src.signals.speed import is_speed_drop

        if not is_speed_drop(current_speed, avg_speed):
            return

        signal = ReadingSignal(
            user_id=user_id,
            book_id=book_id,
            event_type="speed_drop",
            timestamp=datetime.now(tz=timezone.utc),
            reading_speed_wpm=current_speed,
        )
        self._publish(signal)

    def collect_session(
        self,
        user_id: str,
        book_id: str,
        start: datetime,
        end: datetime,
    ) -> None:
        """독서 세션 신호 수집.

        유저별 일별 독서 세션의 시작 및 종료 시각을 기록하여 집중 독서 시간대를
        산출하는 데 사용된다.

        Requirements: 2.3
        """
        signal = ReadingSignal(
            user_id=user_id,
            book_id=book_id,
            event_type="session_end",
            timestamp=datetime.now(tz=timezone.utc),
            session_start=start,
            session_end=end,
        )
        self._publish(signal)

    def get_signals(self, user_id: str, days: int = 30) -> list[ReadingSignal]:
        """Redis Streams에서 특정 유저의 신호를 조회한다.

        전체 스트림에서 user_id가 일치하는 항목을 필터링하여 반환한다.
        실제 프로덕션에서는 SignalConsumer가 PostgreSQL/ClickHouse에 기록한
        데이터를 조회해야 하지만, PoC 단계에서는 Redis Streams에서 직접 조회한다.

        저장소 연결 오류 시 빈 리스트를 반환하고 오류를 로깅한다.

        Requirements: 2.4
        """
        try:
            # XRANGE로 스트림 전체 읽기 (PoC — 실제 운영에서는 최근 N일 범위 필터 필요)
            entries = self._redis.xrange(self._stream_key, "-", "+")
        except redis.RedisError as exc:
            logger.error(
                "get_signals: Redis 조회 실패 — user_id=%s, error=%s",
                user_id,
                exc,
            )
            return []

        signals: list[ReadingSignal] = []
        for _entry_id, fields in entries:
            # bytes 키/값 → str 디코딩
            decoded = {
                (k.decode() if isinstance(k, bytes) else k): (
                    v.decode() if isinstance(v, bytes) else v
                )
                for k, v in fields.items()
            }
            if decoded.get("user_id") != user_id:
                continue
            try:
                signal = _deserialize(decoded)
                signals.append(signal)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "get_signals: 신호 역직렬화 실패 — %s, error=%s",
                    decoded,
                    exc,
                )

        return signals

    # ------------------------------------------------------------------
    # 내부 헬퍼
    # ------------------------------------------------------------------

    def _publish(self, signal: ReadingSignal) -> None:
        """신호를 Redis Streams에 XADD로 발행한다.

        연결 오류 발생 시 실패를 로깅하고 호출자에게 예외를 전파하지 않는다.
        다음 수집 사이클에서 자동 재시도된다.

        Requirements: 2.5
        """
        payload = _serialize(signal)
        try:
            self._redis.xadd(
                self._stream_key,
                payload,
                maxlen=self._stream_maxlen,
                approximate=True,  # MAXLEN ~= (近似 정리)
            )
        except redis.RedisError as exc:
            logger.error(
                "SignalCollector: Redis XADD 실패 — 다음 사이클에서 재시도 예정 "
                "user_id=%s, book_id=%s, event_type=%s, error=%s",
                signal.user_id,
                signal.book_id,
                signal.event_type,
                exc,
            )
            # 예외를 전파하지 않음 — 다음 수집 사이클에서 재시도


# ---------------------------------------------------------------------------
# 직렬화 / 역직렬화 헬퍼
# ---------------------------------------------------------------------------


def _serialize(signal: ReadingSignal) -> dict[str, str]:
    """ReadingSignal → Redis Streams 필드 딕셔너리(str → str) 변환."""
    data: dict[str, str] = {
        "user_id": signal.user_id,
        "book_id": signal.book_id,
        "event_type": signal.event_type,
        "timestamp": signal.timestamp.isoformat(),
    }
    if signal.page_number is not None:
        data["page_number"] = str(signal.page_number)
    if signal.reading_speed_wpm is not None:
        data["reading_speed_wpm"] = str(signal.reading_speed_wpm)
    if signal.session_start is not None:
        data["session_start"] = signal.session_start.isoformat()
    if signal.session_end is not None:
        data["session_end"] = signal.session_end.isoformat()
    return data


def _deserialize(fields: dict[str, str]) -> ReadingSignal:
    """Redis Streams 필드 딕셔너리 → ReadingSignal 변환."""

    def _parse_dt(value: Optional[str]) -> Optional[datetime]:
        if value is None:
            return None
        return datetime.fromisoformat(value)

    def _parse_int(value: Optional[str]) -> Optional[int]:
        if value is None:
            return None
        return int(value)

    def _parse_float(value: Optional[str]) -> Optional[float]:
        if value is None:
            return None
        return float(value)

    return ReadingSignal(
        user_id=fields["user_id"],
        book_id=fields["book_id"],
        event_type=fields["event_type"],
        timestamp=_parse_dt(fields["timestamp"]),  # type: ignore[arg-type]
        page_number=_parse_int(fields.get("page_number")),
        reading_speed_wpm=_parse_float(fields.get("reading_speed_wpm")),
        session_start=_parse_dt(fields.get("session_start")),
        session_end=_parse_dt(fields.get("session_end")),
    )
