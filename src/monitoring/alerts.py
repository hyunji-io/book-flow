"""AlertManager: 이상 상황 알림 발송 모듈.

Requirements: 10.3

이상 상황 유형
--------------
- BATCH_FAILURE   : 배치 처리 실패
- FALLBACK_ACTIVATED : Fallback 활성화
- LATENCY_EXCEEDED : P99 레이턴시 10ms 초과

알림 채널
---------
- Grafana AlertManager 웹훅 (기본값)
- 설정 파일(YAML) 또는 환경 변수로 webhook_url 주입

사용 예
-------
    manager = AlertManager(webhook_url="https://alertmanager.example.com/api/v2/alerts")
    manager.trigger_batch_failure_alert("배치 태스크 타임아웃")
    manager.trigger_fallback_alert("user-001", "캐시 미스")
    manager.trigger_latency_alert(p99_ms=12.5)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import httpx
import yaml

logger = logging.getLogger(__name__)

# 기본 P99 레이턴시 임계값 (ms)
DEFAULT_LATENCY_THRESHOLD_MS: float = 10.0

# 알림 채널 기본값
DEFAULT_ALERT_CHANNEL: str = "grafana"

# 설정 파일 경로 기본값
DEFAULT_CONFIG_PATH: str = "config/alerts.yaml"


# ---------------------------------------------------------------------------
# AlertType Enum
# ---------------------------------------------------------------------------


class AlertType(str, Enum):
    """알림 유형."""

    BATCH_FAILURE = "BATCH_FAILURE"
    FALLBACK_ACTIVATED = "FALLBACK_ACTIVATED"
    LATENCY_EXCEEDED = "LATENCY_EXCEEDED"


# ---------------------------------------------------------------------------
# AlertPayload
# ---------------------------------------------------------------------------


@dataclass
class AlertPayload:
    """웹훅으로 전송되는 알림 페이로드."""

    alert_type: AlertType
    summary: str
    details: dict[str, Any]
    fired_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    channel: str = DEFAULT_ALERT_CHANNEL

    def to_dict(self) -> dict[str, Any]:
        """JSON 직렬화 가능한 딕셔너리로 변환한다."""
        return {
            "alert_type": self.alert_type.value,
            "summary": self.summary,
            "details": self.details,
            "fired_at": self.fired_at.isoformat(),
            "channel": self.channel,
        }


# ---------------------------------------------------------------------------
# AlertManager
# ---------------------------------------------------------------------------


class AlertManager:
    """이상 상황 알림을 웹훅으로 발송하는 매니저.

    Parameters
    ----------
    webhook_url:
        알림을 전송할 웹훅 URL (예: Grafana AlertManager `/api/v2/alerts`).
        None이면 환경변수 ``ALERT_WEBHOOK_URL`` 또는 설정 파일에서 로드한다.
    alert_channel:
        알림 채널 식별자 (기본값: "grafana"). 페이로드에 포함된다.
    httpx_client:
        테스트용 httpx 클라이언트 주입. None이면 내부에서 생성한다.
    config_path:
        설정 파일 경로. webhook_url이 None일 때 이 파일에서 URL을 로드한다.
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        alert_channel: str = DEFAULT_ALERT_CHANNEL,
        httpx_client: Optional[Any] = None,
        config_path: str = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.alert_channel = alert_channel
        self._client = httpx_client

        # webhook_url 우선순위: 인자 > 환경 변수 > 설정 파일
        if webhook_url is not None:
            self.webhook_url: str = webhook_url
        else:
            self.webhook_url = self._resolve_webhook_url(config_path)

    # ----------------------------------------------------------------
    # 내부 유틸리티
    # ----------------------------------------------------------------

    def _resolve_webhook_url(self, config_path: str) -> str:
        """webhook_url을 환경 변수 또는 설정 파일에서 로드한다.

        환경 변수 ``ALERT_WEBHOOK_URL``이 설정되어 있으면 우선 사용한다.
        없으면 ``config_path`` YAML 파일의 ``alerts.webhook_url`` 키를 읽는다.
        둘 다 없으면 빈 문자열을 반환하고 경고를 기록한다.
        """
        env_url = os.environ.get("ALERT_WEBHOOK_URL")
        if env_url:
            return env_url

        if os.path.isfile(config_path):
            try:
                with open(config_path, encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
                url = config.get("alerts", {}).get("webhook_url", "")
                if url:
                    return str(url)
            except Exception as exc:  # noqa: BLE001
                logger.warning("설정 파일 로드 실패 (%s): %s", config_path, exc)

        logger.warning(
            "webhook_url이 설정되지 않았습니다. "
            "환경 변수 ALERT_WEBHOOK_URL 또는 %s를 확인하세요.",
            config_path,
        )
        return ""

    def _get_http_client(self) -> httpx.Client:
        """httpx 클라이언트를 반환한다.

        테스트 시 주입된 클라이언트를 사용하고, 아닌 경우 새로 생성한다.
        """
        if self._client is not None:
            return self._client  # type: ignore[return-value]
        return httpx.Client(timeout=10.0)

    # ----------------------------------------------------------------
    # 핵심 발송 메서드
    # ----------------------------------------------------------------

    def send_alert(self, alert_type: AlertType, details: dict[str, Any]) -> bool:
        """알림을 웹훅으로 발송한다.

        Parameters
        ----------
        alert_type:
            알림 유형 (BATCH_FAILURE / FALLBACK_ACTIVATED / LATENCY_EXCEEDED).
        details:
            알림 세부 정보 딕셔너리. 알림 유형에 따라 내용이 다르다.

        Returns
        -------
        bool
            발송 성공 여부. 실패해도 예외를 전파하지 않고 False를 반환한다.
        """
        summaries: dict[AlertType, str] = {
            AlertType.BATCH_FAILURE: "[Book-Flow] 배치 처리 실패 알림",
            AlertType.FALLBACK_ACTIVATED: "[Book-Flow] Fallback 활성화 알림",
            AlertType.LATENCY_EXCEEDED: "[Book-Flow] P99 레이턴시 임계값 초과 알림",
        }

        payload = AlertPayload(
            alert_type=alert_type,
            summary=summaries[alert_type],
            details=details,
            channel=self.alert_channel,
        )

        if not self.webhook_url:
            logger.error(
                "webhook_url이 설정되지 않아 알림을 발송할 수 없습니다. "
                "alert_type=%s, details=%s",
                alert_type.value,
                details,
            )
            return False

        try:
            client = self._get_http_client()
            # 테스트 주입 클라이언트와 실제 클라이언트 모두 context manager 지원
            if self._client is not None:
                # 주입된 클라이언트는 직접 호출
                response = client.post(
                    self.webhook_url,
                    json=payload.to_dict(),
                    headers={"Content-Type": "application/json"},
                )
            else:
                # 실제 클라이언트는 context manager로 사용
                with client:
                    response = client.post(
                        self.webhook_url,
                        json=payload.to_dict(),
                        headers={"Content-Type": "application/json"},
                    )

            response.raise_for_status()
            logger.info(
                "알림 발송 성공: alert_type=%s, status=%d",
                alert_type.value,
                response.status_code,
            )
            return True

        except httpx.TimeoutException as exc:
            logger.error(
                "알림 발송 타임아웃: alert_type=%s, error=%s", alert_type.value, exc
            )
            return False
        except httpx.HTTPStatusError as exc:
            logger.error(
                "알림 발송 HTTP 오류: alert_type=%s, status=%d, error=%s",
                alert_type.value,
                exc.response.status_code,
                exc,
            )
            return False
        except httpx.RequestError as exc:
            logger.error(
                "알림 발송 요청 오류: alert_type=%s, error=%s",
                alert_type.value,
                exc,
            )
            return False
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "알림 발송 중 예기치 않은 오류: alert_type=%s, error=%s",
                alert_type.value,
                exc,
            )
            return False

    # ----------------------------------------------------------------
    # 편의 메서드
    # ----------------------------------------------------------------

    def trigger_batch_failure_alert(self, error_msg: str) -> bool:
        """배치 처리 실패 알림을 발송한다.

        Parameters
        ----------
        error_msg:
            배치 실패 원인 메시지.

        Returns
        -------
        bool
            발송 성공 여부.
        """
        details: dict[str, Any] = {
            "error_message": error_msg,
            "alert_source": "batch_processor",
        }
        return self.send_alert(AlertType.BATCH_FAILURE, details)

    def trigger_fallback_alert(self, user_id: str, reason: str) -> bool:
        """Fallback 활성화 알림을 발송한다.

        Parameters
        ----------
        user_id:
            Fallback이 활성화된 유저 ID.
        reason:
            Fallback이 활성화된 이유.

        Returns
        -------
        bool
            발송 성공 여부.
        """
        details: dict[str, Any] = {
            "user_id": user_id,
            "reason": reason,
            "alert_source": "fallback_handler",
        }
        return self.send_alert(AlertType.FALLBACK_ACTIVATED, details)

    def check_and_alert(self, anomaly_type: str, **kwargs: Any) -> bool:
        """이상 상황 유형을 받아 해당 알림을 발송한다.

        Parameters
        ----------
        anomaly_type:
            이상 상황 유형 문자열. 아래 세 가지 값 중 하나:
            - ``"batch_failure"``      : 배치 처리 실패
            - ``"fallback_activated"`` : Fallback 활성화
            - ``"latency_exceeded"``   : P99 레이턴시 10ms 초과
        **kwargs:
            각 알림 유형별 추가 파라미터.
            - batch_failure: ``error_msg`` (str, 기본값 "")
            - fallback_activated: ``user_id`` (str, 기본값 ""), ``reason`` (str, 기본값 "")
            - latency_exceeded: ``p99_ms`` (float, 기본값 0.0)

        Returns
        -------
        bool
            발송 성공 여부. 알 수 없는 anomaly_type이면 False를 반환한다.
        """
        if anomaly_type == "batch_failure":
            error_msg: str = kwargs.get("error_msg", "")
            return self.trigger_batch_failure_alert(error_msg)
        elif anomaly_type == "fallback_activated":
            user_id: str = kwargs.get("user_id", "")
            reason: str = kwargs.get("reason", "")
            return self.trigger_fallback_alert(user_id, reason)
        elif anomaly_type == "latency_exceeded":
            p99_ms_val: float = kwargs.get("p99_ms", 0.0)
            return self.trigger_latency_alert(p99_ms=p99_ms_val)
        else:
            logger.warning(
                "알 수 없는 anomaly_type: %s — 알림을 발송하지 않습니다.", anomaly_type
            )
            return False

    def trigger_latency_alert(
        self,
        p99_ms: float,
        threshold_ms: float = DEFAULT_LATENCY_THRESHOLD_MS,
    ) -> bool:
        """P99 레이턴시 임계값 초과 알림을 발송한다.

        Parameters
        ----------
        p99_ms:
            측정된 P99 레이턴시 (밀리초).
        threshold_ms:
            임계값 (밀리초, 기본값: 10.0ms).

        Returns
        -------
        bool
            발송 성공 여부.
        """
        details: dict[str, Any] = {
            "p99_ms": p99_ms,
            "threshold_ms": threshold_ms,
            "excess_ms": round(p99_ms - threshold_ms, 3),
            "alert_source": "serving_api",
        }
        return self.send_alert(AlertType.LATENCY_EXCEEDED, details)
