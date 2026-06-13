"""Property 16: 이상 상황 알림 발송 불변성 (Property-Based Test).

**Validates: Requirements 10.3**

속성 설명
---------
배치 처리 실패(batch_failure), Fallback 활성화(fallback_activated),
P99 레이턴시 10ms 초과(latency_exceeded) 모든 이상 상황 유형에 대해
AlertManager.check_and_alert()가 알림 채널(웹훅/notification channel)을
정확히 1회 호출하는지 검증한다.

어떤 이상 상황도 알림 없이 묵과되지 않아야 한다.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest
from hypothesis import given, settings
from hypothesis.strategies import sampled_from

from src.monitoring.alerts import AlertManager


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------


def _make_mock_client(status_code: int = 200) -> MagicMock:
    """성공 응답을 반환하는 httpx.Client mock을 생성한다."""
    mock_client = MagicMock(spec=httpx.Client)
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = status_code
    mock_response.raise_for_status = MagicMock()
    mock_client.post.return_value = mock_response
    return mock_client


# ---------------------------------------------------------------------------
# Property 16: 이상 상황 알림 발송 불변성
# ---------------------------------------------------------------------------


@given(
    anomaly_type=sampled_from(
        ["batch_failure", "fallback_activated", "latency_exceeded"]
    )
)
@settings(max_examples=20)
def test_property16_every_anomaly_triggers_exactly_one_notification(
    anomaly_type: str,
) -> None:
    """**Validates: Requirements 10.3**

    모든 이상 상황 유형에 대해 check_and_alert() 한 번 호출 시
    알림 채널(웹훅 POST)이 정확히 1회 발생하는지 검증한다.

    - batch_failure      → trigger_batch_failure_alert() → send_alert() → POST ×1
    - fallback_activated → trigger_fallback_alert()      → send_alert() → POST ×1
    - latency_exceeded   → trigger_latency_alert()       → send_alert() → POST ×1

    어떤 이상 상황도 알림 없이 묵과되지 않아야 한다.
    """
    mock_client = _make_mock_client(status_code=200)
    manager = AlertManager(
        webhook_url="https://mock-alertmanager.example.com/api/v2/alerts",
        httpx_client=mock_client,
    )

    # anomaly_type별 최소 필수 파라미터를 kwargs로 전달한다.
    kwargs: dict = {}
    if anomaly_type == "batch_failure":
        kwargs = {"error_msg": "배치 처리 실패 테스트"}
    elif anomaly_type == "fallback_activated":
        kwargs = {"user_id": "test-user-001", "reason": "캐시 미스"}
    elif anomaly_type == "latency_exceeded":
        kwargs = {"p99_ms": 15.0}

    result = manager.check_and_alert(anomaly_type, **kwargs)

    # 1) 알림 발송 성공 여부 확인
    assert result is True, (
        f"anomaly_type={anomaly_type!r} 에 대해 check_and_alert()가 "
        f"True를 반환해야 합니다 (알림 발송 성공)."
    )

    # 2) 알림 채널(웹훅 POST)이 정확히 1회 호출되었는지 확인
    assert mock_client.post.call_count == 1, (
        f"anomaly_type={anomaly_type!r} 에 대해 웹훅 POST가 정확히 1회 "
        f"호출되어야 합니다. 실제 호출 횟수: {mock_client.post.call_count}"
    )
