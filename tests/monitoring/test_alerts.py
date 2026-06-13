"""AlertManager 단위 테스트.

Requirements: 10.3

테스트 범위
-----------
- AlertType Enum 값 검증
- AlertPayload 직렬화
- send_alert(): 성공 / HTTP 오류 / 타임아웃 / webhook_url 미설정
- trigger_batch_failure_alert()
- trigger_fallback_alert()
- trigger_latency_alert()
- webhook_url 로드: 인자 > 환경 변수 > 설정 파일 우선순위
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.monitoring.alerts import (
    AlertManager,
    AlertPayload,
    AlertType,
    DEFAULT_LATENCY_THRESHOLD_MS,
)


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------


def _make_mock_client(status_code: int = 200) -> MagicMock:
    """지정된 상태 코드를 반환하는 httpx.Client mock을 생성한다."""
    mock_client = MagicMock(spec=httpx.Client)
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = status_code
    mock_response.raise_for_status = MagicMock()  # 성공 시 아무 일도 일어나지 않음
    mock_client.post.return_value = mock_response
    return mock_client


def _make_error_client(exception: Exception) -> MagicMock:
    """post() 호출 시 예외를 발생시키는 httpx.Client mock을 생성한다."""
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.post.side_effect = exception
    return mock_client


# ---------------------------------------------------------------------------
# AlertType 테스트
# ---------------------------------------------------------------------------


class TestAlertType:
    def test_alert_type_values(self) -> None:
        assert AlertType.BATCH_FAILURE.value == "BATCH_FAILURE"
        assert AlertType.FALLBACK_ACTIVATED.value == "FALLBACK_ACTIVATED"
        assert AlertType.LATENCY_EXCEEDED.value == "LATENCY_EXCEEDED"

    def test_alert_type_is_string_enum(self) -> None:
        # str Enum이므로 문자열 비교 가능
        assert AlertType.BATCH_FAILURE == "BATCH_FAILURE"
        assert AlertType.FALLBACK_ACTIVATED == "FALLBACK_ACTIVATED"
        assert AlertType.LATENCY_EXCEEDED == "LATENCY_EXCEEDED"


# ---------------------------------------------------------------------------
# AlertPayload 테스트
# ---------------------------------------------------------------------------


class TestAlertPayload:
    def test_to_dict_contains_required_keys(self) -> None:
        payload = AlertPayload(
            alert_type=AlertType.BATCH_FAILURE,
            summary="배치 실패",
            details={"error_message": "타임아웃"},
        )
        d = payload.to_dict()

        assert "alert_type" in d
        assert "summary" in d
        assert "details" in d
        assert "fired_at" in d
        assert "channel" in d

    def test_to_dict_serializes_alert_type_as_string(self) -> None:
        payload = AlertPayload(
            alert_type=AlertType.LATENCY_EXCEEDED,
            summary="레이턴시 초과",
            details={"p99_ms": 15.0},
        )
        d = payload.to_dict()
        assert d["alert_type"] == "LATENCY_EXCEEDED"

    def test_to_dict_fired_at_is_iso_string(self) -> None:
        now = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
        payload = AlertPayload(
            alert_type=AlertType.BATCH_FAILURE,
            summary="테스트",
            details={},
            fired_at=now,
        )
        d = payload.to_dict()
        # ISO 형식 문자열인지 확인
        assert "2024-01-15" in d["fired_at"]

    def test_to_dict_includes_details(self) -> None:
        details: dict[str, Any] = {"key": "value", "count": 42}
        payload = AlertPayload(
            alert_type=AlertType.FALLBACK_ACTIVATED,
            summary="Fallback",
            details=details,
        )
        d = payload.to_dict()
        assert d["details"] == details


# ---------------------------------------------------------------------------
# AlertManager 초기화 테스트
# ---------------------------------------------------------------------------


class TestAlertManagerInit:
    def test_webhook_url_set_directly(self) -> None:
        manager = AlertManager(webhook_url="https://example.com/webhook")
        assert manager.webhook_url == "https://example.com/webhook"

    def test_webhook_url_from_env_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://env.example.com/hook")
        manager = AlertManager()
        assert manager.webhook_url == "https://env.example.com/hook"

    def test_webhook_url_from_config_file(self, tmp_path: Any) -> None:
        config_content = "alerts:\n  webhook_url: 'https://config.example.com/hook'\n"
        config_file = tmp_path / "alerts.yaml"
        config_file.write_text(config_content)

        # 환경 변수 없이 설정 파일에서만 로드
        with patch.dict(os.environ, {}, clear=False):
            if "ALERT_WEBHOOK_URL" in os.environ:
                del os.environ["ALERT_WEBHOOK_URL"]
            manager = AlertManager(config_path=str(config_file))

        assert manager.webhook_url == "https://config.example.com/hook"

    def test_webhook_url_direct_takes_priority_over_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://env.example.com/hook")
        manager = AlertManager(webhook_url="https://direct.example.com/hook")
        # 인자로 직접 전달한 URL이 우선
        assert manager.webhook_url == "https://direct.example.com/hook"

    def test_default_alert_channel(self) -> None:
        manager = AlertManager(webhook_url="https://example.com/webhook")
        assert manager.alert_channel == "grafana"

    def test_custom_alert_channel(self) -> None:
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            alert_channel="slack",
        )
        assert manager.alert_channel == "slack"

    def test_empty_webhook_url_when_no_config(self, tmp_path: Any) -> None:
        """설정 없을 때 webhook_url은 빈 문자열."""
        nonexistent = str(tmp_path / "nonexistent.yaml")
        with patch.dict(os.environ, {}, clear=False):
            if "ALERT_WEBHOOK_URL" in os.environ:
                del os.environ["ALERT_WEBHOOK_URL"]
            manager = AlertManager(config_path=nonexistent)
        assert manager.webhook_url == ""


# ---------------------------------------------------------------------------
# send_alert() 테스트
# ---------------------------------------------------------------------------


class TestSendAlert:
    def test_send_alert_success(self) -> None:
        mock_client = _make_mock_client(status_code=200)
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.send_alert(
            AlertType.BATCH_FAILURE,
            {"error_message": "배치 타임아웃"},
        )

        assert result is True
        mock_client.post.assert_called_once()

    def test_send_alert_posts_to_correct_url(self) -> None:
        mock_client = _make_mock_client()
        url = "https://alertmanager.example.com/api/v2/alerts"
        manager = AlertManager(webhook_url=url, httpx_client=mock_client)

        manager.send_alert(AlertType.FALLBACK_ACTIVATED, {"user_id": "u1"})

        call_args = mock_client.post.call_args
        assert call_args[0][0] == url

    def test_send_alert_payload_contains_alert_type(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.send_alert(AlertType.LATENCY_EXCEEDED, {"p99_ms": 12.0})

        call_kwargs = mock_client.post.call_args[1]
        payload = call_kwargs["json"]
        assert payload["alert_type"] == "LATENCY_EXCEEDED"

    def test_send_alert_http_error_returns_false(self) -> None:
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "서버 오류", request=MagicMock(), response=mock_response
        )
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.return_value = mock_response

        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.send_alert(AlertType.BATCH_FAILURE, {"error_message": "오류"})
        assert result is False

    def test_send_alert_timeout_returns_false(self) -> None:
        mock_client = _make_error_client(httpx.TimeoutException("타임아웃"))
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.send_alert(AlertType.BATCH_FAILURE, {})
        assert result is False

    def test_send_alert_request_error_returns_false(self) -> None:
        mock_client = _make_error_client(
            httpx.RequestError("연결 거부", request=MagicMock())
        )
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.send_alert(AlertType.FALLBACK_ACTIVATED, {})
        assert result is False

    def test_send_alert_unexpected_exception_returns_false(self) -> None:
        mock_client = _make_error_client(RuntimeError("예기치 않은 오류"))
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.send_alert(AlertType.LATENCY_EXCEEDED, {})
        assert result is False

    def test_send_alert_without_webhook_url_returns_false(self, tmp_path: Any) -> None:
        """webhook_url이 빈 문자열이면 발송하지 않고 False를 반환한다."""
        nonexistent = str(tmp_path / "nonexistent.yaml")
        with patch.dict(os.environ, {}, clear=False):
            if "ALERT_WEBHOOK_URL" in os.environ:
                del os.environ["ALERT_WEBHOOK_URL"]
            manager = AlertManager(config_path=nonexistent)

        result = manager.send_alert(AlertType.BATCH_FAILURE, {"error_message": "오류"})
        assert result is False

    def test_send_alert_content_type_header(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.send_alert(AlertType.BATCH_FAILURE, {})

        call_kwargs = mock_client.post.call_args[1]
        assert call_kwargs["headers"]["Content-Type"] == "application/json"

    def test_send_alert_channel_in_payload(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            alert_channel="pagerduty",
            httpx_client=mock_client,
        )

        manager.send_alert(AlertType.LATENCY_EXCEEDED, {"p99_ms": 20.0})

        call_kwargs = mock_client.post.call_args[1]
        assert call_kwargs["json"]["channel"] == "pagerduty"


# ---------------------------------------------------------------------------
# trigger_batch_failure_alert() 테스트
# ---------------------------------------------------------------------------


class TestTriggerBatchFailureAlert:
    def test_calls_send_alert_with_batch_failure_type(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.trigger_batch_failure_alert("배치 처리 타임아웃")

        assert result is True
        call_kwargs = mock_client.post.call_args[1]
        assert call_kwargs["json"]["alert_type"] == "BATCH_FAILURE"

    def test_error_message_included_in_details(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.trigger_batch_failure_alert("SLA 초과: 06:00 미완료")

        call_kwargs = mock_client.post.call_args[1]
        details = call_kwargs["json"]["details"]
        assert details["error_message"] == "SLA 초과: 06:00 미완료"
        assert details["alert_source"] == "batch_processor"

    def test_returns_false_on_failure(self) -> None:
        mock_client = _make_error_client(httpx.TimeoutException("타임아웃"))
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.trigger_batch_failure_alert("배치 오류")
        assert result is False


# ---------------------------------------------------------------------------
# trigger_fallback_alert() 테스트
# ---------------------------------------------------------------------------


class TestTriggerFallbackAlert:
    def test_calls_send_alert_with_fallback_type(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.trigger_fallback_alert("user-001", "캐시 미스")

        assert result is True
        call_kwargs = mock_client.post.call_args[1]
        assert call_kwargs["json"]["alert_type"] == "FALLBACK_ACTIVATED"

    def test_user_id_and_reason_in_details(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.trigger_fallback_alert("user-xyz", "배치 실패로 인한 Fallback")

        call_kwargs = mock_client.post.call_args[1]
        details = call_kwargs["json"]["details"]
        assert details["user_id"] == "user-xyz"
        assert details["reason"] == "배치 실패로 인한 Fallback"
        assert details["alert_source"] == "fallback_handler"

    def test_returns_false_on_failure(self) -> None:
        mock_client = _make_error_client(
            httpx.RequestError("연결 실패", request=MagicMock())
        )
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.trigger_fallback_alert("user-001", "오류")
        assert result is False


# ---------------------------------------------------------------------------
# trigger_latency_alert() 테스트
# ---------------------------------------------------------------------------


class TestTriggerLatencyAlert:
    def test_calls_send_alert_with_latency_type(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.trigger_latency_alert(p99_ms=15.0)

        assert result is True
        call_kwargs = mock_client.post.call_args[1]
        assert call_kwargs["json"]["alert_type"] == "LATENCY_EXCEEDED"

    def test_details_contain_p99_and_threshold(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.trigger_latency_alert(p99_ms=12.5, threshold_ms=10.0)

        call_kwargs = mock_client.post.call_args[1]
        details = call_kwargs["json"]["details"]
        assert details["p99_ms"] == 12.5
        assert details["threshold_ms"] == 10.0
        assert details["alert_source"] == "serving_api"

    def test_details_contain_excess_ms(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.trigger_latency_alert(p99_ms=12.5, threshold_ms=10.0)

        call_kwargs = mock_client.post.call_args[1]
        details = call_kwargs["json"]["details"]
        assert details["excess_ms"] == pytest.approx(2.5, abs=0.001)

    def test_default_threshold_is_10ms(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.trigger_latency_alert(p99_ms=11.0)

        call_kwargs = mock_client.post.call_args[1]
        details = call_kwargs["json"]["details"]
        assert details["threshold_ms"] == DEFAULT_LATENCY_THRESHOLD_MS

    def test_returns_false_on_failure(self) -> None:
        mock_client = _make_error_client(httpx.TimeoutException("타임아웃"))
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        result = manager.trigger_latency_alert(p99_ms=20.0)
        assert result is False

    def test_custom_threshold(self) -> None:
        mock_client = _make_mock_client()
        manager = AlertManager(
            webhook_url="https://example.com/webhook",
            httpx_client=mock_client,
        )

        manager.trigger_latency_alert(p99_ms=55.0, threshold_ms=50.0)

        call_kwargs = mock_client.post.call_args[1]
        details = call_kwargs["json"]["details"]
        assert details["threshold_ms"] == 50.0
        assert details["excess_ms"] == pytest.approx(5.0, abs=0.001)


# ---------------------------------------------------------------------------
# 설정 파일 로드 테스트
# ---------------------------------------------------------------------------


class TestConfigFileLoading:
    def test_loads_webhook_url_from_yaml(self, tmp_path: Any) -> None:
        config = tmp_path / "alerts.yaml"
        config.write_text(
            "alerts:\n  webhook_url: 'https://grafana.company.com/webhook'\n"
        )

        with patch.dict(os.environ, {}, clear=False):
            if "ALERT_WEBHOOK_URL" in os.environ:
                del os.environ["ALERT_WEBHOOK_URL"]
            manager = AlertManager(config_path=str(config))

        assert manager.webhook_url == "https://grafana.company.com/webhook"

    def test_env_var_overrides_config_file(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = tmp_path / "alerts.yaml"
        config.write_text(
            "alerts:\n  webhook_url: 'https://config.example.com/webhook'\n"
        )
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://env.example.com/webhook")

        manager = AlertManager(config_path=str(config))
        # 환경 변수가 설정 파일보다 우선
        assert manager.webhook_url == "https://env.example.com/webhook"

    def test_invalid_yaml_falls_back_to_empty(self, tmp_path: Any) -> None:
        config = tmp_path / "alerts.yaml"
        config.write_text("::invalid yaml::")

        with patch.dict(os.environ, {}, clear=False):
            if "ALERT_WEBHOOK_URL" in os.environ:
                del os.environ["ALERT_WEBHOOK_URL"]
            manager = AlertManager(config_path=str(config))

        assert manager.webhook_url == ""

    def test_missing_webhook_url_key_in_config(self, tmp_path: Any) -> None:
        config = tmp_path / "alerts.yaml"
        config.write_text("alerts:\n  channel: grafana\n")

        with patch.dict(os.environ, {}, clear=False):
            if "ALERT_WEBHOOK_URL" in os.environ:
                del os.environ["ALERT_WEBHOOK_URL"]
            manager = AlertManager(config_path=str(config))

        assert manager.webhook_url == ""
