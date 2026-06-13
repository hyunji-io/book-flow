"""Prometheus 메트릭 정의 모듈.

Requirements: 10.2

모든 메트릭은 모듈 수준 싱글턴으로 정의한다.
테스트 가능성을 위해 `create_metrics(registry=...)` 팩토리 함수를 제공한다.
프로덕션 코드에서는 모듈 수준 상수(METRICS)를 사용한다.

메트릭 목록
-----------
recommendation_cache_hit_total      Counter   캐시 히트 횟수
recommendation_fallback_total       Counter   Fallback 활성화 횟수 (reason 레이블 포함)
serving_latency_seconds             Histogram 요청별 서빙 레이턴시 (path 레이블 포함)
batch_completion_success            Counter   배치 처리 성공 완료 횟수
batch_sla_violation_total           Counter   배치 SLA 위반(06:00 미완료) 횟수
"""

from __future__ import annotations

from dataclasses import dataclass, field

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    REGISTRY,
)


# ---------------------------------------------------------------------------
# 히스토그램 버킷 (레이턴시 단위: 초)
# ---------------------------------------------------------------------------

_LATENCY_BUCKETS = (
    0.001,  # 1ms
    0.005,  # 5ms
    0.010,  # 10ms  <- P99 목표
    0.025,  # 25ms
    0.050,  # 50ms
    0.100,  # 100ms
    0.200,  # 200ms <- Fallback 목표
    0.500,  # 500ms
    1.0,  # 1s
    2.5,  # 2.5s
    5.0,  # 5s
)


# ---------------------------------------------------------------------------
# 메트릭 컨테이너
# ---------------------------------------------------------------------------


@dataclass
class BookFlowMetrics:
    """Book-Flow Prometheus 메트릭 컨테이너.

    모든 필드는 prometheus_client 메트릭 객체이다.
    registry 필드를 통해 격리된 스크레이프가 가능하다.
    """

    recommendation_cache_hit_total: Counter
    """캐시 히트 횟수."""

    recommendation_fallback_total: Counter
    """Fallback 활성화 횟수.

    Labels
    ------
    reason : str
        FallbackReason 값 ("CACHE_MISS" | "BATCH_FAILURE" | "INFRA_FAILURE")
    """

    serving_latency_seconds: Histogram
    """요청별 서빙 레이턴시 히스토그램.

    Labels
    ------
    path : str
        요청 경로 (예: "/v1/recommendations/user123", "/v1/health")
    method : str
        HTTP 메서드 (예: "GET")
    status_code : str
        HTTP 응답 상태 코드 (예: "200", "422")
    """

    batch_completion_success: Counter
    """배치 처리 성공 완료 횟수."""

    batch_sla_violation_total: Counter
    """배치 SLA 위반(06:00 미완료) 횟수."""

    registry: CollectorRegistry = field(default_factory=lambda: REGISTRY)
    """메트릭이 등록된 CollectorRegistry. generate_latest()에 사용한다."""


# ---------------------------------------------------------------------------
# 팩토리 함수
# ---------------------------------------------------------------------------


def create_metrics(registry: CollectorRegistry = REGISTRY) -> BookFlowMetrics:
    """BookFlowMetrics 인스턴스를 생성한다.

    Parameters
    ----------
    registry:
        메트릭을 등록할 CollectorRegistry.
        기본값은 prometheus_client의 전역 REGISTRY.
        테스트에서는 격리된 CollectorRegistry()를 주입하여 메트릭 충돌을 방지한다.

    Returns
    -------
    BookFlowMetrics
        생성된 메트릭 컨테이너.
    """
    cache_hit = Counter(
        name="recommendation_cache_hit_total",
        documentation="Total number of recommendation cache hits",
        registry=registry,
    )

    fallback_total = Counter(
        name="recommendation_fallback_total",
        documentation="Total number of recommendation fallback activations",
        labelnames=["reason"],
        registry=registry,
    )

    latency_histogram = Histogram(
        name="serving_latency_seconds",
        documentation="Serving request latency in seconds",
        labelnames=["path", "method", "status_code"],
        buckets=_LATENCY_BUCKETS,
        registry=registry,
    )

    batch_success = Counter(
        name="batch_completion_success",
        documentation="Total number of successful batch completions",
        registry=registry,
    )

    batch_sla_violation = Counter(
        name="batch_sla_violation_total",
        documentation="Total number of batch SLA violations (not completed before 06:00)",
        registry=registry,
    )

    return BookFlowMetrics(
        recommendation_cache_hit_total=cache_hit,
        recommendation_fallback_total=fallback_total,
        serving_latency_seconds=latency_histogram,
        batch_completion_success=batch_success,
        batch_sla_violation_total=batch_sla_violation,
        registry=registry,
    )


# ---------------------------------------------------------------------------
# 모듈 수준 싱글턴 (프로덕션 사용)
# ---------------------------------------------------------------------------

METRICS: BookFlowMetrics = create_metrics()
"""전역 메트릭 싱글턴. 프로덕션 코드에서는 이 객체를 사용한다."""
