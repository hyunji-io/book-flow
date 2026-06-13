"""Book-Flow 커스텀 예외 클래스 정의."""

from __future__ import annotations

from typing import Optional


class BookFlowError(Exception):
    """Book-Flow 시스템의 최상위 예외 클래스."""

    def __init__(self, message: str, cause: Optional[Exception] = None) -> None:
        super().__init__(message)
        self.cause = cause

    def __str__(self) -> str:
        base = super().__str__()
        if self.cause is not None:
            return f"{base} (caused by: {self.cause!r})"
        return base


class RiskClassificationError(BookFlowError):
    """Risk_Classifier 관련 오류.

    유저 독서 이력 조회 실패, 등급 판정 실패 등에서 발생한다.
    이 예외가 발생해도 분류기는 LOW로 기본 분류하고 fallback_reason을 채워야 한다.
    """


class RecommendationError(BookFlowError):
    """Recommendation_Engine 관련 오류.

    도서 후보군 조회 실패, 추천 목록 생성 실패 등에서 발생한다.
    Fallback_Handler에 처리를 위임해야 한다.
    """


class LLMClientError(BookFlowError):
    """LLM_Client 관련 오류.

    vLLM 엔드포인트 호출 실패, 타임아웃, 응답 파싱 오류 등에서 발생한다.
    Reason_Generator는 이 예외 발생 시 규칙 기반 대체 문구로 전환해야 한다.
    """


class CacheStoreError(BookFlowError):
    """Cache_Store (Redis) 관련 오류.

    Redis 연결 실패, 읽기/쓰기 오류 등에서 발생한다.
    Serving_API는 이 예외 발생 시 Fallback_Handler에 처리를 위임해야 한다.
    """


class BatchProcessorError(BookFlowError):
    """Batch_Processor (Airflow DAG) 관련 오류.

    배치 처리 중 SLA 초과, 태스크 실패, 캐시 적재율 미달 등에서 발생한다.
    AlertManager를 통해 운영 담당자에게 알림이 발송되어야 한다.
    """
