"""Book-Flow 공통 데이터 클래스 정의."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RiskLevel(str, Enum):
    """유저 이탈 위험 등급."""

    HIGH = "HIGH"
    LOW = "LOW"


# ---------------------------------------------------------------------------
# Signal 관련 모델
# ---------------------------------------------------------------------------


@dataclass
class ReadingSignal:
    """독서 중간 신호 이벤트.

    event_type: "page_exit" | "speed_drop" | "session_end"
    """

    user_id: str
    book_id: str
    event_type: str
    timestamp: datetime
    page_number: Optional[int] = None
    reading_speed_wpm: Optional[float] = None  # 분당 단어 수
    session_start: Optional[datetime] = None
    session_end: Optional[datetime] = None


# ---------------------------------------------------------------------------
# Risk Classifier 관련 모델
# ---------------------------------------------------------------------------


@dataclass
class RiskAssessment:
    """유저 이탈 위험 등급 판정 결과."""

    user_id: str
    risk_level: RiskLevel
    completed_books_last_30d: int
    subscription_months: int
    assessed_at: datetime
    fallback_reason: Optional[str] = None  # 데이터 조회 불가 시 사유


# ---------------------------------------------------------------------------
# Recommendation 관련 모델
# ---------------------------------------------------------------------------


@dataclass
class RecommendedBook:
    """추천 도서 정보."""

    book_id: str
    title: str
    author: str
    estimated_reading_hours: float
    engagement_score: float  # 몰입도 지수
    recommendation_rank: int
    total_pages: int = 0
    genre: Optional[str] = None


@dataclass
class RecommendationResult:
    """추천 엔진 결과.

    strategy: "high_risk" | "low_risk" | "cold_start" | "fallback"
    """

    user_id: str
    risk_level: RiskLevel
    strategy: str
    books: list[RecommendedBook]
    generated_at: datetime


# ---------------------------------------------------------------------------
# Cache 관련 모델
# ---------------------------------------------------------------------------


@dataclass
class CachedRecommendation:
    """Redis에 저장되는 캐시 항목."""

    user_id: str
    result: RecommendationResult
    reasons: dict[str, str]  # book_id → 추천 사유 문구
    ab_group: str
    cached_at: datetime
    expires_at: datetime


# ---------------------------------------------------------------------------
# Serving API 관련 모델
# ---------------------------------------------------------------------------


@dataclass
class RecommendationResponse:
    """Serving API 응답 모델.

    source: "cache" | "fallback_prev" | "fallback_popular"
    """

    user_id: str
    risk_level: str
    books: list[RecommendedBook]
    reasons: dict[str, str]
    strategy: str
    source: str
    served_at: datetime
    is_fallback: bool = False


# ---------------------------------------------------------------------------
# Batch 관련 모델
# ---------------------------------------------------------------------------


@dataclass
class BatchReport:
    """배치 처리 완료 리포트."""

    total_users: int
    processed_users: int
    failed_users: int
    elapsed_seconds: float
    sla_met: bool  # 06:00 이전 완료 여부
    started_at: datetime
    completed_at: datetime
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Monitoring / LLM 관련 모델
# ---------------------------------------------------------------------------


@dataclass
class LLMInferenceLog:
    """LLM 추론 요청 로그 (Langfuse 전송용)."""

    user_id: str
    book_id: str
    model_name: str
    ab_group: str
    generated_reason: str
    latency_ms: float
    logged_at: datetime
    success: bool = True
    error_message: Optional[str] = None
