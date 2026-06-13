"""Book-Flow 공통 pytest fixture 및 설정."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Generator

import pytest

from src.models import (
    BatchReport,
    CachedRecommendation,
    LLMInferenceLog,
    ReadingSignal,
    RecommendationResponse,
    RecommendationResult,
    RecommendedBook,
    RiskAssessment,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# 공통 시각 fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def now() -> datetime:
    """현재 UTC 시각."""
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# 기본 모델 fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_user_id() -> str:
    return "user-test-001"


@pytest.fixture
def sample_book_id() -> str:
    return "book-test-001"


@pytest.fixture
def sample_reading_signal(
    sample_user_id: str, sample_book_id: str, now: datetime
) -> ReadingSignal:
    return ReadingSignal(
        user_id=sample_user_id,
        book_id=sample_book_id,
        event_type="page_exit",
        timestamp=now,
        page_number=42,
    )


@pytest.fixture
def high_risk_assessment(sample_user_id: str, now: datetime) -> RiskAssessment:
    """HIGH 위험 유저 판정 결과 (구독 4개월, 최근 30일 완독 0건)."""
    return RiskAssessment(
        user_id=sample_user_id,
        risk_level=RiskLevel.HIGH,
        completed_books_last_30d=0,
        subscription_months=4,
        assessed_at=now,
    )


@pytest.fixture
def low_risk_assessment(sample_user_id: str, now: datetime) -> RiskAssessment:
    """LOW 위험 유저 판정 결과."""
    return RiskAssessment(
        user_id=sample_user_id,
        risk_level=RiskLevel.LOW,
        completed_books_last_30d=2,
        subscription_months=12,
        assessed_at=now,
    )


@pytest.fixture
def sample_recommended_book(sample_book_id: str) -> RecommendedBook:
    return RecommendedBook(
        book_id=sample_book_id,
        title="테스트 도서",
        author="테스트 작가",
        estimated_reading_hours=3.5,
        engagement_score=0.85,
        recommendation_rank=1,
        total_pages=200,
        genre="소설",
    )


@pytest.fixture
def sample_recommendation_result(
    sample_user_id: str,
    sample_recommended_book: RecommendedBook,
    now: datetime,
) -> RecommendationResult:
    return RecommendationResult(
        user_id=sample_user_id,
        risk_level=RiskLevel.LOW,
        strategy="low_risk",
        books=[sample_recommended_book],
        generated_at=now,
    )


@pytest.fixture
def sample_cached_recommendation(
    sample_user_id: str,
    sample_recommendation_result: RecommendationResult,
    sample_book_id: str,
    now: datetime,
) -> CachedRecommendation:
    from datetime import timedelta

    return CachedRecommendation(
        user_id=sample_user_id,
        result=sample_recommendation_result,
        reasons={sample_book_id: "최근 읽으신 책과 비슷한 분위기예요."},
        ab_group="control",
        cached_at=now,
        expires_at=now + timedelta(hours=36),
    )


@pytest.fixture
def sample_recommendation_response(
    sample_user_id: str,
    sample_recommended_book: RecommendedBook,
    sample_book_id: str,
    now: datetime,
) -> RecommendationResponse:
    return RecommendationResponse(
        user_id=sample_user_id,
        risk_level=RiskLevel.LOW.value,
        books=[sample_recommended_book],
        reasons={sample_book_id: "최근 읽으신 책과 비슷한 분위기예요."},
        strategy="low_risk",
        source="cache",
        served_at=now,
        is_fallback=False,
    )


@pytest.fixture
def sample_batch_report(now: datetime) -> BatchReport:
    from datetime import timedelta

    return BatchReport(
        total_users=1000,
        processed_users=995,
        failed_users=5,
        elapsed_seconds=3600.0,
        sla_met=True,
        started_at=now,
        completed_at=now + timedelta(hours=1),
    )


@pytest.fixture
def sample_llm_inference_log(
    sample_user_id: str,
    sample_book_id: str,
    now: datetime,
) -> LLMInferenceLog:
    return LLMInferenceLog(
        user_id=sample_user_id,
        book_id=sample_book_id,
        model_name="exaone-3.5-7.8b",
        ab_group="experiment",
        generated_reason="짧고 완독하기 좋은 분량이에요.",
        latency_ms=450.0,
        logged_at=now,
        success=True,
    )
