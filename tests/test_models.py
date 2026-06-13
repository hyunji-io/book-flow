"""src/models.py 공통 데이터 클래스 단위 테스트."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
# RiskLevel
# ---------------------------------------------------------------------------


class TestRiskLevel:
    def test_values(self) -> None:
        assert RiskLevel.HIGH.value == "HIGH"
        assert RiskLevel.LOW.value == "LOW"

    def test_str_enum(self) -> None:
        # str 서브클래스이므로 문자열 비교 가능
        assert RiskLevel.HIGH == "HIGH"
        assert RiskLevel.LOW == "LOW"


# ---------------------------------------------------------------------------
# ReadingSignal
# ---------------------------------------------------------------------------


class TestReadingSignal:
    def test_page_exit_signal(self) -> None:
        now = datetime.now(tz=timezone.utc)
        sig = ReadingSignal(
            user_id="u1",
            book_id="b1",
            event_type="page_exit",
            timestamp=now,
            page_number=100,
        )
        assert sig.user_id == "u1"
        assert sig.book_id == "b1"
        assert sig.event_type == "page_exit"
        assert sig.page_number == 100
        assert sig.reading_speed_wpm is None
        assert sig.session_start is None
        assert sig.session_end is None

    def test_speed_drop_signal(self) -> None:
        now = datetime.now(tz=timezone.utc)
        sig = ReadingSignal(
            user_id="u1",
            book_id="b1",
            event_type="speed_drop",
            timestamp=now,
            reading_speed_wpm=80.0,
        )
        assert sig.reading_speed_wpm == 80.0

    def test_session_signal(self) -> None:
        start = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)
        end = datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc)
        sig = ReadingSignal(
            user_id="u1",
            book_id="b1",
            event_type="session_end",
            timestamp=end,
            session_start=start,
            session_end=end,
        )
        assert sig.session_start == start
        assert sig.session_end == end


# ---------------------------------------------------------------------------
# RiskAssessment
# ---------------------------------------------------------------------------


class TestRiskAssessment:
    def test_high_risk_assessment(self) -> None:
        now = datetime.now(tz=timezone.utc)
        assessment = RiskAssessment(
            user_id="u1",
            risk_level=RiskLevel.HIGH,
            completed_books_last_30d=0,
            subscription_months=4,
            assessed_at=now,
        )
        assert assessment.risk_level == RiskLevel.HIGH
        assert assessment.fallback_reason is None

    def test_fallback_reason_is_set(self) -> None:
        now = datetime.now(tz=timezone.utc)
        assessment = RiskAssessment(
            user_id="u1",
            risk_level=RiskLevel.LOW,
            completed_books_last_30d=0,
            subscription_months=0,
            assessed_at=now,
            fallback_reason="DB connection timeout",
        )
        assert assessment.risk_level == RiskLevel.LOW
        assert assessment.fallback_reason == "DB connection timeout"


# ---------------------------------------------------------------------------
# RecommendedBook
# ---------------------------------------------------------------------------


class TestRecommendedBook:
    def test_defaults(self) -> None:
        book = RecommendedBook(
            book_id="b1",
            title="책 제목",
            author="저자",
            estimated_reading_hours=2.0,
            engagement_score=0.9,
            recommendation_rank=1,
        )
        assert book.total_pages == 0
        assert book.genre is None

    def test_full_fields(self) -> None:
        book = RecommendedBook(
            book_id="b1",
            title="책 제목",
            author="저자",
            estimated_reading_hours=2.0,
            engagement_score=0.9,
            recommendation_rank=1,
            total_pages=300,
            genre="SF",
        )
        assert book.total_pages == 300
        assert book.genre == "SF"


# ---------------------------------------------------------------------------
# RecommendationResult
# ---------------------------------------------------------------------------


class TestRecommendationResult:
    def test_strategies(self) -> None:
        now = datetime.now(tz=timezone.utc)
        for strategy in ("high_risk", "low_risk", "cold_start", "fallback"):
            result = RecommendationResult(
                user_id="u1",
                risk_level=RiskLevel.LOW,
                strategy=strategy,
                books=[],
                generated_at=now,
            )
            assert result.strategy == strategy


# ---------------------------------------------------------------------------
# CachedRecommendation
# ---------------------------------------------------------------------------


class TestCachedRecommendation:
    def test_cached_recommendation_fields(self) -> None:
        now = datetime.now(tz=timezone.utc)
        result = RecommendationResult(
            user_id="u1",
            risk_level=RiskLevel.LOW,
            strategy="low_risk",
            books=[],
            generated_at=now,
        )
        cached = CachedRecommendation(
            user_id="u1",
            result=result,
            reasons={"b1": "비슷한 분위기예요."},
            ab_group="control",
            cached_at=now,
            expires_at=now + timedelta(hours=36),
        )
        assert cached.reasons["b1"] == "비슷한 분위기예요."
        assert cached.ab_group == "control"
        assert cached.expires_at > cached.cached_at


# ---------------------------------------------------------------------------
# RecommendationResponse
# ---------------------------------------------------------------------------


class TestRecommendationResponse:
    def test_source_values(self) -> None:
        now = datetime.now(tz=timezone.utc)
        for source in ("cache", "fallback_prev", "fallback_popular"):
            resp = RecommendationResponse(
                user_id="u1",
                risk_level="LOW",
                books=[],
                reasons={},
                strategy="low_risk",
                source=source,
                served_at=now,
            )
            assert resp.source == source
            assert resp.is_fallback is False

    def test_fallback_flag(self) -> None:
        now = datetime.now(tz=timezone.utc)
        resp = RecommendationResponse(
            user_id="u1",
            risk_level="LOW",
            books=[],
            reasons={},
            strategy="fallback",
            source="fallback_popular",
            served_at=now,
            is_fallback=True,
        )
        assert resp.is_fallback is True


# ---------------------------------------------------------------------------
# BatchReport
# ---------------------------------------------------------------------------


class TestBatchReport:
    def test_required_fields_present(self) -> None:
        now = datetime.now(tz=timezone.utc)
        report = BatchReport(
            total_users=500,
            processed_users=490,
            failed_users=10,
            elapsed_seconds=7200.0,
            sla_met=True,
            started_at=now,
            completed_at=now + timedelta(hours=2),
        )
        # 필수 5개 필드 모두 존재
        assert report.total_users == 500
        assert report.processed_users == 490
        assert report.failed_users == 10
        assert report.elapsed_seconds == 7200.0
        assert report.sla_met is True

    def test_errors_default_empty(self) -> None:
        now = datetime.now(tz=timezone.utc)
        report = BatchReport(
            total_users=100,
            processed_users=100,
            failed_users=0,
            elapsed_seconds=1800.0,
            sla_met=True,
            started_at=now,
            completed_at=now + timedelta(minutes=30),
        )
        assert report.errors == []

    def test_sla_not_met(self) -> None:
        now = datetime.now(tz=timezone.utc)
        report = BatchReport(
            total_users=1000,
            processed_users=800,
            failed_users=200,
            elapsed_seconds=20000.0,
            sla_met=False,
            started_at=now,
            completed_at=now + timedelta(hours=5, minutes=34),
        )
        assert report.sla_met is False


# ---------------------------------------------------------------------------
# LLMInferenceLog
# ---------------------------------------------------------------------------


class TestLLMInferenceLog:
    def test_required_fields(self) -> None:
        now = datetime.now(tz=timezone.utc)
        log = LLMInferenceLog(
            user_id="u1",
            book_id="b1",
            model_name="exaone-3.5",
            ab_group="experiment",
            generated_reason="분량이 딱 좋아요.",
            latency_ms=320.0,
            logged_at=now,
        )
        # Requirement 10.1: model_name, ab_group, generated_reason, latency_ms 필수
        assert log.model_name == "exaone-3.5"
        assert log.ab_group == "experiment"
        assert log.generated_reason == "분량이 딱 좋아요."
        assert log.latency_ms == 320.0
        assert log.success is True

    def test_failure_log(self) -> None:
        now = datetime.now(tz=timezone.utc)
        log = LLMInferenceLog(
            user_id="u1",
            book_id="b1",
            model_name="llama-3.3",
            ab_group="control",
            generated_reason="",
            latency_ms=3001.0,
            logged_at=now,
            success=False,
            error_message="timeout after 3s",
        )
        assert log.success is False
        assert log.error_message == "timeout after 3s"
