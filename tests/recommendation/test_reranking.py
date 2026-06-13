"""rerank_score 및 RerankingWeights 단위 테스트.

Requirements covered: 3.1, 3.2
"""

from __future__ import annotations

import pytest

from src.models import RecommendedBook
from src.recommendation.reranking import (
    AVG_DAILY_SESSION_MIN,
    HIGH_RISK_WEIGHTS,
    LOW_RISK_WEIGHTS,
    WORDS_PER_PAGE,
    RerankingWeights,
    _normalize_genre,
    rerank_score,
)


# ---------------------------------------------------------------------------
# 테스트 픽스처 헬퍼
# ---------------------------------------------------------------------------


def make_book(
    book_id: str = "book-001",
    title: str = "테스트 도서",
    author: str = "홍길동",
    engagement_score: float = 7.5,
    total_pages: int = 300,
    genre: str | None = "소설",
) -> RecommendedBook:
    return RecommendedBook(
        book_id=book_id,
        title=title,
        author=author,
        estimated_reading_hours=5.0,
        engagement_score=engagement_score,
        recommendation_rank=1,
        total_pages=total_pages,
        genre=genre,
    )


def make_profile(
    avg_reading_speed_wpm: float = 200.0,
    next_billing_days: float = 30.0,
    peak_session_minutes: float = AVG_DAILY_SESSION_MIN,
    preferred_genres: list[str] | None = None,
    preferred_authors: list[str] | None = None,
    recent_books_read: list[str] | None = None,
) -> dict:
    return {
        "avg_reading_speed_wpm": avg_reading_speed_wpm,
        "next_billing_days": next_billing_days,
        "peak_session_minutes": peak_session_minutes,
        "preferred_genres": preferred_genres or [],
        "preferred_authors": preferred_authors or [],
        "recent_books_read": recent_books_read or [],
    }


# ---------------------------------------------------------------------------
# RerankingWeights 데이터 클래스 테스트
# ---------------------------------------------------------------------------


class TestRerankingWeights:
    """RerankingWeights 데이터 클래스 검증."""

    @pytest.mark.unit
    def test_high_risk_weights_are_immutable(self):
        """HIGH_RISK_WEIGHTS는 frozen dataclass이므로 변경 불가여야 한다."""
        with pytest.raises((AttributeError, TypeError)):
            HIGH_RISK_WEIGHTS.completion_feasibility = 0.99  # type: ignore[misc]

    @pytest.mark.unit
    def test_low_risk_weights_are_immutable(self):
        """LOW_RISK_WEIGHTS는 frozen dataclass이므로 변경 불가여야 한다."""
        with pytest.raises((AttributeError, TypeError)):
            LOW_RISK_WEIGHTS.engagement = 0.99  # type: ignore[misc]

    @pytest.mark.unit
    def test_high_risk_weights_sum_to_one(self):
        """HIGH_RISK_WEIGHTS의 가중치 합은 1.0이어야 한다."""
        total = (
            HIGH_RISK_WEIGHTS.completion_feasibility
            + HIGH_RISK_WEIGHTS.engagement
            + HIGH_RISK_WEIGHTS.genre_match
            + HIGH_RISK_WEIGHTS.author_match
            + HIGH_RISK_WEIGHTS.recency_penalty
        )
        assert abs(total - 1.0) < 1e-9

    @pytest.mark.unit
    def test_low_risk_weights_sum_to_one(self):
        """LOW_RISK_WEIGHTS의 가중치 합은 1.0이어야 한다."""
        total = (
            LOW_RISK_WEIGHTS.completion_feasibility
            + LOW_RISK_WEIGHTS.engagement
            + LOW_RISK_WEIGHTS.genre_match
            + LOW_RISK_WEIGHTS.author_match
            + LOW_RISK_WEIGHTS.recency_penalty
        )
        assert abs(total - 1.0) < 1e-9

    @pytest.mark.unit
    def test_high_risk_prioritizes_completion_feasibility(self):
        """Req 3.1: HIGH 가중치에서 완독 가능성이 가장 높은 가중치여야 한다."""
        assert HIGH_RISK_WEIGHTS.completion_feasibility >= HIGH_RISK_WEIGHTS.engagement
        assert HIGH_RISK_WEIGHTS.completion_feasibility >= HIGH_RISK_WEIGHTS.genre_match
        assert (
            HIGH_RISK_WEIGHTS.completion_feasibility >= HIGH_RISK_WEIGHTS.author_match
        )
        assert (
            HIGH_RISK_WEIGHTS.completion_feasibility
            >= HIGH_RISK_WEIGHTS.recency_penalty
        )

    @pytest.mark.unit
    def test_high_risk_prioritizes_engagement_second(self):
        """Req 3.2: HIGH 가중치에서 몰입도가 두 번째로 높은 가중치여야 한다."""
        assert HIGH_RISK_WEIGHTS.engagement >= HIGH_RISK_WEIGHTS.genre_match
        assert HIGH_RISK_WEIGHTS.engagement >= HIGH_RISK_WEIGHTS.author_match

    @pytest.mark.unit
    def test_low_risk_prioritizes_genre_match(self):
        """Req 3.3: LOW 가중치에서 장르 매칭이 가장 높은 가중치여야 한다."""
        assert LOW_RISK_WEIGHTS.genre_match >= LOW_RISK_WEIGHTS.completion_feasibility
        assert LOW_RISK_WEIGHTS.genre_match >= LOW_RISK_WEIGHTS.engagement
        assert LOW_RISK_WEIGHTS.genre_match >= LOW_RISK_WEIGHTS.recency_penalty

    @pytest.mark.unit
    def test_custom_weights_can_be_created(self):
        """커스텀 가중치로 RerankingWeights를 생성할 수 있어야 한다."""
        custom = RerankingWeights(
            completion_feasibility=0.2,
            engagement=0.2,
            genre_match=0.2,
            author_match=0.2,
            recency_penalty=0.2,
        )
        assert custom.completion_feasibility == 0.2


# ---------------------------------------------------------------------------
# rerank_score 점수 범위 테스트
# ---------------------------------------------------------------------------


class TestRerankScoreRange:
    """rerank_score 반환 범위 [0, 1] 검증."""

    @pytest.mark.unit
    def test_score_is_between_zero_and_one_typical(self):
        """일반적인 입력에서 점수가 [0, 1] 범위에 있어야 한다."""
        book = make_book()
        profile = make_profile(
            preferred_genres=["소설"],
            preferred_authors=["홍길동"],
        )
        score = rerank_score(book, profile, HIGH_RISK_WEIGHTS)
        assert 0.0 <= score <= 1.0

    @pytest.mark.unit
    def test_score_is_between_zero_and_one_no_match(self):
        """장르/작가 불일치 시에도 점수가 [0, 1] 범위에 있어야 한다."""
        book = make_book(genre="추리", author="이몽룡")
        profile = make_profile(
            preferred_genres=["소설"],
            preferred_authors=["홍길동"],
        )
        score = rerank_score(book, profile, LOW_RISK_WEIGHTS)
        assert 0.0 <= score <= 1.0

    @pytest.mark.unit
    def test_score_is_between_zero_and_one_zero_pages(self):
        """total_pages=0인 도서도 점수가 [0, 1] 범위에 있어야 한다."""
        book = make_book(total_pages=0)
        profile = make_profile()
        score = rerank_score(book, profile, HIGH_RISK_WEIGHTS)
        assert 0.0 <= score <= 1.0

    @pytest.mark.unit
    def test_score_is_between_zero_and_one_zero_speed(self):
        """avg_reading_speed_wpm=0인 프로파일도 점수가 [0, 1] 범위에 있어야 한다."""
        book = make_book()
        profile = make_profile(avg_reading_speed_wpm=0)
        score = rerank_score(book, profile, HIGH_RISK_WEIGHTS)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# 완독 가능성 (completion_feasibility) 테스트
# ---------------------------------------------------------------------------


class TestCompletionFeasibility:
    """완독 가능성 계산 로직 단위 검증."""

    @pytest.mark.unit
    def test_feasibility_is_1_when_book_easily_readable(self):
        """잔여 일수 내에 충분히 읽을 수 있는 짧은 도서는 feasibility = 1.0."""
        # readable_pages = (200/250) * 30 * 30 = 720 >> 100 pages
        book = make_book(total_pages=100)
        profile = make_profile(
            avg_reading_speed_wpm=200,
            next_billing_days=30,
            peak_session_minutes=30,
        )
        # completion_feasibility만 유효하도록 나머지를 0으로 설정
        weights = RerankingWeights(
            completion_feasibility=1.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(1.0)

    @pytest.mark.unit
    def test_feasibility_is_less_than_1_when_book_too_long(self):
        """읽기 속도 대비 지나치게 긴 도서는 feasibility < 1.0."""
        # readable_pages = (200/250) * 30 * 1 = 24 << 500 pages
        book = make_book(total_pages=500)
        profile = make_profile(
            avg_reading_speed_wpm=200,
            next_billing_days=1,
            peak_session_minutes=30,
        )
        weights = RerankingWeights(
            completion_feasibility=1.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score < 1.0
        assert score > 0.0

    @pytest.mark.unit
    def test_feasibility_zero_when_no_speed(self):
        """읽기 속도가 0이면 feasibility = 0.0."""
        book = make_book(total_pages=200)
        profile = make_profile(avg_reading_speed_wpm=0)
        weights = RerankingWeights(
            completion_feasibility=1.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)

    @pytest.mark.unit
    def test_feasibility_zero_when_no_billing_days(self):
        """결제일이 0이면 feasibility = 0.0."""
        book = make_book(total_pages=200)
        profile = make_profile(next_billing_days=0)
        weights = RerankingWeights(
            completion_feasibility=1.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)

    @pytest.mark.unit
    def test_feasibility_zero_when_total_pages_zero(self):
        """total_pages가 0이면 feasibility = 0.0."""
        book = make_book(total_pages=0)
        profile = make_profile(avg_reading_speed_wpm=200, next_billing_days=30)
        weights = RerankingWeights(
            completion_feasibility=1.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 몰입도 (engagement) 테스트
# ---------------------------------------------------------------------------


class TestEngagementNormalization:
    """engagement_score 정규화 (0~10 → 0~1) 검증."""

    @pytest.mark.unit
    def test_engagement_10_maps_to_1(self):
        """engagement_score=10.0 → normalized = 1.0."""
        book = make_book(engagement_score=10.0, total_pages=0)
        profile = make_profile()
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=1.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(1.0)

    @pytest.mark.unit
    def test_engagement_0_maps_to_0(self):
        """engagement_score=0.0 → normalized = 0.0."""
        book = make_book(engagement_score=0.0, total_pages=0)
        profile = make_profile()
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=1.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)

    @pytest.mark.unit
    def test_engagement_5_maps_to_05(self):
        """engagement_score=5.0 → normalized = 0.5."""
        book = make_book(engagement_score=5.0, total_pages=0)
        profile = make_profile()
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=1.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.5)

    @pytest.mark.unit
    def test_engagement_exceeding_10_clamped_to_1(self):
        """engagement_score > 10이면 1.0으로 클램핑된다."""
        book = make_book(engagement_score=15.0, total_pages=0)
        profile = make_profile()
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=1.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(1.0)

    @pytest.mark.unit
    def test_higher_engagement_gives_higher_score(self):
        """Req 3.2: 몰입도가 높을수록 점수가 높아야 한다."""
        profile = make_profile()
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=1.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        book_low = make_book(engagement_score=3.0)
        book_high = make_book(engagement_score=9.0)

        score_low = rerank_score(book_low, profile, weights)
        score_high = rerank_score(book_high, profile, weights)

        assert score_high > score_low


# ---------------------------------------------------------------------------
# 장르 매칭 (genre_match) 테스트
# ---------------------------------------------------------------------------


class TestGenreMatch:
    """장르 매칭 로직 검증."""

    @pytest.mark.unit
    def test_genre_match_is_1_when_genre_in_preferred(self):
        """선호 장르에 포함된 도서 장르 → genre_match = 1.0."""
        book = make_book(genre="소설")
        profile = make_profile(preferred_genres=["소설", "추리"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=1.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(1.0)

    @pytest.mark.unit
    def test_genre_match_is_0_when_genre_not_in_preferred(self):
        """선호 장르에 없는 도서 장르 → genre_match = 0.0."""
        book = make_book(genre="SF")
        profile = make_profile(preferred_genres=["소설", "추리"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=1.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)

    @pytest.mark.unit
    def test_genre_match_is_0_when_no_preferred_genres(self):
        """선호 장르가 없으면 genre_match = 0.0."""
        book = make_book(genre="소설")
        profile = make_profile(preferred_genres=[])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=1.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)

    @pytest.mark.unit
    def test_genre_match_is_0_when_book_has_no_genre(self):
        """도서 장르가 None이면 genre_match = 0.0."""
        book = make_book(genre=None)
        profile = make_profile(preferred_genres=["소설"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=1.0,
            author_match=0.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 작가 매칭 (author_match) 테스트
# ---------------------------------------------------------------------------


class TestAuthorMatch:
    """작가 매칭 로직 검증."""

    @pytest.mark.unit
    def test_author_match_is_1_when_author_in_preferred(self):
        """선호 작가 목록에 도서 작가가 있으면 author_match = 1.0."""
        book = make_book(author="홍길동")
        profile = make_profile(preferred_authors=["홍길동", "이몽룡"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=1.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(1.0)

    @pytest.mark.unit
    def test_author_match_is_0_when_author_not_in_preferred(self):
        """선호 작가 목록에 없는 작가 → author_match = 0.0."""
        book = make_book(author="성춘향")
        profile = make_profile(preferred_authors=["홍길동"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=1.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)

    @pytest.mark.unit
    def test_author_match_is_0_when_no_preferred_authors(self):
        """선호 작가가 없으면 author_match = 0.0."""
        book = make_book(author="홍길동")
        profile = make_profile(preferred_authors=[])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=1.0,
            recency_penalty=0.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 최근 읽은 책 패널티 (recency_penalty) 테스트
# ---------------------------------------------------------------------------


class TestRecencyPenalty:
    """최근 읽은 책 패널티 로직 검증."""

    @pytest.mark.unit
    def test_recency_penalty_is_1_when_book_not_in_recent(self):
        """최근 읽은 목록에 없는 도서 → 패널티 없음(1.0)."""
        book = make_book(book_id="new-book")
        profile = make_profile(recent_books_read=["old-book-1", "old-book-2"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=1.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(1.0)

    @pytest.mark.unit
    def test_recency_penalty_is_0_2_when_book_in_recent(self):
        """최근 읽은 목록에 있는 도서 → 강한 패널티(0.2)."""
        book = make_book(book_id="already-read")
        profile = make_profile(recent_books_read=["already-read", "other-book"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=1.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(0.2)

    @pytest.mark.unit
    def test_recency_penalty_is_1_when_recent_list_empty(self):
        """최근 읽은 목록이 비어있으면 패널티 없음(1.0)."""
        book = make_book(book_id="any-book")
        profile = make_profile(recent_books_read=[])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=1.0,
        )
        score = rerank_score(book, profile, weights)
        assert score == pytest.approx(1.0)

    @pytest.mark.unit
    def test_unread_book_scores_higher_than_read_book(self):
        """읽지 않은 책이 이미 읽은 책보다 점수가 높아야 한다."""
        profile = make_profile(recent_books_read=["already-read"])
        weights = RerankingWeights(
            completion_feasibility=0.0,
            engagement=0.0,
            genre_match=0.0,
            author_match=0.0,
            recency_penalty=1.0,
        )
        book_new = make_book(book_id="new-book")
        book_read = make_book(book_id="already-read")

        score_new = rerank_score(book_new, profile, weights)
        score_read = rerank_score(book_read, profile, weights)

        assert score_new > score_read


# ---------------------------------------------------------------------------
# 통합 시나리오 테스트
# ---------------------------------------------------------------------------


class TestRerankScoreIntegration:
    """실제 사용 시나리오 기반 통합 테스트."""

    @pytest.mark.unit
    def test_high_risk_weights_favor_short_high_engagement_book(self):
        """Req 3.1, 3.2: HIGH 가중치에서 짧고 몰입도 높은 책이 긴 저몰입도 책보다 점수가 높아야 한다."""
        profile = make_profile(
            avg_reading_speed_wpm=200,
            next_billing_days=15,
            peak_session_minutes=30,
        )
        # 짧고 몰입도 높음 → readable (readable_pages = (200/250)*30*15 = 360 >> 100)
        book_easy = make_book(book_id="easy", total_pages=100, engagement_score=9.0)
        # 길고 몰입도 낮음
        book_hard = make_book(book_id="hard", total_pages=600, engagement_score=3.0)

        score_easy = rerank_score(book_easy, profile, HIGH_RISK_WEIGHTS)
        score_hard = rerank_score(book_hard, profile, HIGH_RISK_WEIGHTS)

        assert score_easy > score_hard

    @pytest.mark.unit
    def test_low_risk_weights_favor_genre_author_matching_book(self):
        """Req 3.3: LOW 가중치에서 장르+작가 매칭 도서가 매칭 없는 도서보다 점수가 높아야 한다."""
        profile = make_profile(
            preferred_genres=["소설"],
            preferred_authors=["홍길동"],
        )
        book_match = make_book(book_id="match", genre="소설", author="홍길동")
        book_no_match = make_book(book_id="no-match", genre="SF", author="이몽룡")

        score_match = rerank_score(book_match, profile, LOW_RISK_WEIGHTS)
        score_no_match = rerank_score(book_no_match, profile, LOW_RISK_WEIGHTS)

        assert score_match > score_no_match

    @pytest.mark.unit
    def test_score_is_pure_function_same_inputs_same_output(self):
        """rerank_score는 순수 함수여야 한다 — 동일 입력에 항상 동일 출력."""
        book = make_book()
        profile = make_profile(
            preferred_genres=["소설"],
            preferred_authors=["홍길동"],
        )
        results = [rerank_score(book, profile, HIGH_RISK_WEIGHTS) for _ in range(10)]
        assert len(set(results)) == 1, "순수 함수: 동일 입력 → 항상 동일 출력"

    @pytest.mark.unit
    def test_score_does_not_mutate_book(self):
        """rerank_score 호출이 book 객체를 변경하지 않아야 한다."""
        book = make_book(engagement_score=7.5, total_pages=300)
        profile = make_profile()

        original_engagement = book.engagement_score
        original_pages = book.total_pages

        rerank_score(book, profile, HIGH_RISK_WEIGHTS)

        assert book.engagement_score == original_engagement
        assert book.total_pages == original_pages

    @pytest.mark.unit
    def test_score_does_not_mutate_profile(self):
        """rerank_score 호출이 profile 딕셔너리를 변경하지 않아야 한다."""
        profile = make_profile(preferred_genres=["소설"])
        original_genres = list(profile["preferred_genres"])

        book = make_book()
        rerank_score(book, profile, HIGH_RISK_WEIGHTS)

        assert profile["preferred_genres"] == original_genres

    @pytest.mark.unit
    def test_missing_profile_keys_use_defaults(self):
        """profile에 일부 키가 없어도 예외 없이 처리되어야 한다."""
        book = make_book()
        profile = {}  # 아무 키도 없음

        score = rerank_score(book, profile, HIGH_RISK_WEIGHTS)

        assert 0.0 <= score <= 1.0

    @pytest.mark.unit
    def test_perfect_match_profile_high_risk_score_near_max(self):
        """모든 조건이 완벽하게 매칭되는 경우 HIGH 위험 점수가 충분히 높아야 한다."""
        # 짧은 도서, 빠른 독자, 맞는 장르/작가, 아직 안 읽음
        book = make_book(
            book_id="perfect",
            author="홍길동",
            genre="소설",
            engagement_score=10.0,
            total_pages=100,
        )
        profile = make_profile(
            avg_reading_speed_wpm=300,
            next_billing_days=30,
            peak_session_minutes=60,
            preferred_genres=["소설"],
            preferred_authors=["홍길동"],
            recent_books_read=[],  # 아직 읽지 않음
        )
        score = rerank_score(book, profile, HIGH_RISK_WEIGHTS)
        # HIGH: 0.40*1.0 + 0.35*1.0 + 0.15*1.0 + 0.05*1.0 + 0.05*1.0 = 1.0
        assert score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# _normalize_genre 헬퍼 테스트
# ---------------------------------------------------------------------------


class TestNormalizeGenre:
    """_normalize_genre 헬퍼 함수 검증."""

    @pytest.mark.unit
    def test_none_returns_empty_list(self):
        assert _normalize_genre(None) == []

    @pytest.mark.unit
    def test_string_returns_single_item_list(self):
        assert _normalize_genre("소설") == ["소설"]

    @pytest.mark.unit
    def test_empty_string_returns_empty_string_in_list(self):
        assert _normalize_genre("") == [""]
