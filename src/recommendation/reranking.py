"""리랭킹 스코어링 함수 및 가중치 설정.

위험 등급별 가중치를 적용하여 도서 후보에 리랭킹 점수를 산출한다.
모든 함수는 순수 함수(side-effect 없음)로 구현된다.

Requirements: 3.1, 3.2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.models import RecommendedBook

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

# 완독 가능성 계산 기준값
WORDS_PER_PAGE: int = 250  # 페이지당 평균 단어 수
AVG_DAILY_SESSION_MIN: float = 30.0  # 일 평균 독서 세션 분

# ---------------------------------------------------------------------------
# RerankingWeights 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankingWeights:
    """위험 등급별 리랭킹 가중치 설정.

    5개 요소의 가중치 합이 1.0이 되도록 설계한다.

    Attributes:
        completion_feasibility: 완독 가능성 점수 가중치
        engagement: 몰입도 지수 가중치
        genre_match: 선호 장르 매칭 점수 가중치
        author_match: 선호 작가 매칭 가중치
        recency_penalty: 최근 읽은 책 패널티 가중치
    """

    completion_feasibility: float
    engagement: float
    genre_match: float
    author_match: float
    recency_penalty: float


# ---------------------------------------------------------------------------
# 위험 등급별 기본 가중치 상수
# ---------------------------------------------------------------------------

HIGH_RISK_WEIGHTS = RerankingWeights(
    completion_feasibility=0.40,  # 완독 가능성을 최우선 — 해지 방어 핵심
    engagement=0.35,  # 몰입도도 높게 — 책을 끝까지 읽게 유도
    genre_match=0.15,  # 장르 취향은 부차적
    author_match=0.05,  # 작가 선호는 최소화
    recency_penalty=0.05,  # 중복 회피
)
"""HIGH 위험 유저용 가중치: 완독 가능성(0.40) + 몰입도(0.35) 우선."""

LOW_RISK_WEIGHTS = RerankingWeights(
    completion_feasibility=0.10,  # 완독 가능성은 덜 중요
    engagement=0.25,  # 몰입도는 중간 수준
    genre_match=0.35,  # 취향 적합도 최우선 — 탐색적 추천
    author_match=0.25,  # 선호 작가 강하게 반영
    recency_penalty=0.05,  # 중복 회피
)
"""LOW 위험 유저용 가중치: 장르 매칭(0.35) + 작가 매칭(0.25) 우선."""

# ---------------------------------------------------------------------------
# rerank_score 순수 함수
# ---------------------------------------------------------------------------


def rerank_score(
    book: RecommendedBook,
    profile: dict,
    weights: RerankingWeights,
) -> float:
    """도서 1권에 대한 리랭킹 점수를 계산한다.

    5개 요소를 각각 [0, 1] 범위로 정규화한 뒤 가중 합산하여
    최종 점수를 반환한다. 반환값도 [0, 1] 범위에 속한다.

    Args:
        book: 점수를 매길 추천 도서.
        profile: 유저 프로파일 딕셔너리. 다음 키를 사용한다.
            - avg_reading_speed_wpm (float): 분당 평균 읽기 속도 (단어 수)
            - next_billing_days (int | float): 다음 결제일까지 남은 일수
            - preferred_genres (list[str]): 선호 장르 목록
            - preferred_authors (list[str]): 선호 작가 목록
            - recent_books_read (list[str]): 최근 읽은 도서 book_id 목록
            - peak_session_minutes (float, optional): 집중 독서 시간대 일 세션 분. 없으면 AVG_DAILY_SESSION_MIN 사용.
        weights: 위험 등급별 가중치 설정.

    Returns:
        [0.0, 1.0] 범위의 리랭킹 점수. 값이 높을수록 더 좋은 추천이다.
    """
    # ------------------------------------------------------------------
    # 1. 완독 가능성 (completion_feasibility)
    #    잔여 일수 내에 완독 가능한 분량이면 1.0, 초과하면 비율만큼 감점
    # ------------------------------------------------------------------
    avg_speed_wpm: float = float(profile.get("avg_reading_speed_wpm", 0))
    next_billing_days: float = float(profile.get("next_billing_days", 0))
    session_min: float = float(
        profile.get("peak_session_minutes", AVG_DAILY_SESSION_MIN)
    )

    total_pages: int = (
        book.total_pages if book.total_pages and book.total_pages > 0 else 0
    )

    if avg_speed_wpm > 0 and next_billing_days > 0 and total_pages > 0:
        readable_pages = (
            (avg_speed_wpm / WORDS_PER_PAGE) * session_min * next_billing_days
        )
        feasibility = min(1.0, readable_pages / total_pages)
    else:
        feasibility = 0.0

    # ------------------------------------------------------------------
    # 2. 몰입도 (engagement)
    #    engagement_score는 0~10 범위 → 0~1로 정규화
    # ------------------------------------------------------------------
    raw_engagement: float = (
        float(book.engagement_score) if book.engagement_score is not None else 0.0
    )
    engagement = min(1.0, max(0.0, raw_engagement / 10.0))

    # ------------------------------------------------------------------
    # 3. 장르 매칭 (genre_match)
    #    선호 장르 목록 중 하나라도 해당 도서 장르와 겹치면 1.0
    # ------------------------------------------------------------------
    preferred_genres: list[str] = profile.get("preferred_genres") or []
    book_genres: list[str] = _normalize_genre(book.genre)

    genre_match = (
        1.0
        if preferred_genres and any(g in preferred_genres for g in book_genres)
        else 0.0
    )

    # ------------------------------------------------------------------
    # 4. 작가 매칭 (author_match)
    #    선호 작가 목록에 해당 도서 작가가 있으면 1.0
    # ------------------------------------------------------------------
    preferred_authors: list[str] = profile.get("preferred_authors") or []
    author_match = (
        1.0
        if preferred_authors and book.author and book.author in preferred_authors
        else 0.0
    )

    # ------------------------------------------------------------------
    # 5. 최근 읽은 책 패널티 (recency_penalty)
    #    최근 읽은 책 목록에 없으면 1.0(패널티 없음), 있으면 0.2(강한 패널티)
    # ------------------------------------------------------------------
    recent_books_read: list[str] = profile.get("recent_books_read") or []
    recency_penalty = 1.0 if book.book_id not in recent_books_read else 0.2

    # ------------------------------------------------------------------
    # 가중 합산
    # ------------------------------------------------------------------
    score = (
        weights.completion_feasibility * feasibility
        + weights.engagement * engagement
        + weights.genre_match * genre_match
        + weights.author_match * author_match
        + weights.recency_penalty * recency_penalty
    )

    return float(score)


# ---------------------------------------------------------------------------
# 내부 헬퍼
# ---------------------------------------------------------------------------


def _normalize_genre(genre: Optional[str]) -> list[str]:
    """book.genre 필드를 항상 문자열 목록으로 반환한다.

    ``RecommendedBook.genre``는 Optional[str]이므로,
    None이면 빈 리스트, 문자열이면 단일 항목 리스트를 반환한다.
    """
    if genre is None:
        return []
    return [genre]
