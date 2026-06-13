"""apply_diversity_filter() 단위 테스트.

Requirements: 3.1, 3.2, 3.3
"""

from __future__ import annotations

import pytest

from src.models import RecommendedBook
from src.recommendation.diversity import apply_diversity_filter


# ---------------------------------------------------------------------------
# 헬퍼 팩토리
# ---------------------------------------------------------------------------


def make_book(
    book_id: str,
    author: str,
    genre: str | None = None,
    rank: int = 1,
    engagement_score: float = 1.0,
) -> RecommendedBook:
    """테스트용 RecommendedBook 생성 헬퍼."""
    return RecommendedBook(
        book_id=book_id,
        title=f"Title-{book_id}",
        author=author,
        estimated_reading_hours=3.0,
        engagement_score=engagement_score,
        recommendation_rank=rank,
        total_pages=200,
        genre=genre,
    )


# ---------------------------------------------------------------------------
# 엣지 케이스
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_list_returns_empty(self):
        assert apply_diversity_filter([]) == []

    def test_fewer_books_than_max_results_returns_all(self):
        books = [make_book(str(i), f"Author{i}", "소설", rank=i) for i in range(1, 4)]
        result = apply_diversity_filter(books, max_results=10)
        assert len(result) == 3

    def test_max_results_zero_returns_empty(self):
        books = [make_book("1", "AuthorA", "소설")]
        result = apply_diversity_filter(books, max_results=0)
        assert result == []

    def test_single_book_returned(self):
        book = make_book("1", "AuthorA", "소설", rank=99)
        result = apply_diversity_filter([book])
        assert len(result) == 1

    def test_books_without_genre_are_not_genre_limited(self):
        """genre=None인 도서는 장르 제한 없이 선택되어야 한다."""
        books = [
            make_book(str(i), f"Author{i}", genre=None, rank=i) for i in range(1, 20)
        ]
        result = apply_diversity_filter(books, max_results=10)
        assert len(result) == 10


# ---------------------------------------------------------------------------
# 장르 제한 (동일 장르 최대 3권)
# ---------------------------------------------------------------------------


class TestGenreConstraint:
    def test_max_3_books_per_genre(self):
        # 같은 장르 5권 → 최대 3권만 선택
        books = [make_book(str(i), f"Author{i}", "판타지", rank=i) for i in range(1, 6)]
        result = apply_diversity_filter(books, max_results=10)
        fantasy_count = sum(1 for b in result if b.genre == "판타지")
        assert fantasy_count == 3

    def test_different_genres_all_allowed_up_to_max(self):
        books = [
            make_book("1", "A1", "소설"),
            make_book("2", "A2", "에세이"),
            make_book("3", "A3", "과학"),
            make_book("4", "A4", "역사"),
        ]
        result = apply_diversity_filter(books, max_results=10)
        assert len(result) == 4

    def test_genre_constraint_fills_remaining_slots_from_other_genres(self):
        """한 장르가 한도에 도달하면 다른 장르 도서로 슬롯을 채운다."""
        books = (
            [make_book(f"f{i}", f"FA{i}", "판타지", rank=i) for i in range(1, 6)]  # 5권
            + [
                make_book(f"s{i}", f"SA{i}", "소설", rank=i + 5) for i in range(1, 4)
            ]  # 3권
        )
        result = apply_diversity_filter(books, max_results=6)
        genre_counts: dict[str, int] = {}
        for b in result:
            genre_counts[b.genre or ""] = genre_counts.get(b.genre or "", 0) + 1
        assert genre_counts.get("판타지", 0) <= 3
        assert len(result) == 6

    def test_custom_max_per_genre(self):
        books = [make_book(str(i), f"A{i}", "SF", rank=i) for i in range(1, 6)]
        result = apply_diversity_filter(books, max_results=10, max_per_genre=2)
        sf_count = sum(1 for b in result if b.genre == "SF")
        assert sf_count == 2


# ---------------------------------------------------------------------------
# 작가 제한 (동일 작가 최대 2권)
# ---------------------------------------------------------------------------


class TestAuthorConstraint:
    def test_max_2_books_per_author(self):
        # 같은 작가 5권 → 최대 2권만 선택
        books = [make_book(str(i), "김영하", "소설", rank=i) for i in range(1, 6)]
        result = apply_diversity_filter(books, max_results=10)
        author_count = sum(1 for b in result if b.author == "김영하")
        assert author_count == 2

    def test_different_authors_all_allowed(self):
        # 작가는 모두 다르고, 장르도 다르게 설정해 장르 제한이 개입하지 않도록 한다
        genres = ["소설", "에세이", "SF", "역사", "시"]
        books = [
            make_book(str(i), f"Author{i}", genres[i - 1], rank=i) for i in range(1, 6)
        ]
        result = apply_diversity_filter(books, max_results=10)
        assert len(result) == 5

    def test_author_limit_does_not_block_other_authors(self):
        books = [
            make_book("1", "작가A", "소설", rank=1),
            make_book("2", "작가A", "소설", rank=2),
            make_book("3", "작가A", "소설", rank=3),  # 3번째 → 차단
            make_book("4", "작가B", "소설", rank=4),  # 작가B → 허용
        ]
        result = apply_diversity_filter(books, max_results=10)
        a_count = sum(1 for b in result if b.author == "작가A")
        b_count = sum(1 for b in result if b.author == "작가B")
        assert a_count == 2
        assert b_count == 1

    def test_custom_max_per_author(self):
        books = [make_book(str(i), "동일작가", "소설", rank=i) for i in range(1, 6)]
        result = apply_diversity_filter(books, max_results=10, max_per_author=1)
        assert sum(1 for b in result if b.author == "동일작가") == 1


# ---------------------------------------------------------------------------
# 복합 제약 (장르 + 작가)
# ---------------------------------------------------------------------------


class TestCombinedConstraints:
    def test_both_genre_and_author_constraints_applied(self):
        """장르 3권 한도가 채워지면 같은 장르의 다른 작가 도서도 차단된다.
        판타지에서 각기 다른 작가 3명의 책을 먼저 선택해 장르 한도를 채운 뒤,
        4번째 판타지 도서가 차단되는지 확인한다.
        """
        books = [
            make_book("1", "작가A", "판타지", rank=1),  # 판타지 1
            make_book("2", "작가B", "판타지", rank=2),  # 판타지 2
            make_book("3", "작가C", "판타지", rank=3),  # 판타지 3 → 한도 도달
            make_book("4", "작가D", "판타지", rank=4),  # 판타지 4 → 차단
            make_book("5", "박작가", "소설", rank=5),  # 소설 → 허용
        ]
        result = apply_diversity_filter(books, max_results=10)
        fantasy_count = sum(1 for b in result if b.genre == "판타지")
        assert fantasy_count == 3
        assert any(b.book_id == "5" for b in result)
        assert not any(b.book_id == "4" for b in result)

    def test_author_limit_blocks_even_if_genre_quota_not_reached(self):
        books = [
            make_book("1", "A", "소설", rank=1),
            make_book("2", "A", "에세이", rank=2),
            make_book("3", "A", "과학", rank=3),  # 같은 작가 3번째 → 차단
            make_book("4", "B", "소설", rank=4),  # 다른 작가 → 허용
        ]
        result = apply_diversity_filter(books, max_results=10)
        a_ids = [b.book_id for b in result if b.author == "A"]
        assert len(a_ids) == 2
        assert any(b.book_id == "4" for b in result)

    def test_max_results_10_with_mixed_constraints(self):
        """다양한 장르·작가 조합에서 장르/작가 제약이 모두 적용된 상태로 최대 10권 반환.

        5개 장르, 장르당 5명의 고유 작가(겹치지 않음) → 25권 입력.
        각 장르 최대 3권 제한만 걸리고 작가 제한은 개입하지 않는다 (각 작가 1권씩).
        따라서 5장르 × 3권 = 15권 후보 → max_results=10으로 최종 10권.
        """
        books = []
        rank = 1
        # 장르별로 작가 인덱스가 겹치지 않도록 offset을 줌
        for g_idx, genre in enumerate(["소설", "에세이", "SF", "역사", "시"]):
            for a_idx in range(5):
                author = f"작가{g_idx * 5 + a_idx}"  # 전체 유일 작가
                books.append(make_book(f"{genre}-{a_idx}", author, genre, rank=rank))
                rank += 1
        result = apply_diversity_filter(books, max_results=10)
        assert len(result) == 10
        # 각 장르는 최대 3권
        for genre in ["소설", "에세이", "SF", "역사", "시"]:
            assert sum(1 for b in result if b.genre == genre) <= 3


# ---------------------------------------------------------------------------
# 랭킹 순서 보존 및 재부여
# ---------------------------------------------------------------------------


class TestRankingBehavior:
    def test_preserves_original_ranking_order(self):
        """원본 랭킹 순서(탐욕적 선택)를 보존해야 한다."""
        books = [
            make_book("a", "AuthorA", "소설", rank=1, engagement_score=0.9),
            make_book("b", "AuthorB", "소설", rank=2, engagement_score=0.8),
            make_book("c", "AuthorC", "에세이", rank=3, engagement_score=0.7),
        ]
        result = apply_diversity_filter(books, max_results=10)
        assert [b.book_id for b in result] == ["a", "b", "c"]

    def test_recommendation_rank_reassigned_from_1(self):
        books = [make_book(str(i), f"A{i}", "SF", rank=i * 10) for i in range(1, 4)]
        result = apply_diversity_filter(books, max_results=10)
        ranks = [b.recommendation_rank for b in result]
        assert ranks == [1, 2, 3]

    def test_rank_reassigned_after_filtering(self):
        """필터 후 남은 도서의 rank가 1부터 연속으로 재부여된다."""
        books = [
            make_book("1", "작가A", "판타지", rank=1),
            make_book("2", "작가A", "판타지", rank=2),
            make_book("3", "작가A", "판타지", rank=3),  # 차단
            make_book("4", "작가B", "소설", rank=4),
        ]
        result = apply_diversity_filter(books, max_results=10)
        ranks = [b.recommendation_rank for b in result]
        # 선택된 book_ids: 1, 2, 4 → rank 1, 2, 3
        assert ranks == list(range(1, len(result) + 1))

    def test_skipped_books_not_in_result(self):
        books = [
            make_book("1", "동일작가", "소설", rank=1),
            make_book("2", "동일작가", "소설", rank=2),
            make_book("3", "동일작가", "소설", rank=3),  # 작가 한도 초과 → 차단
        ]
        result = apply_diversity_filter(books)
        book_ids = [b.book_id for b in result]
        assert "3" not in book_ids

    def test_max_results_limits_output(self):
        books = [make_book(str(i), f"A{i}", "소설", rank=i) for i in range(1, 20)]
        result = apply_diversity_filter(books, max_results=5, max_per_genre=10)
        assert len(result) == 5

    def test_original_books_not_mutated(self):
        """입력 도서 객체의 recommendation_rank가 변경되지 않아야 한다."""
        books = [make_book(str(i), f"A{i}", genre=None, rank=99) for i in range(1, 4)]
        apply_diversity_filter(books, max_results=10)
        for book in books:
            assert book.recommendation_rank == 99


# ---------------------------------------------------------------------------
# 기본 max_results=10 동작
# ---------------------------------------------------------------------------


class TestDefaultBehavior:
    def test_default_max_results_is_10(self):
        books = [make_book(str(i), f"A{i}", "소설", rank=i) for i in range(1, 30)]
        # max_per_genre=3이면 소설은 3권으로 제한
        result = apply_diversity_filter(books)
        assert len(result) <= 10

    def test_result_never_exceeds_max_results(self):
        books = [make_book(str(i), f"A{i}", f"G{i % 5}", rank=i) for i in range(1, 100)]
        result = apply_diversity_filter(books, max_results=10)
        assert len(result) <= 10

    def test_genre_and_author_constraints_simultaneously_with_defaults(self):
        """기본 설정(장르 3권, 작가 2권)이 동시에 올바르게 적용된다."""
        books = [
            make_book(f"b{i}", "단일작가", "단일장르", rank=i) for i in range(1, 11)
        ]
        result = apply_diversity_filter(books)
        genre_count = sum(1 for b in result if b.genre == "단일장르")
        author_count = sum(1 for b in result if b.author == "단일작가")
        assert genre_count <= 3
        assert author_count <= 2
