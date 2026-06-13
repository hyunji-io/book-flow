"""MMR 다양성 보정 필터.

동일 장르 최대 3권, 동일 작가 최대 2권 제한을 적용하여
랭킹 순서를 보존하며 최종 추천 도서를 선정한다.
"""

from __future__ import annotations

from collections import defaultdict

from src.models import RecommendedBook


def apply_diversity_filter(
    books: list[RecommendedBook],
    max_results: int = 10,
    max_per_genre: int = 3,
    max_per_author: int = 2,
) -> list[RecommendedBook]:
    """랭킹 순서를 보존하며 다양성 제약을 적용해 최종 추천 목록을 반환한다.

    Args:
        books: 이미 점수 순으로 정렬된 추천 도서 목록.
        max_results: 최종 반환할 최대 도서 수 (기본값 10).
        max_per_genre: 동일 장르에서 선택 가능한 최대 권수 (기본값 3).
        max_per_author: 동일 작가에서 선택 가능한 최대 권수 (기본값 2).

    Returns:
        다양성 제약이 적용된 도서 목록. recommendation_rank 는 1부터 재부여된다.
    """
    if not books:
        return []

    genre_count: dict[str, int] = defaultdict(int)
    author_count: dict[str, int] = defaultdict(int)
    selected: list[RecommendedBook] = []

    for book in books:
        if len(selected) >= max_results:
            break

        genre_key = book.genre or ""
        author_key = book.author

        # 장르 제한 검사 (genre가 None/빈 문자열이면 제약 없이 허용)
        if genre_key and genre_count[genre_key] >= max_per_genre:
            continue

        # 작가 제한 검사
        if author_count[author_key] >= max_per_author:
            continue

        if genre_key:
            genre_count[genre_key] += 1
        author_count[author_key] += 1
        selected.append(book)

    # recommendation_rank 재부여 (1-indexed)
    result: list[RecommendedBook] = []
    for rank, book in enumerate(selected, start=1):
        from dataclasses import replace

        result.append(replace(book, recommendation_rank=rank))

    return result
