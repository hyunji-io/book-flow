"""SearchEngine 추상 인터페이스 정의.

PoC:        PgvectorSearchEngine  (PostgreSQL + pgvector)
Production: ElasticsearchEngine  (ES 8.x / OpenSearch)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from src.models import RecommendedBook


# ---------------------------------------------------------------------------
# 검색 쿼리 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class BookSearchQuery:
    """도서 하이브리드 검색 쿼리.

    text_query: BM25 / tsvector 검색에 사용되는 자연어 쿼리 문자열
    vector_embedding: bge-m3 / KoSimCSE 임베딩 벡터
    genre_filter: 장르 필터 (OR 조건)
    max_reading_hours: HIGH 위험 유저 완독 가능 시간 필터
    engagement_score_min: 최소 몰입도 지수 필터
    top_k: 반환할 최대 도서 수 (리랭킹을 위해 넓은 후보 확보)
    """

    text_query: Optional[str] = None
    vector_embedding: Optional[list[float]] = None
    genre_filter: Optional[list[str]] = None
    max_reading_hours: Optional[float] = None
    engagement_score_min: Optional[float] = None
    top_k: int = 50


# ---------------------------------------------------------------------------
# SearchEngine 추상 인터페이스
# ---------------------------------------------------------------------------


class SearchEngine(ABC):
    """도서 하이브리드 검색 추상 인터페이스.

    비즈니스 로직은 이 인터페이스에만 의존한다.
    PoC에서는 PgvectorSearchEngine, 프로덕션에서는 ElasticsearchEngine으로 교체한다.
    """

    @abstractmethod
    def hybrid_search(self, query: BookSearchQuery) -> list[RecommendedBook]:
        """BM25(tsvector) + 벡터 유사도 하이브리드 검색으로 도서 후보군 반환.

        Args:
            query: 검색 쿼리 (텍스트, 임베딩, 필터 포함)

        Returns:
            유사도 점수 기준 내림차순 정렬된 추천 도서 목록
        """
        ...

    @abstractmethod
    def retrieve_chunks(
        self,
        book_id: str,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[dict]:
        """RAG용 도서 청크 검색.

        주어진 쿼리 임베딩과 가장 유사한 도서 청크를 반환한다.

        Args:
            book_id: 청크를 조회할 도서 ID
            query_embedding: 쿼리 벡터
            top_k: 반환할 최대 청크 수

        Returns:
            청크 텍스트와 유사도 점수를 포함한 딕셔너리 목록
            예: [{"chunk_id": ..., "chunk_text": ..., "similarity": ...}, ...]
        """
        ...
