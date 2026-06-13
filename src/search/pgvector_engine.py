"""PgvectorSearchEngine — PostgreSQL + pgvector PoC 구현체.

pgvector cosine similarity(60%)와 tsvector 풀텍스트 검색(40%)을 결합한
하이브리드 검색을 제공한다.

Requirements: 3.4
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from src.models import RecommendedBook
from src.search.base import BookSearchQuery, SearchEngine

logger = logging.getLogger(__name__)


class PgvectorSearchEngine(SearchEngine):
    """PostgreSQL + pgvector 기반 하이브리드 검색 PoC 구현체.

    하이브리드 점수 = 0.6 × cosine_similarity + 0.4 × bm25_rank

    - cosine_similarity: pgvector `<=>` 연산자 (cosine distance → similarity 변환)
    - bm25_rank: PostgreSQL tsvector + ts_rank 기반 풀텍스트 검색 점수

    Args:
        dsn: psycopg2 호환 연결 문자열
             예: "postgresql://user:pass@localhost:5432/bookflow"
        connect_fn: 테스트 주입용 psycopg2.connect 대체 함수 (기본값: psycopg2.connect)
    """

    # 하이브리드 검색 가중치
    VECTOR_WEIGHT: float = 0.6
    BM25_WEIGHT: float = 0.4

    def __init__(
        self,
        dsn: str,
        connect_fn: Any = None,
    ) -> None:
        self._dsn = dsn
        if connect_fn is not None:
            self._connect_fn = connect_fn
        else:
            import psycopg2  # 런타임에만 import (테스트 시 mock 주입 가능)

            self._connect_fn = psycopg2.connect

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def hybrid_search(self, query: BookSearchQuery) -> list[RecommendedBook]:
        """pgvector cosine similarity + tsvector 풀텍스트 검색 결합 쿼리.

        Args:
            query: 검색 쿼리 (text_query, vector_embedding, 필터 포함)

        Returns:
            하이브리드 점수 내림차순 정렬된 추천 도서 목록
        """
        has_vector = query.vector_embedding is not None
        has_text = bool(query.text_query)

        if not has_vector and not has_text:
            logger.warning(
                "hybrid_search: text_query와 vector_embedding이 모두 없습니다."
            )
            return []

        try:
            conn = self._connect_fn(self._dsn)
            try:
                with conn.cursor() as cur:
                    sql, params = self._build_hybrid_query(query)
                    cur.execute(sql, params)
                    rows = cur.fetchall()
                    return self._rows_to_books(rows)
            finally:
                conn.close()
        except Exception as exc:
            logger.error("hybrid_search 오류: %s", exc, exc_info=True)
            raise

    def retrieve_chunks(
        self,
        book_id: str,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[dict]:
        """pgvector cosine distance 기반 RAG 청크 검색.

        Args:
            book_id: 조회할 도서 ID
            query_embedding: 쿼리 벡터
            top_k: 반환할 최대 청크 수

        Returns:
            [{"chunk_id": ..., "chunk_text": ..., "similarity": ...}, ...]
        """
        sql = """
            SELECT
                chunk_id,
                chunk_text,
                1.0 - (embedding <=> %(embedding)s::vector) AS similarity
            FROM book_chunks
            WHERE book_id = %(book_id)s
            ORDER BY embedding <=> %(embedding)s::vector
            LIMIT %(top_k)s
        """
        params = {
            "embedding": str(query_embedding),
            "book_id": book_id,
            "top_k": top_k,
        }

        try:
            conn = self._connect_fn(self._dsn)
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
                    return [
                        {
                            "chunk_id": row[0],
                            "chunk_text": row[1],
                            "similarity": float(row[2]),
                        }
                        for row in rows
                    ]
            finally:
                conn.close()
        except Exception as exc:
            logger.error("retrieve_chunks 오류: %s", exc, exc_info=True)
            raise

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_hybrid_query(self, query: BookSearchQuery) -> tuple[str, dict]:
        """하이브리드 검색 SQL과 바인딩 파라미터 생성.

        벡터 검색과 텍스트 검색 중 가능한 항목만 활성화한다.
        """
        has_vector = query.vector_embedding is not None
        has_text = bool(query.text_query)

        # WHERE 절 조건 모음
        where_clauses: list[str] = []
        params: dict = {"top_k": query.top_k}

        # 장르 필터
        if query.genre_filter:
            where_clauses.append("genre = ANY(%(genre_filter)s)")
            params["genre_filter"] = query.genre_filter

        # 최대 읽기 시간 필터 (HIGH 위험 유저 완독 가능성 필터)
        if query.max_reading_hours is not None:
            where_clauses.append("estimated_reading_hours <= %(max_reading_hours)s")
            params["max_reading_hours"] = query.max_reading_hours

        # 최소 몰입도 필터
        if query.engagement_score_min is not None:
            where_clauses.append("engagement_score >= %(engagement_score_min)s")
            params["engagement_score_min"] = query.engagement_score_min

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        # 점수 계산 식 구성
        if has_vector and has_text:
            # 벡터 + 텍스트 하이브리드
            params["embedding"] = str(query.vector_embedding)
            params["text_query"] = query.text_query
            score_expr = (
                f"{self.VECTOR_WEIGHT} * (1.0 - (embedding <=> %(embedding)s::vector))"
                f" + {self.BM25_WEIGHT} * ts_rank(search_vector,"
                f" plainto_tsquery('korean', %(text_query)s))"
            )
        elif has_vector:
            # 벡터 전용 (텍스트 없음)
            params["embedding"] = str(query.vector_embedding)
            score_expr = (
                f"{self.VECTOR_WEIGHT} * (1.0 - (embedding <=> %(embedding)s::vector))"
            )
        else:
            # 텍스트 전용 (벡터 없음)
            params["text_query"] = query.text_query
            score_expr = (
                f"{self.BM25_WEIGHT} * ts_rank(search_vector,"
                f" plainto_tsquery('korean', %(text_query)s))"
            )

        sql = f"""
            SELECT
                book_id,
                title,
                author,
                estimated_reading_hours,
                engagement_score,
                total_pages,
                genre,
                {score_expr} AS hybrid_score
            FROM books
            {where_sql}
            ORDER BY hybrid_score DESC
            LIMIT %(top_k)s
        """
        return sql, params

    @staticmethod
    def _rows_to_books(rows: list[tuple]) -> list[RecommendedBook]:
        """DB 조회 결과 행을 RecommendedBook 객체 목록으로 변환."""
        books: list[RecommendedBook] = []
        for rank, row in enumerate(rows, start=1):
            (
                book_id,
                title,
                author,
                estimated_reading_hours,
                engagement_score,
                total_pages,
                genre,
                _hybrid_score,
            ) = row
            books.append(
                RecommendedBook(
                    book_id=str(book_id),
                    title=str(title),
                    author=str(author),
                    estimated_reading_hours=float(estimated_reading_hours),
                    engagement_score=float(engagement_score),
                    recommendation_rank=rank,
                    total_pages=int(total_pages),
                    genre=genre,
                )
            )
        return books
