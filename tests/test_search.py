"""SearchEngine 추상 인터페이스 및 PgvectorSearchEngine 단위 테스트.

psycopg2 연결은 unittest.mock으로 모킹하여 DB 없이 테스트한다.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from src.models import RecommendedBook
from src.search.base import BookSearchQuery, SearchEngine
from src.search.pgvector_engine import PgvectorSearchEngine


# ---------------------------------------------------------------------------
# 공통 헬퍼 — mock psycopg2 연결 팩토리
# ---------------------------------------------------------------------------


def make_mock_conn(fetchall_return: list[tuple]) -> Any:
    """psycopg2 connection mock 생성.

    cursor context manager를 지원하고 fetchall이 주어진 결과를 반환한다.
    """
    mock_cur = MagicMock()
    mock_cur.fetchall.return_value = fetchall_return
    mock_cur.__enter__ = MagicMock(return_value=mock_cur)
    mock_cur.__exit__ = MagicMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur
    mock_conn.__enter__ = MagicMock(return_value=mock_conn)
    mock_conn.__exit__ = MagicMock(return_value=False)

    return mock_conn, mock_cur


def make_book_row(
    book_id: str = "b1",
    title: str = "테스트 도서",
    author: str = "테스트 작가",
    reading_hours: float = 3.5,
    engagement: float = 0.85,
    total_pages: int = 200,
    genre: str = "소설",
    score: float = 0.75,
) -> tuple:
    return (
        book_id,
        title,
        author,
        reading_hours,
        engagement,
        total_pages,
        genre,
        score,
    )


def make_chunk_row(
    chunk_id: str = "c1",
    chunk_text: str = "청크 텍스트 예시",
    similarity: float = 0.92,
) -> tuple:
    return (chunk_id, chunk_text, similarity)


# ---------------------------------------------------------------------------
# BookSearchQuery
# ---------------------------------------------------------------------------


class TestBookSearchQuery:
    def test_defaults(self) -> None:
        q = BookSearchQuery()
        assert q.text_query is None
        assert q.vector_embedding is None
        assert q.genre_filter is None
        assert q.max_reading_hours is None
        assert q.engagement_score_min is None
        assert q.top_k == 50

    def test_custom_fields(self) -> None:
        q = BookSearchQuery(
            text_query="파이썬 프로그래밍",
            vector_embedding=[0.1, 0.2, 0.3],
            genre_filter=["IT", "과학"],
            max_reading_hours=5.0,
            engagement_score_min=0.7,
            top_k=20,
        )
        assert q.text_query == "파이썬 프로그래밍"
        assert q.vector_embedding == [0.1, 0.2, 0.3]
        assert q.genre_filter == ["IT", "과학"]
        assert q.max_reading_hours == 5.0
        assert q.engagement_score_min == 0.7
        assert q.top_k == 20


# ---------------------------------------------------------------------------
# SearchEngine ABC
# ---------------------------------------------------------------------------


class TestSearchEngineABC:
    def test_cannot_instantiate_abstract_class(self) -> None:
        with pytest.raises(TypeError):
            SearchEngine()  # type: ignore[abstract]

    def test_concrete_subclass_must_implement_all_methods(self) -> None:
        """ABC를 상속하되 메서드를 구현하지 않으면 TypeError 발생해야 한다."""

        class IncompleteEngine(SearchEngine):
            pass  # 메서드 미구현

        with pytest.raises(TypeError):
            IncompleteEngine()  # type: ignore[abstract]

    def test_concrete_subclass_is_valid(self) -> None:
        """모든 메서드를 구현한 구체 클래스는 인스턴스화 가능해야 한다."""

        class ConcreteEngine(SearchEngine):
            def hybrid_search(self, query: BookSearchQuery) -> list[RecommendedBook]:
                return []

            def retrieve_chunks(
                self, book_id: str, query_embedding: list[float], top_k: int = 3
            ) -> list[dict]:
                return []

        engine = ConcreteEngine()
        assert isinstance(engine, SearchEngine)


# ---------------------------------------------------------------------------
# PgvectorSearchEngine 초기화
# ---------------------------------------------------------------------------


class TestPgvectorSearchEngineInit:
    def test_init_with_dsn(self) -> None:
        """connect_fn이 없으면 psycopg2를 런타임에 import 시도한다.
        psycopg2가 설치되지 않은 환경에서는 ModuleNotFoundError가 발생한다.
        실제 실행 환경에서는 psycopg2-binary가 설치되어 있어야 한다.
        """
        try:
            import psycopg2  # noqa: F401

            engine = PgvectorSearchEngine(dsn="postgresql://localhost/test")
            assert engine._dsn == "postgresql://localhost/test"
        except ModuleNotFoundError:
            pytest.skip(
                "psycopg2가 설치되지 않은 환경 — connect_fn 인자로 주입하여 사용"
            )

    def test_init_with_custom_connect_fn(self) -> None:
        mock_connect = MagicMock()
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )
        assert engine._connect_fn is mock_connect

    def test_is_search_engine_subclass(self) -> None:
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test",
            connect_fn=MagicMock(),
        )
        assert isinstance(engine, SearchEngine)


# ---------------------------------------------------------------------------
# PgvectorSearchEngine.hybrid_search
# ---------------------------------------------------------------------------


class TestHybridSearch:
    def _make_engine(
        self, fetchall_return: list[tuple]
    ) -> tuple[PgvectorSearchEngine, Any]:
        mock_conn, mock_cur = make_mock_conn(fetchall_return)
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )
        return engine, mock_connect

    def test_returns_recommended_books(self) -> None:
        rows = [
            make_book_row(book_id="b1", score=0.9),
            make_book_row(book_id="b2", score=0.7),
        ]
        engine, _ = self._make_engine(rows)

        result = engine.hybrid_search(
            BookSearchQuery(
                text_query="소설",
                vector_embedding=[0.1, 0.2],
            )
        )

        assert len(result) == 2
        assert all(isinstance(b, RecommendedBook) for b in result)
        assert result[0].book_id == "b1"
        assert result[1].book_id == "b2"

    def test_recommendation_rank_is_sequential(self) -> None:
        rows = [make_book_row(book_id=f"b{i}") for i in range(1, 6)]
        engine, _ = self._make_engine(rows)

        result = engine.hybrid_search(BookSearchQuery(text_query="추천"))
        ranks = [b.recommendation_rank for b in result]
        assert ranks == list(range(1, 6))

    def test_empty_query_returns_empty(self) -> None:
        """text_query와 vector_embedding이 모두 없으면 빈 목록 반환."""
        engine, mock_connect = self._make_engine([])
        result = engine.hybrid_search(BookSearchQuery())
        assert result == []
        mock_connect.assert_not_called()  # DB 연결 없이 즉시 반환

    def test_empty_db_result_returns_empty(self) -> None:
        engine, _ = self._make_engine([])
        result = engine.hybrid_search(BookSearchQuery(text_query="없는 책"))
        assert result == []

    def test_vector_only_query(self) -> None:
        """vector_embedding만 있을 때 올바르게 동작해야 한다."""
        rows = [make_book_row(book_id="b1")]
        engine, _ = self._make_engine(rows)

        result = engine.hybrid_search(BookSearchQuery(vector_embedding=[0.1, 0.2, 0.3]))
        assert len(result) == 1

    def test_text_only_query(self) -> None:
        """text_query만 있을 때 올바르게 동작해야 한다."""
        rows = [make_book_row(book_id="b1")]
        engine, _ = self._make_engine(rows)

        result = engine.hybrid_search(BookSearchQuery(text_query="한국 소설"))
        assert len(result) == 1

    def test_book_fields_are_mapped_correctly(self) -> None:
        row = make_book_row(
            book_id="uuid-123",
            title="자유로운 영혼",
            author="홍길동",
            reading_hours=4.5,
            engagement=0.92,
            total_pages=350,
            genre="소설",
        )
        engine, _ = self._make_engine([row])

        result = engine.hybrid_search(BookSearchQuery(text_query="소설"))
        book = result[0]
        assert book.book_id == "uuid-123"
        assert book.title == "자유로운 영혼"
        assert book.author == "홍길동"
        assert book.estimated_reading_hours == 4.5
        assert book.engagement_score == 0.92
        assert book.total_pages == 350
        assert book.genre == "소설"

    def test_connection_is_closed_after_query(self) -> None:
        """DB 조회 완료 후 연결이 반드시 닫혀야 한다."""
        mock_conn, _ = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.hybrid_search(BookSearchQuery(text_query="테스트"))
        mock_conn.close.assert_called_once()

    def test_connection_closed_even_on_query_error(self) -> None:
        """쿼리 실행 중 예외가 발생해도 연결이 닫혀야 한다."""
        mock_cur = MagicMock()
        mock_cur.__enter__ = MagicMock(return_value=mock_cur)
        mock_cur.__exit__ = MagicMock(return_value=False)
        mock_cur.execute.side_effect = RuntimeError("DB 오류")

        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        with pytest.raises(RuntimeError, match="DB 오류"):
            engine.hybrid_search(BookSearchQuery(text_query="테스트"))

        mock_conn.close.assert_called_once()

    def test_genre_filter_is_applied(self) -> None:
        """장르 필터가 있을 때 SQL에 포함되는지 확인 (SQL 문자열 검사)."""
        mock_conn, mock_cur = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.hybrid_search(
            BookSearchQuery(
                text_query="추천",
                genre_filter=["소설", "SF"],
            )
        )

        # execute 호출 시 SQL에 genre 필터가 포함돼야 함
        executed_sql: str = mock_cur.execute.call_args[0][0]
        assert "genre_filter" in executed_sql or "genre" in executed_sql

    def test_max_reading_hours_filter_applied(self) -> None:
        mock_conn, mock_cur = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.hybrid_search(BookSearchQuery(text_query="단편", max_reading_hours=2.0))

        executed_sql: str = mock_cur.execute.call_args[0][0]
        assert "max_reading_hours" in executed_sql

    def test_engagement_score_min_filter_applied(self) -> None:
        mock_conn, mock_cur = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.hybrid_search(
            BookSearchQuery(text_query="베스트셀러", engagement_score_min=0.8)
        )

        executed_sql: str = mock_cur.execute.call_args[0][0]
        assert "engagement_score_min" in executed_sql

    def test_top_k_is_passed_to_query(self) -> None:
        mock_conn, mock_cur = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.hybrid_search(BookSearchQuery(text_query="추천", top_k=10))

        executed_params: dict = mock_cur.execute.call_args[0][1]
        assert executed_params["top_k"] == 10


# ---------------------------------------------------------------------------
# PgvectorSearchEngine.retrieve_chunks
# ---------------------------------------------------------------------------


class TestRetrieveChunks:
    def _make_engine(
        self, fetchall_return: list[tuple]
    ) -> tuple[PgvectorSearchEngine, Any]:
        mock_conn, mock_cur = make_mock_conn(fetchall_return)
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )
        return engine, mock_connect

    def test_returns_chunk_dicts(self) -> None:
        rows = [make_chunk_row("c1", "첫 번째 청크", 0.95)]
        engine, _ = self._make_engine(rows)

        result = engine.retrieve_chunks(
            book_id="b1",
            query_embedding=[0.1, 0.2],
        )

        assert len(result) == 1
        chunk = result[0]
        assert chunk["chunk_id"] == "c1"
        assert chunk["chunk_text"] == "첫 번째 청크"
        assert chunk["similarity"] == pytest.approx(0.95)

    def test_returns_multiple_chunks(self) -> None:
        rows = [
            make_chunk_row("c1", "청크 1", 0.95),
            make_chunk_row("c2", "청크 2", 0.88),
            make_chunk_row("c3", "청크 3", 0.75),
        ]
        engine, _ = self._make_engine(rows)

        result = engine.retrieve_chunks(
            book_id="b1", query_embedding=[0.1, 0.2], top_k=3
        )
        assert len(result) == 3

    def test_empty_result_returns_empty_list(self) -> None:
        engine, _ = self._make_engine([])
        result = engine.retrieve_chunks(book_id="b1", query_embedding=[0.1])
        assert result == []

    def test_chunk_dict_keys(self) -> None:
        rows = [make_chunk_row()]
        engine, _ = self._make_engine(rows)

        result = engine.retrieve_chunks(book_id="b1", query_embedding=[0.1])
        assert set(result[0].keys()) == {"chunk_id", "chunk_text", "similarity"}

    def test_similarity_is_float(self) -> None:
        rows = [make_chunk_row(similarity=0.9123456789)]
        engine, _ = self._make_engine(rows)

        result = engine.retrieve_chunks(book_id="b1", query_embedding=[0.1])
        assert isinstance(result[0]["similarity"], float)

    def test_top_k_default_is_3(self) -> None:
        mock_conn, mock_cur = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.retrieve_chunks(book_id="b1", query_embedding=[0.1, 0.2])

        executed_params = mock_cur.execute.call_args[0][1]
        assert executed_params["top_k"] == 3

    def test_top_k_custom(self) -> None:
        mock_conn, mock_cur = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.retrieve_chunks(book_id="b1", query_embedding=[0.1], top_k=5)

        executed_params = mock_cur.execute.call_args[0][1]
        assert executed_params["top_k"] == 5

    def test_book_id_is_passed_to_query(self) -> None:
        mock_conn, mock_cur = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.retrieve_chunks(book_id="target-book-uuid", query_embedding=[0.1])

        executed_params = mock_cur.execute.call_args[0][1]
        assert executed_params["book_id"] == "target-book-uuid"

    def test_connection_closed_after_retrieve(self) -> None:
        mock_conn, _ = make_mock_conn([])
        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        engine.retrieve_chunks(book_id="b1", query_embedding=[0.1])
        mock_conn.close.assert_called_once()

    def test_exception_propagates_and_connection_closed(self) -> None:
        mock_cur = MagicMock()
        mock_cur.__enter__ = MagicMock(return_value=mock_cur)
        mock_cur.__exit__ = MagicMock(return_value=False)
        mock_cur.execute.side_effect = RuntimeError("chunk DB 오류")

        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        mock_connect = MagicMock(return_value=mock_conn)
        engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test", connect_fn=mock_connect
        )

        with pytest.raises(RuntimeError, match="chunk DB 오류"):
            engine.retrieve_chunks(book_id="b1", query_embedding=[0.1])

        mock_conn.close.assert_called_once()


# ---------------------------------------------------------------------------
# _build_hybrid_query (SQL 구성 로직 검증)
# ---------------------------------------------------------------------------


class TestBuildHybridQuery:
    def setup_method(self) -> None:
        self.engine = PgvectorSearchEngine(
            dsn="postgresql://localhost/test",
            connect_fn=MagicMock(),
        )

    def test_hybrid_query_contains_vector_and_bm25(self) -> None:
        sql, params = self.engine._build_hybrid_query(
            BookSearchQuery(
                text_query="소설",
                vector_embedding=[0.1, 0.2],
            )
        )
        assert "embedding" in params
        assert "text_query" in params
        assert "vector_cosine_ops" not in sql  # 실제 연산자는 <=>
        assert "<=>" in sql
        assert "ts_rank" in sql

    def test_vector_only_query_no_ts_rank(self) -> None:
        sql, params = self.engine._build_hybrid_query(
            BookSearchQuery(vector_embedding=[0.1, 0.2])
        )
        assert "embedding" in params
        assert "text_query" not in params
        assert "ts_rank" not in sql

    def test_text_only_query_no_vector(self) -> None:
        sql, params = self.engine._build_hybrid_query(
            BookSearchQuery(text_query="한국 소설")
        )
        assert "text_query" in params
        assert "embedding" not in params
        assert "<=>" not in sql
        assert "ts_rank" in sql

    def test_weights_in_query(self) -> None:
        """VECTOR_WEIGHT, BM25_WEIGHT 값이 SQL에 포함돼야 한다."""
        sql, _ = self.engine._build_hybrid_query(
            BookSearchQuery(
                text_query="추천",
                vector_embedding=[0.1],
            )
        )
        assert str(PgvectorSearchEngine.VECTOR_WEIGHT) in sql
        assert str(PgvectorSearchEngine.BM25_WEIGHT) in sql

    def test_genre_filter_in_where_clause(self) -> None:
        sql, params = self.engine._build_hybrid_query(
            BookSearchQuery(text_query="SF", genre_filter=["SF", "판타지"])
        )
        assert "genre_filter" in params
        assert "genre_filter" in sql

    def test_max_reading_hours_in_where_clause(self) -> None:
        sql, params = self.engine._build_hybrid_query(
            BookSearchQuery(text_query="단편", max_reading_hours=3.0)
        )
        assert "max_reading_hours" in params
        assert "max_reading_hours" in sql

    def test_engagement_score_min_in_where_clause(self) -> None:
        sql, params = self.engine._build_hybrid_query(
            BookSearchQuery(text_query="인기", engagement_score_min=0.8)
        )
        assert "engagement_score_min" in params
        assert "engagement_score_min" in sql

    def test_no_where_clause_when_no_filters(self) -> None:
        sql, _ = self.engine._build_hybrid_query(BookSearchQuery(text_query="추천"))
        assert "WHERE" not in sql


# ---------------------------------------------------------------------------
# _rows_to_books
# ---------------------------------------------------------------------------


class TestRowsToBooks:
    def test_empty_rows(self) -> None:
        result = PgvectorSearchEngine._rows_to_books([])
        assert result == []

    def test_single_row(self) -> None:
        row = make_book_row()
        result = PgvectorSearchEngine._rows_to_books([row])
        assert len(result) == 1
        assert result[0].recommendation_rank == 1

    def test_multiple_rows_have_sequential_ranks(self) -> None:
        rows = [make_book_row(book_id=f"b{i}") for i in range(1, 6)]
        result = PgvectorSearchEngine._rows_to_books(rows)
        assert [b.recommendation_rank for b in result] == [1, 2, 3, 4, 5]

    def test_genre_none_is_preserved(self) -> None:
        row = ("b1", "책", "저자", 2.0, 0.5, 100, None, 0.8)
        result = PgvectorSearchEngine._rows_to_books([row])
        assert result[0].genre is None

    def test_total_pages_is_int(self) -> None:
        row = make_book_row(total_pages=250)
        result = PgvectorSearchEngine._rows_to_books([row])
        assert isinstance(result[0].total_pages, int)
        assert result[0].total_pages == 250


# ---------------------------------------------------------------------------
# 하이브리드 가중치 상수 검증
# ---------------------------------------------------------------------------


class TestHybridWeights:
    def test_weights_sum_to_one(self) -> None:
        total = PgvectorSearchEngine.VECTOR_WEIGHT + PgvectorSearchEngine.BM25_WEIGHT
        assert total == pytest.approx(1.0)

    def test_vector_weight_is_60_percent(self) -> None:
        assert PgvectorSearchEngine.VECTOR_WEIGHT == pytest.approx(0.6)

    def test_bm25_weight_is_40_percent(self) -> None:
        assert PgvectorSearchEngine.BM25_WEIGHT == pytest.approx(0.4)
