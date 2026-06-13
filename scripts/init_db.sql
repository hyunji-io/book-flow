-- Book-Flow PostgreSQL + pgvector 초기화 스크립트
-- 실행 환경: pgvector/pgvector:pg16 이미지 (PostgreSQL 16 + pgvector 0.7+)
--
-- 실행 방법:
--   psql -h localhost -U bookflow -d bookflow -f scripts/init_db.sql

-- ---------------------------------------------------------------------------
-- 확장 모듈 활성화
-- ---------------------------------------------------------------------------

CREATE EXTENSION IF NOT EXISTS vector;       -- pgvector
CREATE EXTENSION IF NOT EXISTS pg_trgm;      -- 트라이그램 (선택, 향후 활용)

-- ---------------------------------------------------------------------------
-- books 테이블
--
-- embedding: bge-m3 1024차원 벡터 (PoC 기본값; 모델 변경 시 차원 수정)
-- search_vector: tsvector 컬럼 — tsvectorupdate 트리거로 자동 갱신
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS books (
    book_id                 UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    title                   TEXT        NOT NULL,
    author                  TEXT        NOT NULL,
    genre                   TEXT,
    total_pages             INTEGER     NOT NULL CHECK (total_pages > 0),
    estimated_reading_hours FLOAT       NOT NULL CHECK (estimated_reading_hours > 0),
    engagement_score        FLOAT       NOT NULL DEFAULT 0.0
                                        CHECK (engagement_score >= 0.0 AND engagement_score <= 1.0),
    platform_completion_rate FLOAT      NOT NULL DEFAULT 0.0
                                        CHECK (platform_completion_rate >= 0.0 AND platform_completion_rate <= 1.0),
    description             TEXT,
    published_at            DATE,
    embedding               VECTOR(1024),       -- bge-m3 임베딩 벡터
    search_vector           TSVECTOR,           -- 풀텍스트 검색용 tsvector
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- tsvector 자동 갱신 트리거: title + author + description 컬럼 변경 시 갱신
CREATE OR REPLACE FUNCTION books_update_search_vector()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    NEW.search_vector :=
        setweight(to_tsvector('simple', coalesce(NEW.title, '')), 'A') ||
        setweight(to_tsvector('simple', coalesce(NEW.author, '')), 'B') ||
        setweight(to_tsvector('simple', coalesce(NEW.description, '')), 'C');
    NEW.updated_at := now();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_books_search_vector ON books;
CREATE TRIGGER trg_books_search_vector
    BEFORE INSERT OR UPDATE OF title, author, description
    ON books
    FOR EACH ROW
    EXECUTE FUNCTION books_update_search_vector();

-- ---------------------------------------------------------------------------
-- book_chunks 테이블
--
-- RAG 컨텍스트 조회용 도서 청크 저장.
-- embedding: bge-m3 1024차원 벡터
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS book_chunks (
    chunk_id    UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    book_id     UUID        NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
    chunk_index INTEGER     NOT NULL CHECK (chunk_index >= 0),
    chunk_text  TEXT        NOT NULL,
    embedding   VECTOR(1024),       -- bge-m3 임베딩 벡터
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (book_id, chunk_index)
);

-- ---------------------------------------------------------------------------
-- 인덱스 — books 테이블
-- ---------------------------------------------------------------------------

-- pgvector HNSW 인덱스 (cosine distance)
-- m=16, ef_construction=64: 기본값 (높이면 정확도 ↑, 빌드 시간 ↑)
CREATE INDEX IF NOT EXISTS idx_books_embedding_hnsw
    ON books
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- tsvector GIN 인덱스 (풀텍스트 검색)
CREATE INDEX IF NOT EXISTS idx_books_search_vector_gin
    ON books
    USING gin (search_vector);

-- 장르 필터 인덱스
CREATE INDEX IF NOT EXISTS idx_books_genre
    ON books (genre);

-- 읽기 시간 + 몰입도 복합 인덱스 (HIGH 위험 유저 필터에 활용)
CREATE INDEX IF NOT EXISTS idx_books_reading_hours_engagement
    ON books (estimated_reading_hours, engagement_score DESC);

-- ---------------------------------------------------------------------------
-- 인덱스 — book_chunks 테이블
-- ---------------------------------------------------------------------------

-- pgvector HNSW 인덱스 (cosine distance)
CREATE INDEX IF NOT EXISTS idx_book_chunks_embedding_hnsw
    ON book_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- book_id 기반 청크 조회 인덱스 (RAG retrieve_chunks)
CREATE INDEX IF NOT EXISTS idx_book_chunks_book_id
    ON book_chunks (book_id);

-- ---------------------------------------------------------------------------
-- pgvector HNSW 검색 품질 설정
-- 세션 레벨에서 ef_search를 높이면 정확도 향상 (기본값: 40)
-- ---------------------------------------------------------------------------

-- SET hnsw.ef_search = 100;  -- 운영 환경에서 postgresql.conf에 설정 권장

-- ---------------------------------------------------------------------------
-- 코멘트
-- ---------------------------------------------------------------------------

COMMENT ON TABLE books IS 'Book-Flow 도서 메타데이터 및 임베딩 저장소';
COMMENT ON COLUMN books.embedding IS 'bge-m3 1024차원 임베딩 벡터 (pgvector)';
COMMENT ON COLUMN books.search_vector IS 'tsvector 풀텍스트 검색 인덱스 (트리거 자동 갱신)';
COMMENT ON COLUMN books.engagement_score IS '플랫폼 평균 몰입도 지수 (0.0 ~ 1.0)';
COMMENT ON COLUMN books.platform_completion_rate IS '플랫폼 전체 완독률 (0.0 ~ 1.0)';

COMMENT ON TABLE book_chunks IS 'RAG 컨텍스트 조회용 도서 청크 및 임베딩';
COMMENT ON COLUMN book_chunks.embedding IS 'bge-m3 1024차원 청크 임베딩 벡터 (pgvector)';
COMMENT ON COLUMN book_chunks.chunk_index IS '도서 내 청크 순서 (0-based)';
