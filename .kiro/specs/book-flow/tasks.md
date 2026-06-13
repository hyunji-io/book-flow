# Implementation Plan: Book-Flow

## Overview

Book-Flow Churn 방어 추천 엔진을 단계적으로 구현한다. 오프라인 배치 경로(신호 수집 → 위험 등급 판정 → 추천 생성 → 문구 생성 → 캐싱)와 온라인 서빙 경로(FastAPI → Redis 캐시 조회 → Fallback)를 순서대로 구현하고, 각 핵심 컴포넌트에 Hypothesis 속성 기반 테스트를 병행한다.

구현 언어: **Python 3.11+** (FastAPI, Hypothesis, LangGraph, Airflow, Redis, psycopg2+pgvector 클라이언트)

> **PoC 방침**: 각 컴포넌트는 추상 인터페이스(`SearchEngine`, `SignalStore`, `EmbeddingClient`)를 기반으로 구현한다. PoC에서는 단순 구현체(pgvector, PostgreSQL, bge-m3 단일)로 시작하고, 프로덕션 전환 시 인터페이스를 유지한 채 구현체만 교체한다.

---

## Tasks

- [x] 1. 프로젝트 구조 및 공통 타입 정의
  - `src/` 디렉토리 구조 생성: `signals/`, `classifier/`, `recommendation/`, `search/`, `llm/`, `cache/`, `serving/`, `batch/`, `monitoring/`
  - `src/models.py`에 공통 데이터 클래스 작성: `ReadingSignal`, `RiskLevel`, `RiskAssessment`, `RecommendedBook`, `RecommendationResult`, `CachedRecommendation`, `RecommendationResponse`, `BatchReport`, `LLMInferenceLog`
  - `src/errors.py`에 커스텀 예외 클래스 정의: `BookFlowError`, `RiskClassificationError`, `RecommendationError`, `LLMClientError`, `CacheStoreError`, `BatchProcessorError`
  - `pyproject.toml` 또는 `requirements.txt`에 의존성 고정: `fastapi`, `redis`, `psycopg2-binary`, `pgvector`, `httpx`, `hypothesis`, `pytest`, `langgraph`, `langfuse`, `prometheus-client`, `airflow`
  - pytest 설정 파일(`pytest.ini` 또는 `pyproject.toml [tool.pytest]`) 및 `conftest.py` 작성
  - _Requirements: 1.1, 2.1, 3.1, 4.1_

- [x] 2. Signal_Collector 및 SignalConsumer 구현
  - [x] 2.1 Signal_Collector 구현 (Redis Streams XADD)
    - `src/signals/collector.py`에 `SignalCollector` 클래스 작성
    - `collect_page_exit()`, `collect_speed_drop()`, `collect_session()`, `get_signals()` 메서드 구현
    - Redis Streams `XADD` 호출 로직 구현 (`reading_signals` stream key, maxlen ~= 100,000)
    - 저장소 연결 오류 발생 시 실패 로깅 후 다음 사이클 재시도 처리
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [ ]* 2.2 Property 3 테스트: 독서 중간 신호 수집 라운드 트립
    - **Property 3: 독서 중간 신호 수집 라운드 트립**
    - `(user_id, book_id, page_number)` 조합에 대해 `page_exit` 신호 수집 후 `get_signals()`로 조회하면 해당 신호가 결과 목록에 포함되는지 검증
    - `fakeredis`로 Redis 모킹
    - **Validates: Requirements 2.1**

  - [x] 2.3 읽기 속도 저하 판정 함수 구현
    - `src/signals/speed.py`에 `is_speed_drop(current_wpm, avg_wpm) -> bool` 순수 함수 작성
    - 직전 10분 평균 대비 현재 속도가 50% 이상 감소 시 `True` 반환 조건 구현
    - _Requirements: 2.2_

  - [ ]* 2.4 Property 4 테스트: 읽기 속도 저하 판정의 경계값 정확성
    - **Property 4: 읽기 속도 저하 판정의 경계값 정확성**
    - `(current_speed, avg_speed)` 조합에 대해 판정 결과가 `(current_speed / avg_speed) < 0.5`와 정확히 일치하는지, 경계값(정확히 50% 감소)에서 뒤집히지 않는지 검증
    - **Validates: Requirements 2.2**

  - [x] 2.5 SignalConsumer 구현 (Redis Streams XREADGROUP)
    - `src/signals/consumer.py`에 `SignalConsumer` 클래스 작성
    - `run()`, `_persist_batch()`, `_ack()` 메서드 구현
    - Consumer Group(`signal-consumers`), XREADGROUP 100건 배치 소비, XAUTOCLAIM 5분 타임아웃 재처리 로직 구현
    - DB INSERT 완료 후 XACK 호출 보장
    - _Requirements: 2.4, 2.5_

- [x] 3. Risk_Classifier 구현
  - [x] 3.1 RiskClassifier 클래스 구현
    - `src/classifier/risk_classifier.py`에 `RiskClassifier` 클래스 작성
    - `classify(user_id) -> RiskAssessment` 메서드 구현
    - HIGH 판정 조건: 구독 기간 3개월 이상 6개월 이하 AND 최근 30일 완독 수 = 0
    - 데이터 조회 불가 시 LOW 기본 분류 + `fallback_reason` 필드에 오류 사유 기록
    - 예외가 절대 전파되지 않도록 모든 오류 경로 처리
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

  - [ ]* 3.2 Property 1 테스트: 이탈 위험 등급 판정의 결정론적 정확성
    - **Property 1: 이탈 위험 등급 판정의 결정론적 정확성**
    - `(subscription_months, completed_books_last_30d)` 조합에 대해 판정 결과가 요구사항 기준과 일치하고, 동일 입력에 항상 동일 등급이 반환되는지 검증
    - `@settings(max_examples=500)` 적용
    - **Validates: Requirements 1.1, 1.2**

  - [ ]* 3.3 Property 2 테스트: 데이터 조회 불가 시 안전 기본값 보장
    - **Property 2: 데이터 조회 불가 시 안전 기본값 보장**
    - DB 타임아웃, 빈 응답, 예외 등 모든 실패 조건에서 `RiskLevel.LOW`가 반환되고 `fallback_reason`이 채워지는지 검증. 어떤 오류도 HIGH 판정이나 예외 전파로 이어지지 않는지 확인
    - **Validates: Requirements 1.4**

- [x] 4. Checkpoint — 신호 수집 및 위험 등급 판정 검증
  - 작성된 단위 테스트와 PBT가 모두 통과하는지 확인한다. 실패 시 원인을 파악하고 수정 후 재확인한다.

- [x] 5. Search_Engine 구현 (pgvector PoC 구현체)
  - [x] 5.1 SearchEngine 추상 인터페이스 및 PgvectorSearchEngine 구현
    - `src/search/base.py`에 `SearchEngine` ABC 정의 (`hybrid_search`, `retrieve_chunks`)
    - `src/search/pgvector_engine.py`에 `PgvectorSearchEngine` 구현
    - pgvector cosine similarity + tsvector 풀텍스트 검색 결합 쿼리 구현
    - `books` 테이블 및 `book_chunks` 테이블 DDL 스크립트 작성 (`scripts/init_db.sql`)
    - pgvector HNSW 인덱스 생성 포함 (`CREATE INDEX USING hnsw`)
    - _Requirements: 3.4_

  - [x] 5.2 임베딩 파이프라인 구현 (EmbeddingClient 추상화 포함)
    - `src/search/embedding.py`에 `EmbeddingClient` ABC 및 `BgeM3EmbeddingClient` 구현
    - `embed()`, `embed_batch()` 메서드 구현 (bge-m3 자체 서빙 엔드포인트 호출)
    - `build_user_query_text(profile)` 유저 프로파일 임베딩 쿼리 문장 변환 함수 구현
    - `BookEmbeddingPipeline` 구현: `embed_book()`, `embed_book_chunks()`
    - httpx 타임아웃 5초 설정 및 오류 처리
    - _Requirements: 3.4_

- [x] 6. Recommendation_Engine 구현 (리랭킹 + MMR 포함)
  - [x] 6.1 리랭킹 스코어링 함수 구현
    - `src/recommendation/reranking.py`에 `RerankingWeights` 데이터 클래스 작성
    - `HIGH_RISK_WEIGHTS`, `LOW_RISK_WEIGHTS` 상수 정의
    - `rerank_score(book, profile, weights) -> float` 순수 함수 구현 (5개 요소: 완독 가능성, 몰입도, 장르 매칭, 작가 매칭, 최근 읽은 책 패널티)
    - _Requirements: 3.1, 3.2_

  - [x] 6.2 MMR 다양성 보정 함수 구현
    - `src/recommendation/diversity.py`에 `apply_diversity_filter()` 구현
    - 동일 장르 최대 3권, 동일 작가 최대 2권 제한 적용하여 최종 10권 선정
    - _Requirements: 3.1, 3.2, 3.3_

  - [x] 6.3 RecommendationEngine 클래스 구현
    - `src/recommendation/engine.py`에 `RecommendationEngine` 클래스 작성
    - `recommend()`, `_is_cold_start()`, `_recommend_high_risk()`, `_recommend_low_risk()`, `_recommend_cold_start()` 메서드 구현
    - HIGH 유저 `readable_pages` 계산: `avg_reading_speed_wpm × peak_session_minutes × next_billing_days`; 후보 도서 필터: `total_pages ≤ readable_pages × 1.2`
    - 콜드 스타트 조건: `read_books_total < 3`; 3 이상 시 개인화 전략 자동 전환
    - ES 검색 실패/빈 결과 시 `Fallback_Handler` 위임 처리
    - 3단계 파이프라인 연결: ES 하이브리드 검색(50권) → 리랭킹(상위 20권) → MMR 다양성(최종 10권)
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 6.1, 6.2, 6.3, 6.4_

  - [ ]* 6.4 Property 5 테스트: HIGH 위험 유저 추천의 완독 가능성 불변 조건
    - **Property 5: HIGH 위험 유저 추천의 완독 가능성 불변 조건**
    - `(avg_reading_speed_wpm, next_billing_days)` 조합에 대해 추천된 모든 도서의 `total_pages`가 계산된 완독 가능 분량(× 1.2 여유) 이내인지 검증
    - **Validates: Requirements 3.1**

  - [ ]* 6.5 Property 6 테스트: HIGH 위험 유저 추천 결과의 몰입도 지수 정렬 불변성
    - **Property 6: HIGH 위험 유저 추천 결과의 몰입도 지수 정렬 불변성**
    - 임의의 도서 풀에서 HIGH 유저 추천 결과의 `engagement_score`가 항상 내림차순 정렬되어 있는지 검증
    - **Validates: Requirements 3.2**

  - [ ]* 6.6 Property 7 테스트: LOW 위험 유저 추천의 선호 기반 연관성
    - **Property 7: LOW 위험 유저 추천의 선호 기반 연관성**
    - `(preferred_genres, preferred_authors)` 조합에 대해 추천 결과 전체 도서가 선호 장르 또는 선호 작가와 교집합을 갖는지 검증
    - **Validates: Requirements 3.3**

  - [ ]* 6.7 Property 8 테스트: 추천 실패 시 Fallback 위임 불변성
    - **Property 8: 추천 실패 시 Fallback 위임 불변성**
    - 빈 검색 결과, 검색 예외, 랭킹 오류 등 모든 실패 조건에서 `Fallback_Handler`에 위임되고 빈 응답/예외가 유저에게 전파되지 않는지 검증
    - **Validates: Requirements 3.5**

  - [ ]* 6.8 Property 11 테스트: 콜드 스타트 전략 경계값 전환 정확성
    - **Property 11: 콜드 스타트 전략 경계값 전환 정확성**
    - `read_books_total` 값이 3 미만이면 콜드 스타트, 3 이상이면 개인화 전략이 적용되는지; 콜드 스타트 결과가 항상 관심 장르 기반 또는 인기 도서만으로 구성되는지 검증
    - **Validates: Requirements 6.1, 6.2, 6.3, 6.4**

- [ ] 7. Checkpoint — 추천 엔진 및 검색 레이어 검증
  - 작성된 단위 테스트와 PBT가 모두 통과하는지 확인한다. 실패 시 원인을 파악하고 수정 후 재확인한다.

- [x] 8. LLM_Client / LLM_Router 구현
  - [x] 8.1 LLMClient 추상 인터페이스 및 구체 구현체 작성
    - `src/llm/client.py`에 `LLMClient` ABC 정의
    - `ExaoneClient` (timeout=3.0초), `LlamaKoreanClient` (timeout=5.0초) 구현
    - `generate_recommendation_reason(user_profile, book_metadata) -> str` 메서드를 httpx로 vLLM 엔드포인트 호출 구현
    - `httpx.TimeoutException`, `httpx.HTTPError`, 일반 예외 처리 포함
    - _Requirements: 4.3, 5.5_

  - [x] 8.2 LLMRouter 구현 (hash 기반 A/B 분기)
    - `src/llm/router.py`에 `ABTestConfig`, `LLMRouter` 클래스 작성
    - `get_client_for_user(user_id) -> LLMClient` 구현: `hash(user_id) % 100` 기반 결정론적 분기
    - `register_client()` 메서드로 런타임 모델 추가 지원
    - YAML 설정 파일(`config/llm_router.yaml`) 로드 로직 구현 (코드 재배포 없이 비율 조정)
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

  - [ ]* 8.3 Property 10 테스트: 유저 그룹 배정의 결정론적 일관성 및 비율 수렴
    - **Property 10: 유저 그룹 배정의 결정론적 일관성 및 비율 수렴**
    - 동일 `user_id`로 반복 호출 시 항상 동일한 `LLMClient` 타입이 반환되는지(결정론적 일관성) 검증; N ≥ 1,000 user_id 집합에서 실제 배정 분포가 설정 비율에 ±5%p 이내로 수렴하는지 검증
    - `@settings(max_examples=200)` 적용
    - **Validates: Requirements 5.1, 5.2, 5.3**

- [x] 9. RAG 컨텍스트 빌더 및 Reason_Generator 구현
  - [x] 9.1 RAGContextBuilder 구현
    - `src/llm/rag_builder.py`에 `RAGContextBuilder` 클래스 작성
    - `build_context(profile, book) -> str` 구현: 유저 정보 요약(100 tokens) + 도서 핵심 정보(150 tokens) + RAG 청크(250 tokens, 초과 시 청크 수 감소)
    - `_build_user_summary(profile)` 구현: 구독 기간, 완독 수, 독서 시간대, 잔여 결제일, 평균 속도 포함
    - 토큰 예산 관리 로직 구현 (총 640 tokens 이하)
    - _Requirements: 4.1, 4.2_

  - [x] 9.2 ReasonGenerator 구현
    - `src/llm/reason_generator.py`에 `ReasonGenerator` 클래스 작성
    - `generate(user_id, user_profile, book) -> str` 구현: RAGContextBuilder로 컨텍스트 구성 후 LLMRouter를 통해 생성, 3초 타임아웃 처리
    - `_fallback_reason(user_profile, book) -> str` 구현: HIGH 유저 `"{분량}쪽 분량으로 {n}일 안에 완독하기 좋아요."`, LOW 유저 `"최근 읽으신 {최근 도서}와 비슷한 분위기예요."` 규칙 기반 문구
    - LLM 호출 실패(예외, 타임아웃) 시 자동으로 `_fallback_reason()` 전환 + `log_llm_fallback()` 호출
    - Langfuse Cloud에 추론 로그 기록: `model_name`, `ab_group`, `generated_reason`, `latency_ms`
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 10.1_

  - [ ]* 9.3 Property 9 테스트: 추천 사유 문구 생성의 비어 있지 않음 보장
    - **Property 9: 추천 사유 문구 생성의 비어 있지 않음 보장**
    - 임의의 `(user_profile, book_metadata)` 조합에 대해 LLM 성공 및 실패(예외, 타임아웃) 모든 경우에서 빈 문자열 또는 `None`이 반환되지 않는지 검증
    - LLMClient를 mock으로 교체하여 실패 시나리오 구현
    - **Validates: Requirements 4.1, 4.4, 4.5**

  - [ ]* 9.4 Property 15 테스트: LLM 추론 로그의 필수 필드 완전성
    - **Property 15: LLM 추론 로그의 필수 필드 완전성**
    - `(user_id, book_id, 선택된 모델)` 조합의 모든 추론 요청에서 Langfuse에 기록되는 로그에 `model_name`, `ab_group`, `generated_reason`, `latency_ms` 4개 필드가 모두 포함되는지 검증
    - Langfuse 클라이언트를 mock으로 교체하여 기록된 페이로드 검사
    - **Validates: Requirements 10.1**

- [x] 10. Cache_Store 구현 (Redis 래퍼)
  - [x] 10.1 CacheStore 클래스 구현
    - `src/cache/store.py`에 `CacheStore` 클래스 작성
    - `set()`, `get()`, `get_previous_day()`, `delete()` 메서드 구현
    - Redis 키 네이밍 규칙 구현: `rec:{user_id}:current` (TTL 36h), `rec:{user_id}:prev` (TTL 60h), `global:popular_recs` (TTL 6h)
    - 원자적 캐시 교체 로직 구현: `SETEX rec:{user_id}:new` → `RENAME :current → :prev` → `RENAME :new → :current`
    - Redis Sentinel 연결 설정 지원 (`redis.sentinel.Sentinel`)
    - `CacheStoreError` 발생 시 Fallback_Handler 활성화 신호 처리
    - _Requirements: 7.2_

  - [ ]* 10.2 Property 12 테스트: 배치 결과 캐시 저장 라운드 트립
    - **Property 12: 배치 결과 캐시 저장 라운드 트립**
    - 임의의 `RecommendationResult`에 대해 `CacheStore.set()` 후 동일 `user_id`로 `get()`을 호출하면 저장된 결과와 동일한 내용이 반환되는지 검증 (데이터 손실/변형 없음)
    - `fakeredis`로 Redis 모킹
    - **Validates: Requirements 7.2**

- [x] 11. Fallback_Handler 구현
  - [x] 11.1 FallbackHandler 클래스 구현
    - `src/serving/fallback.py`에 `FallbackHandler` 클래스 작성
    - `handle(user_id, reason) -> RecommendationResponse` 구현: 1순위 전날 캐시 → 2순위 `global:popular_recs` 인기 도서 표준 목록 계층 처리
    - `_get_popular_books()` 구현: 인기 도서 100건을 인메모리 LRU 캐시(`functools.lru_cache` 또는 `cachetools.LRUCache`)에도 보관 (Redis 전체 장애 대비)
    - 표준 목록 반환 시 `source="fallback_popular"`, `is_fallback=True`, 모니터링 로그 기록
    - 응답 목표: 200ms 이내
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_

  - [ ]* 11.2 Property 14 테스트: Fallback 계층 순서 불변성 및 비어 있지 않음 보장
    - **Property 14: Fallback 계층 순서 불변성 및 비어 있지 않음 보장**
    - 모든 `FallbackReason` 시나리오에서 계층 순서(전날 캐시 우선, 없으면 표준 목록)가 유지되는지, 비어 있지 않은 응답과 200ms 이내 응답이 보장되는지 검증. 표준 목록 반환 시 모니터링 로그 기록 여부도 확인
    - `@settings(max_examples=100)` 적용
    - **Validates: Requirements 8.1, 8.2, 8.3, 8.4**

- [ ] 12. Checkpoint — LLM 레이어, 캐시, Fallback 검증
  - 작성된 단위 테스트와 PBT가 모두 통과하는지 확인한다. 실패 시 원인을 파악하고 수정 후 재확인한다.

- [x] 13. Serving_API 구현 (FastAPI)
  - [x] 13.1 FastAPI 앱 및 추천 엔드포인트 구현
    - `src/serving/api.py`에 FastAPI 앱 작성
    - `GET /v1/recommendations/{user_id}?top_k=10` 엔드포인트 구현
    - Redis 캐시 히트 시 `RecommendationResponse` 즉시 반환 (P99 < 10ms 목표)
    - 캐시 미스 또는 `CacheStoreError` 발생 시 `FallbackHandler.handle()` 위임
    - `source` 필드 설정: `"cache"` / `"fallback_prev"` / `"fallback_popular"`
    - `GET /v1/health` 헬스체크 엔드포인트 구현 (readinessProbe / livenessProbe용)
    - _Requirements: 8.1, 8.2, 8.3, 9.1, 9.2, 9.3_

  - [ ]* 13.2 서빙 레이턴시 단위 테스트
    - 캐시 히트 경로에서 응답 시간이 10ms 이내인지 확인하는 단위 테스트 작성
    - `fakeredis` + `pytest-asyncio`로 비동기 엔드포인트 테스트
    - _Requirements: 9.1, 9.2_

- [x] 14. 모니터링 연동 구현
  - [x] 14.1 Prometheus 메트릭 수집 구현
    - `src/monitoring/metrics.py`에 Prometheus 메트릭 정의: `recommendation_cache_hit_total`, `recommendation_fallback_total`, `serving_latency_seconds` (histogram), `batch_completion_success`, `batch_sla_violation_total`
    - FastAPI 미들웨어에 요청별 레이턴시 히스토그램 기록 로직 추가
    - Fallback_Handler에 `recommendation_fallback_total` 카운터 증가 로직 추가
    - `GET /metrics` 엔드포인트 노출 (Prometheus scrape용)
    - _Requirements: 10.2_

  - [x] 14.2 이상 상황 알림 발송 로직 구현
    - `src/monitoring/alerts.py`에 `AlertManager` 클래스 작성
    - 배치 처리 실패, Fallback 활성화, P99 레이턴시 10ms 초과 탐지 시 알림 발송 트리거 구현
    - Grafana AlertManager 웹훅 또는 외부 알림 채널 연동 (설정 파일로 주입)
    - _Requirements: 10.3_

  - [ ]* 14.3 Property 16 테스트: 이상 상황 알림 발송 불변성
    - **Property 16: 이상 상황 알림 발송 불변성**
    - 배치 처리 실패, Fallback 활성화, P99 레이턴시 10ms 초과 모든 이상 상황 유형에 대해 알림 발송이 항상 트리거되는지 검증. 어떤 이상 상황도 알림 없이 묵과되지 않는지 확인
    - **Validates: Requirements 10.3**

  - [ ]* 14.4 Property 17 테스트: A/B 배정 정보의 분석 저장소 기록 불변성
    - **Property 17: A/B 배정 정보의 분석 저장소 기록 불변성**
    - 모든 유저 추천 서빙 요청 처리 후 분석 저장소에 `user_id`와 `ab_group` 필드가 포함된 레코드가 항상 기록되는지 검증
    - **Validates: Requirements 10.4**

- [ ] 15. Batch_Processor (Airflow DAG) 및 LangGraph 오케스트레이션 구현
  - [x] 15.1 LangGraph 추천 상태 머신 구현
    - `src/batch/graph.py`에 `RecommendationState` TypedDict 정의
    - 10개 노드 구현: `load_profile`, `check_cold_start`, `classify_risk`, `high_risk_recommend`, `low_risk_recommend`, `cold_start_recommend`, `rerank`, `generate_reasons`, `fallback_route`, `cache_result`
    - `build_recommendation_graph()` 함수로 컴파일된 그래프 반환
    - 조건부 엣지: 프로파일 로드 실패 → fallback_route, is_cold_start → cold_start_recommend, risk_level HIGH/LOW 분기 등
    - _Requirements: 3.1, 3.2, 3.3, 6.1, 6.2, 6.3_

  - [ ] 15.2 Airflow DAG 구현
    - `dags/book_flow_daily_batch.py`에 DAG 정의 (`schedule="30 0 * * *"`, SLA=06:00)
    - 10개 Airflow 태스크 구현: `load_active_users`, `classify_risk`, `recommend_high_risk`, `recommend_low_risk`, `recommend_cold_start`, `generate_reasons`(LangGraph ThreadPoolExecutor 32개 병렬), `cache_to_redis`(RENAME 원자적 교체), `update_global_popular`, `validate_cache`(적재율 ≥ 95% 검증), `report_alert`
    - KubernetesExecutor 설정 및 태스크별 Pod 동적 생성 설정
    - SLA 초과(06:00 미완료) 시 Grafana 알람 + 5분 이내 알림 + Fallback_Handler 활성화 처리
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

  - [ ]* 15.3 Property 13 테스트: 배치 완료 리포트의 필수 필드 불변성
    - **Property 13: 배치 완료 리포트의 필수 필드 불변성**
    - 임의의 `(total_users, processed_users, failed_users, elapsed_seconds)` 조합에 대해 생성된 `BatchReport`에 `total_users`, `processed_users`, `failed_users`, `elapsed_seconds`, `sla_met` 5개 필드가 모두 포함되는지 검증
    - **Validates: Requirements 7.4**

- [ ] 16. Kubernetes 배포 매니페스트 작성
  - [ ] 16.1 Serving_API K8s 리소스 작성
    - `k8s/serving/deployment.yaml` (`namespace=book-flow-serving`): `replicas=3`, `RollingUpdate(maxUnavailable=0, maxSurge=1)`, `podAntiAffinity`, readinessProbe/livenessProbe(`/v1/health`), 리소스 제한 설정
    - `k8s/serving/hpa.yaml`: `minReplicas=3`, `maxReplicas=10`, CPU 사용률 70% 트리거
    - `k8s/serving/pdb.yaml`: `minAvailable=2`
    - _Requirements: 9.3_

  - [ ] 16.2 PostgreSQL+pgvector StatefulSet 및 Redis Sentinel 매니페스트 작성
    - `k8s/infra/postgresql-statefulset.yaml` (`namespace=book-flow-infra`): `image=pgvector/pgvector:pg16`, `replicas=1` (PoC), PVC 100Gi, K8s Secret으로 비밀번호 주입
    - `k8s/infra/redis-statefulset.yaml` (`namespace=book-flow-infra`): `replicas=3`, PVC 50Gi, Sentinel 설정
    - `k8s/infra/namespaces.yaml`: `book-flow-serving`, `book-flow-batch`, `book-flow-infra`, `book-flow-llm`, `book-flow-embed`, `monitoring` 네임스페이스 정의
    - _Requirements: 9.3_

  - [ ] 16.3 vLLM GPU Deployment 및 임베딩 서버 매니페스트 작성
    - `k8s/llm/vllm-exaone-deployment.yaml` (`namespace=book-flow-llm`): `replicas=1`, `strategy.type=Recreate`, `nodeSelector: accelerator: nvidia-gpu`, GPU toleration, readinessProbe(`/health`, `initialDelaySeconds=60`), EXAONE 모델 args
    - `k8s/llm/vllm-llama-deployment.yaml` (`namespace=book-flow-llm`): Llama 3.3 동일 구성
    - `k8s/embed/embedding-deployment.yaml` (`namespace=book-flow-embed`): `replicas=2`, bge-m3 / KoSimCSE 서버
    - Langfuse Cloud 자격증명 K8s Secret (`namespace=book-flow-batch`, Airflow DAG에서 참조): `kubectl create secret generic langfuse-credentials` 생성 스크립트
    - _Requirements: 7.1_

  - [ ] 16.4 Airflow Helm values 및 Prometheus+Grafana 스택 설정 파일 작성
    - `k8s/airflow/values.yaml` (`namespace=book-flow-batch`): `executor=KubernetesExecutor`, `scheduler.replicas=2`, `webserver.replicas=2`, PostgreSQL 메타데이터 DB 설정
    - `k8s/monitoring/kube-prometheus-stack-values.yaml` (`namespace=monitoring`): Prometheus `replicas=1` (PoC; Production: 2), `retention=30d`, `storage=50Gi` (PoC; Production: 100Gi); Grafana `replicas=1` (PoC; Production: 2), `persistence=10Gi`; Alertmanager `replicas=1` (PoC; Production: 2)
    - 각 values 파일 상단 주석으로 명시: "Airflow(`book-flow-batch` 네임스페이스)와 Prometheus/Grafana(`monitoring` 네임스페이스)는 동일 K8s 클러스터 내 별개 네임스페이스에 배치됨"
    - _Requirements: 10.2, 10.3_

- [ ] 17. 통합 테스트 및 최종 검증
  - [ ] 17.1 컴포넌트 간 통합 테스트 작성
    - `tests/integration/test_signal_to_classifier.py`: Signal_Collector → Risk_Classifier 신호 갱신 후 분류기가 갱신 데이터를 사용하는지 검증 (실제 PostgreSQL 또는 Docker Compose 저장소 연동)
    - `tests/integration/test_engine_search.py`: RecommendationEngine → SearchEngine `hybrid_search()` 호출 확인 (SearchEngine mock 주입)
    - `tests/integration/test_batch_to_serving.py`: Batch_Processor 저장 후 Serving_API 조회 검증 (fakeredis 또는 Redis 컨테이너)
    - `tests/integration/test_sla_alert.py`: 배치 SLA 초과 시 알림 발송 트리거 검증 (Airflow DAG 단위 테스트)
    - _Requirements: 7.3, 7.5, 9.1_

  - [ ]* 17.2 스모크 테스트 스크립트 작성
    - `scripts/smoke_test.py` 작성: Redis Sentinel 연결(`book-flow-infra`), PostgreSQL+pgvector 연결(`book-flow-infra`), vLLM 엔드포인트 ping(`book-flow-llm`, EXAONE/Llama), Nginx Ingress 응답(`book-flow-serving`), Airflow DAG 등록 상태(`book-flow-batch`), Langfuse Cloud API 연결, Prometheus scrape 타겟 상태(`monitoring`) 순차 확인
    - 각 체크 항목에 대상 네임스페이스를 주석으로 명시
    - 모든 체크 실패 시 명확한 오류 메시지와 종료 코드 1 반환
    - _Requirements: 9.3, 10.2_

- [ ] 18. 데이터 품질 및 개인정보 처리 구현
  - [ ] 18.1 신호 유효성 검사 구현
    - `src/signals/validator.py`에 `SignalValidator` 클래스 작성
    - 유효성 검사 규칙 구현: 페이지 번호 범위, 읽기 속도 0.1~100 wpm, 세션 시간 10초 이상
    - 1분 내 100건 이상 신호 발생 시 이상치 표시 로직 구현
    - SignalCollector에 유효성 검사 통합
    - _Requirements: 13.1, 13.2_

  - [ ] 18.2 데이터 수집 동의 및 보존 기간 처리 구현
    - `src/privacy/consent.py`에 동의 여부 확인 로직 구현
    - 동의하지 않은 유저는 신호 수집 없이 콜드 스타트 전략으로 라우팅
    - Redis TTL 및 PostgreSQL 행 만료 정책으로 90일 보존 기간 적용
    - _Requirements: 12.1, 12.2, 12.3_

- [ ] 19. 성과 측정 지표 구현
  - [ ] 19.1 추천 전환 퍼널 추적 구현
    - `src/monitoring/conversion.py`에 퍼널 단계별 이벤트 추적 로직 구현
    - 퍼널 단계: 노출 → 클릭 → 독서 시작(10% 이상) → 완독 → 구독 유지
    - 유저별 위험 등급 판정 시점 기록 → 이후 완독 이벤트 발생 여부 추적
    - 클릭 후 독서 시작율, 완독 전환율을 Grafana 대시보드 패널로 노출
    - _Requirements: 11.1_

  - [ ]* 19.2 A/B 테스트 결과 분석 스크립트 작성
    - `scripts/ab_test_analysis.py`: 실험군/대조군별 Day 30 Retention 비교
    - p-value 계산 (scipy.stats.chi2_contingency) 및 최소 효과 크기 판정 로직 구현
    - 분석 결과를 CSV + 요약 텍스트로 출력
    - _Requirements: 11.2_

- [ ] 20. 최종 Checkpoint — 전체 테스트 스위트 통과 확인
  - 모든 단위 테스트, PBT(17개 Property), 통합 테스트가 통과하는지 확인한다. 실패 시 원인을 파악하고 수정 후 재확인한다. 전체 핵심 비즈니스 로직 라인 커버리지 90% 이상 달성 여부를 확인한다.

---

## Notes

- 태스크에 `*` 표시된 하위 항목은 선택 사항이며 MVP 속도를 위해 건너뛸 수 있다
- 각 태스크는 특정 요구사항을 참조하여 추적 가능성을 보장한다
- 체크포인트는 점진적인 검증을 위해 중간마다 배치되어 있다
- PBT는 Hypothesis(`@settings(max_examples=100)` 이상)를 사용하며, 17개 Correctness Property 전부를 구현 태스크와 가깝게 배치한다
- 단위 테스트는 PBT가 커버하지 않는 구체적인 케이스(LLM_Client 인터페이스 계약, 규칙 기반 Fallback 문구 키워드 포함 여부, Redis RENAME 원자적 교체, 콜드 스타트 전환 경계값)에 집중한다
- Redis 테스트는 `fakeredis` 라이브러리로, pgvector 검색 테스트는 PostgreSQL 컨테이너 또는 mock으로 진행한다
- K8s 매니페스트는 코드로 관리되며 CI/CD 파이프라인에서 `kubectl apply` 또는 `helm upgrade`로 배포한다
- Airflow(`book-flow-batch`)와 Prometheus/Grafana(`monitoring`)는 동일 K8s 클러스터 내 별개 네임스페이스로 분리 운영한다

---

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1", "2.3", "3.1", "5.1", "5.2"] },
    { "id": 2, "tasks": ["2.2", "2.4", "2.5", "3.2", "3.3", "6.1", "6.2"] },
    { "id": 3, "tasks": ["6.3", "8.1", "10.1"] },
    { "id": 4, "tasks": ["6.4", "6.5", "6.6", "6.7", "6.8", "8.2", "11.1"] },
    { "id": 5, "tasks": ["8.3", "9.1", "11.2", "13.1"] },
    { "id": 6, "tasks": ["9.2", "9.3", "10.2", "13.2"] },
    { "id": 7, "tasks": ["9.4", "14.1", "14.2", "15.1"] },
    { "id": 8, "tasks": ["14.3", "14.4", "15.2"] },
    { "id": 9, "tasks": ["15.3", "16.1", "16.2"] },
    { "id": 10, "tasks": ["16.3", "16.4"] },
    { "id": 11, "tasks": ["17.1", "17.2", "18.1", "18.2"] },
    { "id": 12, "tasks": ["19.1", "19.2"] },
    { "id": 13, "tasks": ["20"] }
  ]
}
```
