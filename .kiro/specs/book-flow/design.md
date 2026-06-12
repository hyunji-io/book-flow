# Design Document — Book-Flow

## Overview

Book-Flow는 구독형 도서 플랫폼의 **Churn 방어 추천 엔진**이다. 핵심 목표는 구독 해지 위험이 높은 유저를 메인 화면에서 선제적으로 방어하는 것이다.

### 설계 목표

- **Churn 방어**: 이탈 위험 HIGH 유저에게 완독 가능한 도서를 우선 노출하여 Day 30 Retention 12%p 향상
- **저지연 서빙**: 새벽 배치 사전 계산 + Redis 캐싱으로 피크 트래픽 시에도 P99 < 10ms 보장
- **비용 독립성**: vLLM, PostgreSQL+pgvector, Redis, Airflow 등 오픈소스 스택 중심으로 운영, 외부 상용 AI 의존 없음
- **운영 효율성**: Langfuse Cloud(LLM 추론 관제)는 관리형 SaaS로 위임, 운영 부담 최소화
- **실험 안전성**: LLM_Client 추상화 레이어를 통해 서비스 중단 없는 다중 모델 A/B 테스트
- **장애 격리**: Fallback 계층화(전날 캐시 → 인기 도서 표준 목록)로 추천 시스템 장애가 서비스 전체 장애로 전파되지 않도록 차단

### 핵심 흐름 요약

```
[독서 중간 신호 수집] → [이탈 위험 등급 판정] → [새벽 배치: 추천 목록 + 추천 사유 사전 계산]
                                                              ↓
[유저 메인 화면 요청] → [Redis 캐시 조회] → [즉시 응답] or [Fallback]
```

---

## Architecture

### 시스템 전체 구조

Book-Flow는 **오프라인 배치 경로(Offline Path)**와 **온라인 서빙 경로(Online Path)**로 구성된다.

```mermaid
graph TD
    subgraph Offline["오프라인 배치 경로 (새벽 시간대)"]
        A[Signal_Collector<br/>Redis Streams XADD] --> SC[SignalConsumer<br/>XREAD → DB 저장]
        SC --> SIGDB[(신호 저장소<br/>PostgreSQL/ClickHouse)]
        SIGDB --> B[Risk_Classifier<br/>이탈 위험 등급 판정]
        B --> C[Recommendation_Engine<br/>도서 후보 검색]
        C --> D[Search_Engine<br/>Elasticsearch BM25+벡터]
        D --> C
        C --> E[Reason_Generator<br/>추천 사유 문구 생성]
        E --> F[LLM_Router<br/>A/B 테스트 분기]
        F --> G[ExaoneClient<br/>vLLM - EXAONE 3.5]
        F --> H[LlamaKoreanClient<br/>vLLM - Llama 3.3]
        G --> E
        H --> E
        E --> I[Cache_Store<br/>Redis Sentinel/Cluster]
    end

    subgraph Online["온라인 서빙 경로 (실시간)"]
        J[유저 메인 화면 요청] --> K[Serving_API<br/>FastAPI + Nginx]
        K --> I
        I -->|캐시 히트| K
        I -->|캐시 미스| L[Fallback_Handler]
        L -->|전날 캐시| I
        L -->|인기 도서 표준 목록| K
        K --> M[유저 응답]
    end

    subgraph Monitoring["모니터링"]
        N["☁️ Langfuse Cloud<br/>LLM 추론 추적 (SaaS)"]
        O[Prometheus + Grafana<br/>K8s 시스템 메트릭]
        P[Airflow<br/>배치 오케스트레이션]
    end

    E -.-> N
    K -.-> O
    P -.-> Offline
```

### 설계 원칙

1. **배치/서빙 분리**: 무거운 AI 연산은 새벽 배치에서 수행, 서빙은 캐시 조회만 담당
2. **추상화를 통한 확장**: `LLM_Client`, `SearchEngine`, `SignalStore`, `EmbeddingClient` 인터페이스로 핵심 컴포넌트를 추상화하여 PoC → 프로덕션 전환 시 구현체만 교체
3. **계층형 Fallback**: 캐시 미스 → 전날 캐시 → 표준 목록 순서로 항상 응답 보장
4. **LangGraph 오케스트레이션**: 배치 파이프라인 내 유저별 추천 분기(콜드스타트/HIGH/LOW/Fallback)를 명시적 상태 다이어그램으로 표현하여 테스트 가능성과 확장성을 확보
5. **K8s 기반 고가용성**: 유저 직접 응답 경로(Serving_API)와 캐시(Redis)는 이중화 필수. 모니터링 인프라는 PoC 단계에서는 단일 구성 허용
6. **클라우드/Self-Hosted 역할 분리**: 운영 부담이 큰 LLM 추론 관제(Langfuse Cloud)는 외부 관리형 SaaS로, 데이터가 직접 오가는 핵심 인프라(Redis, vLLM, Prometheus/Grafana)는 K8s self-hosted로 운영

### 배포 구성

> PoC 단계와 프로덕션 단계의 구성을 분리하여 명시한다. PoC에서는 핵심 서빙/캐시 이중화는 유지하되, 교체 가능한 컴포넌트는 가장 단순한 구현체로 시작한다.

| 컴포넌트 | PoC 구현체 | 프로덕션 교체 대상 | PoC 고가용성 | 프로덕션 고가용성 |
|---|---|---|---|---|
| Serving_API | FastAPI | FastAPI (동일) | replicas=3, PDB minAvailable=2 | replicas≥3, HPA(CPU 70%), PDB |
| Ingress | Nginx Ingress Controller | 동일 | 다중 노드 | 다중 노드 |
| Signal_Collector | FastAPI | 동일 | replicas=2 | replicas≥2, HPA |
| SignalConsumer | Python worker | 동일 | replicas=2 | replicas=2 |
| Cache_Store | Redis Sentinel 3Pod | 동일 | **Sentinel HA 필수** | Sentinel → Cluster 전환 가능 |
| Signal Stream | Redis Streams (공용 Redis) | 동일 | Consumer Group | Consumer Group |
| Search_Engine | **pgvector** (PostgreSQL 내장) | Elasticsearch / OpenSearch | Primary-Replica | 3노드 클러스터 |
| 신호 저장소 | **PostgreSQL 단일** | PostgreSQL + ClickHouse 분리 | Primary-Replica | Primary-Replica + Read Replica |
| 임베딩 모델 | **bge-m3 단일** (Airflow Job 방식) | bge-m3 + KoSimCSE 분리 서버 | on-demand (배치 Job) | K8s Deployment replicas≥2 |
| LLM 추론 | vLLM | 동일 | 각 1 Pod (GPU) | GPU 수평 확장 |
| 배치 오케스트레이션 | Airflow + LangGraph 상태 머신 | 동일 (노드/엣지 확장) | Scheduler HA 2Pod | KubernetesExecutor + Worker autoscaling |
| LLM 추론 관제 | **Langfuse Cloud** | 동일 | SaaS 제공 | SaaS 제공 |
| 시스템 메트릭 | Prometheus + Grafana (단일) | 동일 | **단일 Pod 허용** | HA(replicas=2) |


---

## Components and Interfaces

### 1. Signal_Collector

독서 중간 신호를 수집하여 저장소에 반영한다.

```python
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

@dataclass
class ReadingSignal:
    user_id: str
    book_id: str
    event_type: str          # "page_exit" | "speed_drop" | "session_end"
    page_number: Optional[int]
    reading_speed_wpm: Optional[float]
    session_start: Optional[datetime]
    session_end: Optional[datetime]
    timestamp: datetime

class SignalCollector:
    def collect_page_exit(self, user_id: str, book_id: str, page: int) -> None: ...
    def collect_speed_drop(self, user_id: str, book_id: str, current_speed: float, avg_speed: float) -> None: ...
    def collect_session(self, user_id: str, book_id: str, start: datetime, end: datetime) -> None: ...
    def get_signals(self, user_id: str, days: int = 30) -> list[ReadingSignal]: ...
```

**속도 저하 판정 기준**: 직전 10분 평균 대비 현재 읽기 속도가 50% 이상 감소한 경우 신호 기록

### 2. Risk_Classifier

중간 신호와 구독 이력을 종합하여 이탈 위험 등급을 판정한다.

```python
from enum import Enum

class RiskLevel(Enum):
    HIGH = "HIGH"
    LOW = "LOW"

@dataclass
class RiskAssessment:
    user_id: str
    risk_level: RiskLevel
    completed_books_last_30d: int
    subscription_months: int
    assessed_at: datetime
    fallback_reason: Optional[str]

class RiskClassifier:
    def classify(self, user_id: str) -> RiskAssessment: ...
```

**HIGH 판정 조건**: `구독 기간 3개월 이상 6개월 이하` AND `최근 30일 완독 도서 수 = 0`

**데이터 조회 불가 시**: LOW로 기본 분류 후 오류 사유 로깅

### 3. Recommendation_Engine

위험 등급과 독서 이력을 바탕으로 도서 후보를 선정하는 핵심 컴포넌트이다. 1단계 ES 검색 → 2단계 리랭킹 → 3단계 MMR 다양성 보정을 거쳐 최종 추천 목록을 생성한다.

```python
@dataclass
class RecommendedBook:
    book_id: str
    title: str
    author: str
    estimated_reading_hours: float
    engagement_score: float
    recommendation_rank: int

@dataclass
class RecommendationResult:
    user_id: str
    risk_level: RiskLevel
    strategy: str               # "high_risk" | "low_risk" | "cold_start" | "fallback"
    books: list[RecommendedBook]
    generated_at: datetime

class RecommendationEngine:
    def recommend(self, user_id: str, risk_assessment: RiskAssessment) -> RecommendationResult: ...
    def _is_cold_start(self, user_id: str) -> bool: ...
    def _recommend_high_risk(self, user_id: str) -> list[RecommendedBook]: ...
    def _recommend_low_risk(self, user_id: str) -> list[RecommendedBook]: ...
    def _recommend_cold_start(self, user_id: str) -> list[RecommendedBook]: ...
```

### 4. Search_Engine (Elasticsearch 래퍼)

BM25와 벡터 검색을 RRF로 결합한 하이브리드 검색으로 도서 후보군을 조회한다.

```python
@dataclass
class BookSearchQuery:
    text_query: Optional[str]
    vector_embedding: Optional[list[float]]
    genre_filter: Optional[list[str]]
    max_reading_hours: Optional[float]
    engagement_score_min: Optional[float]
    top_k: int = 50   # 리랭킹을 위해 넓은 후보 확보

class SearchEngine:
    def hybrid_search(self, query: BookSearchQuery) -> list[RecommendedBook]: ...
    def retrieve_chunks(self, book_id: str, query_embedding: list[float], top_k: int = 3) -> list: ...
```

### 5. Reason_Generator

LLM_Client와 RAG 컨텍스트를 통해 개인화 추천 사유 문구를 생성한다.

```python
class ReasonGenerator:
    def __init__(self, llm_router: "LLMRouter", rag_builder: "RAGContextBuilder"): ...

    def generate(self, user_id: str, user_profile: dict, book: RecommendedBook) -> str:
        """3초 이내 응답 보장. 실패 시 규칙 기반 대체 문구 반환."""
        ...

    def _fallback_reason(self, user_profile: dict, book: RecommendedBook) -> str:
        """
        HIGH 유저: "{분량}쪽 분량으로 {n}일 안에 완독하기 좋아요."
        LOW 유저:  "최근 읽으신 {최근 도서}와 비슷한 분위기예요."
        """
        ...
```

### 6. LLM_Client / LLM_Router

모델 추상화 및 A/B 테스트 분기를 담당한다.

```python
from abc import ABC, abstractmethod

class LLMClient(ABC):
    @abstractmethod
    def generate_recommendation_reason(
        self, user_profile: dict, book_metadata: dict
    ) -> str: ...

class ExaoneClient(LLMClient):
    """EXAONE 3.5 — 짧고 자연스러운 한국어 추천 문구"""
    def __init__(self, endpoint: str, timeout: float = 3.0): ...
    def generate_recommendation_reason(self, user_profile: dict, book_metadata: dict) -> str: ...

class LlamaKoreanClient(LLMClient):
    """Llama 3.3 — 심층 독서 이력 기반 카피라이팅"""
    def __init__(self, endpoint: str, timeout: float = 5.0): ...
    def generate_recommendation_reason(self, user_profile: dict, book_metadata: dict) -> str: ...

@dataclass
class ABTestConfig:
    group_ratios: dict[str, float]   # {"exaone": 0.5, "llama": 0.5}

class LLMRouter:
    def __init__(self, clients: dict[str, LLMClient], config: ABTestConfig): ...
    def get_client_for_user(self, user_id: str) -> LLMClient: ...
    def register_client(self, name: str, client: LLMClient) -> None: ...
```

**설정 파일 구조 (YAML)**

```yaml
llm_router:
  strategy: hash_mod
  clients:
    exaone:
      endpoint: "http://vllm-exaone.book-flow-llm.svc.cluster.local:8000/v1"
      weight: 0.5
    llama:
      endpoint: "http://vllm-llama.book-flow-llm.svc.cluster.local:8000/v1"
      weight: 0.5
```

### 7. Cache_Store (Redis 래퍼)

추천 결과를 저장하고 서빙 시 조회한다.

```python
@dataclass
class CachedRecommendation:
    user_id: str
    result: RecommendationResult
    reasons: dict[str, str]      # book_id → 추천 사유 문구
    ab_group: str
    cached_at: datetime
    expires_at: datetime

class CacheStore:
    def set(self, user_id: str, data: CachedRecommendation, ttl_seconds: int) -> None: ...
    def get(self, user_id: str) -> Optional[CachedRecommendation]: ...
    def get_previous_day(self, user_id: str) -> Optional[CachedRecommendation]: ...
    def delete(self, user_id: str) -> None: ...
```

**Redis 키 네이밍**:
- `rec:{user_id}:current` — 오늘 배치 결과 (TTL: 36시간)
- `rec:{user_id}:prev` — 전날 배치 결과 (Fallback용, TTL: 60시간)
- `global:popular_recs` — 인기 도서 표준 목록 (TTL: 6시간)

**무중단 교체**: `RENAME` 명령으로 배치 완료 후 원자적 교체

### 8. Serving_API

유저 요청을 받아 Redis 캐시에서 추천 결과를 조회하고 반환한다.

**엔드포인트**

```
GET /v1/recommendations/{user_id}?top_k=10
```

```python
@dataclass
class RecommendationResponse:
    user_id: str
    risk_level: str
    books: list[RecommendedBook]
    reasons: dict[str, str]
    strategy: str
    source: str                  # "cache" | "fallback_prev" | "fallback_popular"
    served_at: datetime
    is_fallback: bool
```

### 9. Fallback_Handler

캐시 미스 또는 장애 시 2단계 대체 추천을 즉시 제공한다.

```python
from enum import Enum

class FallbackReason(str, Enum):
    CACHE_MISS = "CACHE_MISS"
    BATCH_FAILURE = "BATCH_FAILURE"
    INFRA_FAILURE = "INFRA_FAILURE"

class FallbackHandler:
    def handle(self, user_id: str, reason: FallbackReason) -> RecommendationResponse:
        """
        1순위: 전날 캐시 (rec:{user_id}:prev)
        2순위: 플랫폼 전체 인기 도서 표준 목록 (global:popular_recs)
        응답 시간: 200ms 이내
        """
        ...

    def _get_popular_books(self) -> list[RecommendedBook]:
        """Redis 장애 시 대비 인기 도서 100건을 인메모리 LRU 캐시에도 보관"""
        ...
```

### 10. Batch_Processor (Airflow DAG)

```
DAG: book_flow_daily_batch
스케줄: 매일 00:30 시작 (SLA: 06:00 완료)
실행 환경: K8s KubernetesExecutor (태스크당 Pod 동적 생성)

Task 순서:
  1. load_active_users       — 전체 구독 유저 목록 추출
  2. classify_risk           — 유저별 이탈 위험 등급 판정 (배치 병렬)
  3. recommend_*             — LangGraph 실행 (HIGH / LOW / 콜드스타트 분기)
  4. generate_reasons        — RAG + LLM 추천 문구 생성 (병렬, vLLM 배치 추론)
  5. cache_to_redis          — Redis RENAME 원자적 교체 저장
  6. update_global_popular   — 인기 도서 Fallback 갱신
  7. validate_cache          — 캐시 적재율 검증 (≥ 95%)
  8. report / alert          — 완료 리포트 또는 SLA 초과 알림 → Langfuse Cloud + Prometheus
```

---

## Infrastructure & High Availability

### Kubernetes 클러스터 구성

```
[Node Pools]
  general-pool    (CPU): Serving_API, Fallback_Handler, Airflow, Redis, ES, 임베딩 서버
  gpu-pool        (GPU): vLLM (EXAONE, Llama) — GPU 노드 분리
  monitoring-pool (CPU): Prometheus, Grafana, Alertmanager

[Namespaces]
  book-flow-serving   — Serving_API, Ingress
  book-flow-batch     — Airflow, LangGraph 워커
  book-flow-infra     — Redis, Elasticsearch, PostgreSQL/ClickHouse
  book-flow-llm       — vLLM (GPU 노드 배치)
  book-flow-embed     — 임베딩 서버
  monitoring          — Prometheus, Grafana, Alertmanager
```

### 서빙 레이어 고가용성

```yaml
# Serving_API Deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: serving-api
  namespace: book-flow-serving
spec:
  replicas: 3
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxUnavailable: 0      # 무중단 배포
      maxSurge: 1
  template:
    spec:
      affinity:
        podAntiAffinity:     # 서로 다른 노드에 분산
          requiredDuringSchedulingIgnoredDuringExecution:
            - topologyKey: "kubernetes.io/hostname"
      containers:
        - name: serving-api
          image: book-flow/serving-api:latest
          resources:
            requests: { cpu: "500m", memory: "512Mi" }
            limits:   { cpu: "2",    memory: "2Gi" }
          readinessProbe:
            httpGet: { path: /v1/health, port: 8000 }
            initialDelaySeconds: 5
            periodSeconds: 5
          livenessProbe:
            httpGet: { path: /v1/health, port: 8000 }
            initialDelaySeconds: 15
            periodSeconds: 10
---
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: serving-api-pdb
spec:
  minAvailable: 2            # 최소 2 Pod 항상 유지
  selector:
    matchLabels: { app: serving-api }
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: serving-api-hpa
spec:
  scaleTargetRef: { kind: Deployment, name: serving-api }
  minReplicas: 3
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target: { type: Utilization, averageUtilization: 70 }
```

### Redis 고가용성 (Sentinel)

```yaml
# Redis StatefulSet — Sentinel 3 Pod 구성
# master 1개 + replica 2개, Sentinel이 자동 failover 담당

apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: redis
  namespace: book-flow-infra
spec:
  replicas: 3
  serviceName: redis
  template:
    spec:
      containers:
        - name: redis
          image: redis:7.2-alpine
          resources:
            requests: { cpu: "500m", memory: "2Gi" }
            limits:   { cpu: "2",    memory: "8Gi" }
          volumeMounts:
            - name: redis-data
              mountPath: /data
  volumeClaimTemplates:
    - metadata: { name: redis-data }
      spec:
        accessModes: ["ReadWriteOnce"]
        resources:
          requests: { storage: "50Gi" }
```

**Failover 시나리오**: Sentinel이 master Pod 장애를 감지하면 자동으로 replica 중 하나를 master로 승격. Serving_API는 Sentinel 엔드포인트를 통해 항상 현재 master에 연결.

### PostgreSQL + pgvector StatefulSet (PoC Search_Engine + 신호 저장소)

PoC에서는 PostgreSQL 하나로 신호 저장소와 pgvector 검색을 통합 운영한다.

```yaml
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: postgresql
  namespace: book-flow-infra
spec:
  replicas: 1          # PoC: 단일 / Production: Primary-Replica
  serviceName: postgresql
  template:
    spec:
      containers:
        - name: postgresql
          image: pgvector/pgvector:pg16
          env:
            - name: POSTGRES_DB
              value: "bookflow"
            - name: POSTGRES_PASSWORD
              valueFrom:
                secretKeyRef: { name: pg-credentials, key: password }
          resources:
            requests: { cpu: "1", memory: "4Gi" }
            limits:   { cpu: "4", memory: "16Gi" }
          volumeMounts:
            - name: pg-data
              mountPath: /var/lib/postgresql/data
  volumeClaimTemplates:
    - metadata: { name: pg-data }
      spec:
        accessModes: ["ReadWriteOnce"]
        resources:
          requests: { storage: "100Gi" }
```

> **프로덕션 전환 시**: `SearchEngine` 인터페이스를 유지한 채 `ElasticsearchEngine` 구현체로 교체. PostgreSQL은 신호 저장소 역할만 유지.

### Elasticsearch 고가용성 (프로덕션 참고용)

> PoC에서는 사용하지 않음. 프로덕션 전환 시 `SearchEngine` 인터페이스 구현체를 교체하여 적용.

```yaml
# 3노드 클러스터 — 프로덕션 전환 시 적용
# master-eligible: 3노드 모두 (split-brain 방지: quorum = 2)
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: elasticsearch
  namespace: book-flow-infra
spec:
  replicas: 3
  template:
    spec:
      initContainers:
        - name: sysctl
          command: ["sysctl", "-w", "vm.max_map_count=262144"]
          securityContext: { privileged: true }
      containers:
        - name: elasticsearch
          image: elasticsearch:8.13.0
          env:
            - name: ES_JAVA_OPTS
              value: "-Xms4g -Xmx4g"
          resources:
            requests: { cpu: "2", memory: "8Gi" }
            limits:   { cpu: "4", memory: "16Gi" }
```

### Airflow 고가용성

```yaml
# Airflow Helm chart (공식 apache-airflow chart)
# Scheduler HA: 2 Pod (Active-Passive, leader election)
# Worker: KubernetesExecutor (작업당 1 Pod 생성, 자동 스케일링)

airflow:
  executor: KubernetesExecutor
  scheduler:
    replicas: 2                  # Active-Passive HA
  webserver:
    replicas: 2
  workers:
    replicas: 0                  # KubernetesExecutor는 동적 생성
  postgresql:
    enabled: true                # Airflow 메타데이터 DB
    primary:
      persistence:
        size: "20Gi"
```

### vLLM 고가용성 (GPU 노드)

GPU 서버는 비용 문제로 단일 Pod이지만, 장애 시 자동 재시작과 롤링 업데이트로 다운타임을 최소화한다.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-exaone
  namespace: book-flow-llm
spec:
  replicas: 1
  strategy:
    type: Recreate               # GPU 메모리 공유 불가로 Recreate 사용
  template:
    spec:
      nodeSelector:
        accelerator: nvidia-gpu
      tolerations:
        - key: "nvidia.com/gpu"
          operator: "Exists"
          effect: "NoSchedule"
      containers:
        - name: vllm
          image: vllm/vllm-openai:latest
          args:
            - "--model=LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
            - "--max-model-len=4096"
            - "--tensor-parallel-size=1"
          resources:
            limits:
              nvidia.com/gpu: 1
          readinessProbe:
            httpGet: { path: /health, port: 8000 }
            initialDelaySeconds: 60    # 모델 로딩 대기
            periodSeconds: 10
```

### Langfuse Cloud 연동

Self-Hosted Langfuse를 제거하고 **Langfuse Cloud**를 사용한다. 운영팀은 PostgreSQL + ClickHouse + 웹서버를 직접 관리할 필요 없이 API 키만으로 연동된다.

```python
# Langfuse Cloud 연동 설정
import os
from langfuse import Langfuse

langfuse_client = Langfuse(
    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],    # K8s Secret에서 주입
    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    host="https://cloud.langfuse.com"                # Cloud 엔드포인트
)

# K8s Secret 구성
# kubectl create secret generic langfuse-credentials \
#   --from-literal=public-key=pk-lf-... \
#   --from-literal=secret-key=sk-lf-... \
#   -n book-flow-batch
```

**Langfuse Cloud vs Self-Hosted 비교**

| 항목 | Self-Hosted | Cloud |
|---|---|---|
| 운영 부담 | PostgreSQL + ClickHouse + 웹서버 직접 관리 | 없음 |
| 데이터 보존 | 직접 설정 | 플랜별 60일~무제한 |
| 비용 | 인프라 비용 (서버 + 관리 인력) | 사용량 기반 (무료 티어 존재) |
| 지연 | 네트워크 내부 | 외부 HTTPS 호출 (비동기 전송) |
| 채택 이유 | — | 배치 특성상 비동기 로깅으로 서빙 레이턴시 무영향 |

### 모니터링 스택 (K8s self-hosted)

Prometheus + Grafana는 `kube-prometheus-stack` Helm chart로 K8s 내에서 운영한다.

> **PoC 단계**: Prometheus, Grafana, Alertmanager 모두 단일 Pod으로 운영. 메트릭이 잠깐 끊겨도 서비스에는 영향 없으므로 HA는 프로덕션 전환 시 적용.

```yaml
# kube-prometheus-stack values (PoC)
prometheus:
  prometheusSpec:
    replicas: 1                  # PoC: 단일 / Production: 2
    retention: 30d
    storageSpec:
      volumeClaimTemplate:
        spec:
          resources:
            requests: { storage: "50Gi" }  # PoC: 50Gi / Production: 100Gi

grafana:
  replicas: 1                    # PoC: 단일 / Production: 2
  persistence:
    enabled: true
    size: "10Gi"

alertmanager:
  alertmanagerSpec:
    replicas: 1                  # PoC: 단일 / Production: 2 (gossip cluster)
```

### 배포 파이프라인 (CI/CD)

```
[코드 푸시]
  → GitHub Actions / ArgoCD 트리거
  → Docker 이미지 빌드 & 푸시 (레지스트리)
  → Helm chart 업데이트
  → K8s Rolling Update 실행
    → readinessProbe 통과 전까지 트래픽 미전달
    → 실패 시 자동 롤백 (maxUnavailable: 0)
```

---

## Components and Interfaces

### 확장 가능 추상화 인터페이스 (PoC → 프로덕션 교체 지점)

PoC에서는 각 인터페이스의 단순 구현체로 시작하고, 프로덕션 전환 시 인터페이스를 유지한 채 구현체만 교체한다. 비즈니스 로직은 항상 인터페이스에만 의존한다.

```python
from abc import ABC, abstractmethod

# ── 검색 엔진 추상화 ──────────────────────────────────────────────────
class SearchEngine(ABC):
    """
    PoC:        PgvectorSearchEngine  (PostgreSQL + pgvector)
    Production: ElasticsearchEngine  (ES 8.x / OpenSearch)
    """
    @abstractmethod
    def hybrid_search(self, query: "BookSearchQuery") -> list["RecommendedBook"]: ...

    @abstractmethod
    def retrieve_chunks(
        self, book_id: str, query_embedding: list[float], top_k: int = 3
    ) -> list: ...


# ── 신호 저장소 추상화 ────────────────────────────────────────────────
class SignalStore(ABC):
    """
    PoC:        PostgreSQLSignalStore  (단일 PostgreSQL)
    Production: ClickHouseSignalStore  (대용량 이벤트 집계)
    """
    @abstractmethod
    def write(self, signals: list["ReadingSignal"]) -> None: ...

    @abstractmethod
    def query(self, user_id: str, days: int = 30) -> list["ReadingSignal"]: ...


# ── 임베딩 클라이언트 추상화 ──────────────────────────────────────────
class EmbeddingClient(ABC):
    """
    PoC:        BgeM3EmbeddingClient  (bge-m3 단일 모델, 도서+유저 쿼리 모두)
    Production: 용도별 분리 서버 (bge-m3 도서용 / KoSimCSE 유저 쿼리용)
    """
    @abstractmethod
    def embed(self, text: str) -> list[float]: ...

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


# ── 배치 오케스트레이터 추상화 ────────────────────────────────────────
class RecommendationOrchestrator(ABC):
    """
    PoC:        LangGraphOrchestrator  (상태 다이어그램으로 분기 명시화)
    Production: LangGraphOrchestrator 유지, 노드/엣지 확장
    """
    @abstractmethod
    def run(self, user_id: str) -> "RecommendationResult": ...
```

**PoC 구현체 예시**

```python
class PgvectorSearchEngine(SearchEngine):
    """PostgreSQL + pgvector 기반 하이브리드 검색 PoC 구현체."""
    def __init__(self, dsn: str):
        self._dsn = dsn

    def hybrid_search(self, query: BookSearchQuery) -> list[RecommendedBook]:
        # pgvector cosine similarity + tsvector 풀텍스트 검색 결합
        sql = """
            SELECT book_id, title, author, total_pages, engagement_score,
                   (embedding <=> %s::vector) AS vec_dist,
                   ts_rank(search_vector, plainto_tsquery('korean', %s)) AS bm25_rank
            FROM books
            ORDER BY 0.6 * (1 - vec_dist) + 0.4 * bm25_rank DESC
            LIMIT %s
        """
        ...

    def retrieve_chunks(self, book_id: str, query_embedding: list[float], top_k: int = 3) -> list:
        sql = """
            SELECT chunk_text FROM book_chunks
            WHERE book_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        ...


class SimpleOrchestrator(RecommendationOrchestrator):
    """PoC 참고용 — LangGraph 없이 동일 분기 로직을 단순 함수로 표현한 예시."""

    def run(self, user_id: str) -> RecommendationResult:
        profile = self._load_profile(user_id)
        risk = self._classifier.classify(user_id)

        if profile.is_cold_start:
            candidates = self._engine._recommend_cold_start(user_id)
        elif risk.risk_level == RiskLevel.HIGH:
            candidates = self._engine._recommend_high_risk(user_id)
        else:
            candidates = self._engine._recommend_low_risk(user_id)

        if not candidates:
            return self._fallback.handle(user_id, FallbackReason.CACHE_MISS)

        reranked = rerank_and_diversify(candidates, profile, risk)
        reasons = self._reason_gen.generate_batch(profile, reranked)
        return RecommendationResult(
            user_id=user_id,
            risk_level=risk.risk_level,
            strategy=self._resolve_strategy(profile, risk),
            books=reranked,
            generated_at=datetime.utcnow(),
        )
```

---

### 1. Signal_Collector

독서 중간 신호를 수집하여 **Redis Streams**에 발행한다. 별도 Stream Consumer가 비동기로 신호 저장소에 기록하므로, 피크 트래픽 시 DB 직접 쓰기 병목을 방지한다.

```
앱 이벤트 → SignalCollector.collect_*() → Redis XADD (reading_signals stream)
                                                  ↓
                                        SignalConsumer (XREAD, 별도 K8s Deployment)
                                                  ↓
                                        신호 저장소 (PostgreSQL / ClickHouse)
```

```python
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

@dataclass
class ReadingSignal:
    user_id: str
    book_id: str
    event_type: str          # "page_exit" | "speed_drop" | "session_end"
    page_number: Optional[int]
    reading_speed_wpm: Optional[float]   # 분당 단어 수
    session_start: Optional[datetime]
    session_end: Optional[datetime]
    timestamp: datetime

class SignalCollector:
    """이벤트를 Redis Streams에 발행 (XADD). DB 직접 쓰기 없음."""
    def collect_page_exit(self, user_id: str, book_id: str, page: int) -> None: ...
    def collect_speed_drop(self, user_id: str, book_id: str, current_speed: float, avg_speed: float) -> None: ...
    def collect_session(self, user_id: str, book_id: str, start: datetime, end: datetime) -> None: ...
    def get_signals(self, user_id: str, days: int = 30) -> list[ReadingSignal]: ...

class SignalConsumer:
    """Redis Streams에서 XREAD로 이벤트를 소비하여 신호 저장소에 배치 기록."""
    def run(self, stream_key: str = "reading_signals", batch_size: int = 100) -> None: ...
    def _persist_batch(self, signals: list[ReadingSignal]) -> None: ...
    def _ack(self, stream_key: str, message_ids: list[str]) -> None: ...
```

**Redis Streams 구성**

```
Stream key: reading_signals
Consumer Group: signal-consumers
Consumer: signal-consumer-{pod-id}  (K8s Deployment replicas=2)

- XADD: SignalCollector가 이벤트 발행 (maxlen ~= 100,000, 약 1시간치 버퍼)
- XREADGROUP: SignalConsumer가 100건씩 배치 소비 → DB INSERT
- XACK: DB 저장 완료 후 메시지 확인
- 실패 시: pending entries 재처리 (XAUTOCLAIM, 5분 타임아웃)
```

**선택 근거**: Kafka는 독립 클러스터 운영 부담이 크고, 독서 이벤트 규모(초당 수백~수천 건)에는 이미 인프라에 있는 Redis Streams로 충분함.

**속도 저하 판정 기준**: 직전 10분 평균 대비 현재 읽기 속도가 50% 이상 감소한 경우 신호 기록

### 2. Risk_Classifier

중간 신호와 구독 이력을 종합하여 이탈 위험 등급을 판정한다.

```python
from enum import Enum

class RiskLevel(Enum):
    HIGH = "HIGH"
    LOW = "LOW"

@dataclass
class RiskAssessment:
    user_id: str
    risk_level: RiskLevel
    completed_books_last_30d: int
    subscription_months: int
    assessed_at: datetime
    fallback_reason: Optional[str]   # 데이터 조회 불가 시 사유

class RiskClassifier:
    def classify(self, user_id: str) -> RiskAssessment: ...
```

**HIGH 판정 조건**: `구독 기간 3개월 이상 6개월 이하` AND `최근 30일 완독 도서 수 = 0`

**데이터 조회 불가 시**: LOW로 기본 분류 후 오류 사유 로깅

### 3. Recommendation_Engine

위험 등급과 독서 이력을 바탕으로 도서 목록을 생성한다.

```python
@dataclass
class RecommendedBook:
    book_id: str
    title: str
    author: str
    estimated_reading_hours: float
    engagement_score: float      # 몰입도 지수
    recommendation_rank: int

@dataclass
class RecommendationResult:
    user_id: str
    risk_level: RiskLevel
    strategy: str               # "high_risk" | "low_risk" | "cold_start" | "fallback"
    books: list[RecommendedBook]
    generated_at: datetime

class RecommendationEngine:
    def recommend(self, user_id: str, risk_assessment: RiskAssessment) -> RecommendationResult: ...
    def _is_cold_start(self, user_id: str) -> bool: ...          # 완독+50%이상열람 < 3권
    def _recommend_high_risk(self, user_id: str) -> list[RecommendedBook]: ...
    def _recommend_low_risk(self, user_id: str) -> list[RecommendedBook]: ...
    def _recommend_cold_start(self, user_id: str) -> list[RecommendedBook]: ...
```

**HIGH 유저 도서 선별 로직**

```
readable_pages = avg_reading_speed_ppm × peak_session_minutes × next_billing_days
후보 도서 필터: total_pages ≤ readable_pages × 1.2 (20% 여유)
정렬 기준: engagement_score DESC, platform_completion_rate DESC
```

**콜드 스타트 전환 조건**: 완독 또는 50% 이상 열람 도서 수 ≥ 3권 → 개인화 전략으로 자동 전환

### 4. Search_Engine (Elasticsearch 래퍼)

BM25 키워드 검색과 벡터 검색을 결합한 하이브리드 검색으로 도서 후보군을 조회한다.

```python
@dataclass
class BookSearchQuery:
    text_query: Optional[str]
    vector_embedding: Optional[list[float]]   # bge-m3 / KoSimCSE
    genre_filter: Optional[list[str]]
    max_reading_hours: Optional[float]        # HIGH 위험 유저: 완독 가능 시간 필터
    engagement_score_min: Optional[float]
    top_k: int = 20

class SearchEngine:
    def hybrid_search(self, query: BookSearchQuery) -> list[RecommendedBook]: ...
```

**하이브리드 검색 전략**: BM25 점수(40%) + 벡터 유사도(60%) 가중 합산 (RRF 기반)

### 5. Reason_Generator

LLM_Client를 통해 개인화 추천 사유 문구를 생성한다.

```python
class ReasonGenerator:
    def __init__(self, llm_router: "LLMRouter"): ...

    def generate(self, user_id: str, user_profile: dict, book: RecommendedBook) -> str:
        """3초 이내 응답 보장. 실패 시 규칙 기반 대체 문구 반환."""
        ...

    def _fallback_reason(self, user_profile: dict, book: RecommendedBook) -> str:
        """
        LLM 호출 실패 시 규칙 기반 문구 생성.
        HIGH 유저: "{분량}쪽 분량으로 {n}일 안에 완독하기 좋아요."
        LOW 유저:  "최근 읽으신 {최근 도서}와 비슷한 분위기예요."
        """
        ...
```

**타임아웃 처리**: 3초 초과 시 `_fallback_reason()`으로 즉시 전환

### 6. LLM_Client / LLM_Router

모델 추상화 및 A/B 테스트 분기를 담당한다.

```python
from abc import ABC, abstractmethod

class LLMClient(ABC):
    @abstractmethod
    def generate_recommendation_reason(
        self, user_profile: dict, book_metadata: dict
    ) -> str: ...

class ExaoneClient(LLMClient):
    """EXAONE 3.5 — 짧고 자연스러운 한국어 추천 문구"""
    def __init__(self, endpoint: str, timeout: float = 3.0): ...
    def generate_recommendation_reason(self, user_profile: dict, book_metadata: dict) -> str: ...

class LlamaKoreanClient(LLMClient):
    """Llama 3.3 — 심층 독서 이력 기반 카피라이팅"""
    def __init__(self, endpoint: str, timeout: float = 5.0): ...
    def generate_recommendation_reason(self, user_profile: dict, book_metadata: dict) -> str: ...

@dataclass
class ABTestConfig:
    group_ratios: dict[str, float]   # {"exaone": 0.5, "llama": 0.5}
    # 설정 파일에서 로드 → 코드 재배포 없이 비율 조정 가능

class LLMRouter:
    def __init__(self, clients: dict[str, LLMClient], config: ABTestConfig): ...
    def get_client_for_user(self, user_id: str) -> LLMClient: ...
    def register_client(self, name: str, client: LLMClient) -> None: ...
```

**일관성 보장**: 동일 `user_id`는 해시 기반으로 항상 동일한 그룹에 배정

**설정 파일 구조 (YAML)**

```yaml
llm_router:
  strategy: hash_mod
  clients:
    exaone:
      endpoint: "http://vllm-exaone:8000/v1"
      weight: 0.5
    llama:
      endpoint: "http://vllm-llama:8000/v1"
      weight: 0.5
```

### 7. Cache_Store (Redis 래퍼)

추천 결과를 저장하고 서빙 시 조회한다.

```python
@dataclass
class CachedRecommendation:
    user_id: str
    result: RecommendationResult
    reasons: dict[str, str]      # book_id → 추천 사유 문구
    ab_group: str                # A/B 추적용
    cached_at: datetime
    expires_at: datetime

class CacheStore:
    def set(self, user_id: str, data: CachedRecommendation, ttl_seconds: int) -> None: ...
    def get(self, user_id: str) -> Optional[CachedRecommendation]: ...
    def get_previous_day(self, user_id: str) -> Optional[CachedRecommendation]: ...
    def delete(self, user_id: str) -> None: ...
```

**Redis 키 네이밍**:
- `rec:{user_id}:current` — 오늘 배치 결과 (TTL: 36시간)
- `rec:{user_id}:prev` — 전날 배치 결과 (Fallback용, TTL: 60시간)
- `global:popular_recs` — 인기 도서 표준 목록 (TTL: 6시간)

**무중단 교체**: `RENAME` 명령으로 배치 완료 후 원자적 교체

```
1. 신규 결과 → rec:{user_id}:new (SETEX 36h)
2. RENAME rec:{user_id}:current → rec:{user_id}:prev
3. RENAME rec:{user_id}:new → rec:{user_id}:current
```

### 8. Serving_API

유저 요청을 받아 캐시에서 추천 결과를 조회하고 반환한다.

**엔드포인트**

```
GET /v1/recommendations/{user_id}?top_k=10
```

```python
@dataclass
class RecommendationResponse:
    user_id: str
    risk_level: str
    books: list[RecommendedBook]
    reasons: dict[str, str]      # book_id → 추천 사유
    strategy: str
    source: str                  # "cache" | "fallback_prev" | "fallback_popular"
    served_at: datetime
    is_fallback: bool
```

### 9. Fallback_Handler

캐시 미스 또는 장애 시 대체 추천 목록을 즉시 제공한다.

```python
from enum import Enum

class FallbackReason(str, Enum):
    CACHE_MISS = "CACHE_MISS"
    BATCH_FAILURE = "BATCH_FAILURE"
    INFRA_FAILURE = "INFRA_FAILURE"

class FallbackHandler:
    def handle(self, user_id: str, reason: FallbackReason) -> RecommendationResponse:
        """
        1순위: 전날 캐시 (rec:{user_id}:prev)
        2순위: 플랫폼 전체 인기 도서 표준 목록 (global:popular_recs)
        응답 시간: 200ms 이내
        """
        ...

    def _get_popular_books(self) -> list[RecommendedBook]:
        """Redis 장애 시를 대비해 인기 도서 100건을 인메모리 LRU 캐시에도 보관"""
        ...
```

### 10. Batch_Processor (Airflow DAG)

```
DAG: book_flow_daily_batch
스케줄: 매일 00:30 시작 (SLA: 06:00 완료)

Task 순서:
  1. load_active_users       — 전체 구독 유저 목록 추출
  2. classify_risk           — 유저별 이탈 위험 등급 판정 (배치 병렬)
  3. recommend_high_risk     — HIGH 유저 도서 후보 선정
  4. recommend_low_risk      — LOW 유저 도서 후보 선정
  5. recommend_cold_start    — 콜드 스타트 유저 도서 후보 선정
  6. generate_reasons        — LLM 추천 문구 생성 (병렬, vLLM 배치 추론)
  7. cache_to_redis          — Redis 원자적 교체 저장 (RENAME)
  8. update_global_popular   — 인기 도서 Fallback 갱신
  9. validate_cache          — 캐시 적재율 검증 (≥ 95%)
 10. report / alert          — 완료 리포트 또는 SLA 초과 알림

SLA 초과 시: Grafana 알람 → 5분 이내 담당자 통보 + Fallback_Handler 활성화
```

---

## Data Models

### UserProfile

```python
@dataclass
class UserProfile:
    user_id: str
    subscription_start_date: datetime
    subscription_months: int              # 구독 기간 (월)
    completed_books_last_30d: int         # 최근 30일 완독 수
    read_books_total: int                 # 완독 + 50% 이상 열람 누적
    preferred_genres: list[str]           # 가입 시 선택 또는 이력 기반
    preferred_authors: list[str]
    avg_reading_speed_wpm: float          # 분당 단어 수 평균
    peak_reading_hours: list[int]         # 집중 독서 시간대 (0-23시)
    recent_books_read: list[str]          # 최근 읽은 book_id 목록
    next_billing_days: int                # 다음 결제일까지 남은 일수
    is_cold_start: bool                   # read_books_total < 3
    onboarding_genres: list[str]          # 가입 시 선택 장르
```

### BookMetadata

```python
@dataclass
class BookMetadata:
    book_id: str
    title: str
    author: str
    genre: list[str]
    word_count: int
    total_pages: int
    estimated_reading_hours: float        # word_count / 평균 속도 기준
    engagement_score: float               # 플랫폼 완독률 기반 몰입도 지수 (0.0 ~ 10.0)
    difficulty_level: int                 # 1(입문) ~ 5(고급)
    description: str
    embedding_vector: list[float]         # bge-m3 기반 임베딩
    platform_completion_rate: float       # 플랫폼 전체 완독률
```

### ReadingSignal

```python
@dataclass
class ReadingSignal:
    signal_id: str
    user_id: str
    book_id: str
    event_type: str                       # "page_exit" | "speed_drop" | "session"
    page_number: Optional[int]
    reading_speed_wpm: Optional[float]
    session_start: Optional[datetime]
    session_end: Optional[datetime]
    timestamp: datetime
```

### CachedRecommendation (Redis 저장 구조)

```python
@dataclass
class CachedRecommendation:
    user_id: str
    risk_level: str                       # "HIGH" | "LOW"
    strategy: str                         # "high_risk" | "low_risk" | "cold_start" | "fallback"
    books: list[RecommendedBook]
    reasons: dict[str, str]               # {book_id: "추천 사유 문구"}
    ab_group: str                         # "exaone" | "llama" (A/B 분석용)
    cached_at: datetime
    expires_at: datetime
```

### BatchReport

```python
@dataclass
class BatchReport:
    run_id: str
    batch_date: datetime
    started_at: datetime
    completed_at: datetime
    total_users: int
    processed_users: int
    failed_users: int
    elapsed_seconds: float
    sla_met: bool                         # 06:00 이전 완료 여부
    error_details: list[str]
```

### LLM 추론 로그 (Langfuse)

```python
@dataclass
class LLMInferenceLog:
    trace_id: str
    user_id: str
    book_id: str
    model_name: str                       # "exaone-3.5" | "llama-3.3"
    ab_group: str
    prompt: str
    generated_reason: str
    latency_ms: float
    is_fallback: bool                     # 규칙 기반 대체 여부
    timestamp: datetime
```

---

## Correctness Properties

*프로퍼티(Property)란 시스템의 모든 유효한 실행 상황에서 참이어야 하는 특성이나 동작을 말한다. 프로퍼티는 사람이 읽을 수 있는 명세와 기계가 검증할 수 있는 정확성 보장 사이의 다리 역할을 한다.*

Book-Flow는 이탈 위험 판정, 도서 추천, 문구 생성, A/B 라우팅, Fallback 처리 등 핵심 로직이 순수 함수 혹은 mock 가능한 구조로 설계되어 있어 속성 기반 테스트(PBT)가 적합하다. PBT 라이브러리로는 Python의 **Hypothesis**를 사용한다. 각 테스트는 최소 100회 이상 반복 실행한다.

---

### Property 1: 이탈 위험 등급 판정의 결정론적 정확성

*For any* 유저 프로필(구독 기간, 최근 30일 완독 수)에 대해, Risk_Classifier의 판정 결과는 반드시 요구사항 기준(구독 3~6개월 AND 완독 0건 → HIGH, 그 외 → LOW)과 일치해야 한다. 동일한 입력에 대해 항상 동일한 등급이 반환되어야 한다.

**Validates: Requirements 1.1, 1.2**

---

### Property 2: 데이터 조회 불가 시 안전 기본값 보장

*For any* 유저 이력 조회 실패 조건(DB 타임아웃, 빈 응답, 예외 등)에 대해, Risk_Classifier는 항상 LOW 위험 등급을 반환하고 오류 사유가 로깅되어야 한다. 어떤 종류의 오류도 HIGH 판정이나 예외 전파로 이어지지 않아야 한다.

**Validates: Requirements 1.4**

---

### Property 3: 독서 중간 신호 수집 라운드 트립

*For any* (user_id, book_id, page_number) 조합에 대해, Signal_Collector에 page_exit 신호를 수집한 후 get_signals로 조회하면 해당 신호가 항상 결과 목록에 포함되어 있어야 한다. 수집된 신호는 저장 후 손실 없이 조회 가능해야 한다.

**Validates: Requirements 2.1**

---

### Property 4: 읽기 속도 저하 판정의 경계값 정확성

*For any* 현재 읽기 속도(wpm)와 직전 10분 평균 읽기 속도(wpm) 조합에 대해, 속도 저하 판정 결과는 `(current_speed / avg_speed) < 0.5` 조건과 반드시 일치해야 한다. 경계값(정확히 50% 감소)과 미달값에서 판정이 뒤집히지 않아야 한다.

**Validates: Requirements 2.2**

---

### Property 5: HIGH 위험 유저 추천의 완독 가능성 불변 조건

*For any* HIGH 위험 유저(평균 읽기 속도, 다음 결제일 잔여 일수)에 대해, Recommendation_Engine이 반환하는 모든 추천 도서의 `total_pages`는 유저의 가용 독서 시간 기준 완독 가능한 분량(잔여 일수 × 일평균 독서 시간 × 속도 × 1.2 여유) 이내여야 한다. 완독 불가능한 분량의 도서가 추천 결과에 포함되어서는 안 된다.

**Validates: Requirements 3.1**

---

### Property 6: HIGH 위험 유저 추천 결과의 몰입도 지수 정렬 불변성

*For any* HIGH 위험 유저에 대한 추천 도서 목록에서, 결과 목록의 `engagement_score`는 내림차순으로 정렬되어 있어야 한다. 어떤 도서 풀 구성에서도 몰입도 높은 도서가 항상 앞 순위에 배치되어야 한다.

**Validates: Requirements 3.2**

---

### Property 7: LOW 위험 유저 추천의 선호 기반 연관성

*For any* LOW 위험 유저(선호 장르 목록, 선호 작가 목록)에 대해, Recommendation_Engine이 반환하는 추천 도서 목록의 모든 도서는 유저의 선호 장르 또는 선호 작가와 교집합이 있어야 한다. 선호와 무관한 도서만으로 구성된 추천 결과는 허용되지 않는다.

**Validates: Requirements 3.3**

---

### Property 8: 추천 실패 시 Fallback 위임 불변성

*For any* 추천 생성 실패 조건(빈 검색 결과, 검색 예외, 랭킹 오류 등)에 대해, Recommendation_Engine은 항상 Fallback_Handler에 처리를 위임해야 한다. 어떤 실패 시나리오에서도 빈 응답이나 예외가 유저에게 직접 전파되어서는 안 된다.

**Validates: Requirements 3.5**

---

### Property 9: 추천 사유 문구 생성의 비어 있지 않음 보장

*For any* 유저 프로필과 도서 메타데이터 조합에 대해, Reason_Generator는 항상 비어 있지 않은 문자열을 반환해야 한다. LLM 호출 성공 시에는 LLM 생성 문구를, 실패(예외, 타임아웃) 시에는 규칙 기반 대체 문구를 반환하되, 어떤 경우에도 빈 문자열 또는 None이 반환되어서는 안 된다.

**Validates: Requirements 4.1, 4.4, 4.5**

---

### Property 10: 유저 그룹 배정의 결정론적 일관성 및 비율 수렴

*For any* user_id에 대해, LLM_Router를 반복 호출하면 항상 동일한 LLM_Client 타입이 반환되어야 한다(결정론적 일관성). 또한, 임의의 ABTestConfig 비율 설정에서 대규모 user_id 집합(N ≥ 1000)의 실제 배정 분포는 설정된 비율에 통계적으로 수렴해야 한다(허용 오차 ±5%p).

**Validates: Requirements 5.1, 5.2, 5.3**

---

### Property 11: 콜드 스타트 전략 경계값 전환 정확성

*For any* 유저의 `read_books_total` 값에 대해, 해당 값이 3 미만이면 콜드 스타트 전략이, 3 이상이면 개인화 전략이 적용되어야 한다. 콜드 스타트 상태의 추천 결과는 항상 관심 장르 기반 도서 또는 플랫폼 인기 도서(관심 장르 없는 경우)만으로 구성되어야 한다.

**Validates: Requirements 6.1, 6.2, 6.3, 6.4**

---

### Property 12: 배치 결과 캐시 저장 라운드 트립

*For any* 유저 추천 결과(RecommendationResult)에 대해, Cache_Store에 저장 후 동일 user_id로 조회하면 저장된 결과와 동일한 내용이 반환되어야 한다. 배치 저장 과정에서 데이터 손실이나 변형이 발생해서는 안 된다.

**Validates: Requirements 7.2**

---

### Property 13: 배치 완료 리포트의 필수 필드 불변성

*For any* 배치 실행 결과(처리 유저 수, 오류 수, 소요 시간)에 대해, 생성된 BatchReport는 항상 `total_users`, `processed_users`, `failed_users`, `elapsed_seconds`, `sla_met` 필드를 포함해야 한다. 어떤 배치 실행 결과에서도 필수 필드가 누락된 리포트가 생성되어서는 안 된다.

**Validates: Requirements 7.4**

---

### Property 14: Fallback 계층 순서 불변성 및 비어 있지 않음 보장

*For any* 캐시 미스 또는 장애 시나리오에 대해, Fallback_Handler는 반드시 계층 순서(1순위: 전날 캐시 → 2순위: 표준 인기 도서 목록)를 따라야 한다. 전날 캐시가 존재하는 경우 표준 목록이 먼저 반환되어서는 안 되며, 어떤 시나리오에서도 빈 응답이나 예외가 반환되어서는 안 된다. 표준 목록 반환 시에는 항상 모니터링 로그가 기록되어야 한다.

**Validates: Requirements 8.1, 8.2, 8.3, 8.4**

---

### Property 15: LLM 추론 로그의 필수 필드 완전성

*For any* LLM 추론 요청(user_id, book_id, 선택된 모델)에 대해, Langfuse에 기록되는 로그는 항상 `model_name`, `ab_group`, `generated_reason`, `latency_ms` 4개 필드를 모두 포함해야 한다. 어떤 추론 요청에서도 필수 로그 필드가 누락되어서는 안 된다.

**Validates: Requirements 10.1**

---

### Property 16: 이상 상황 알림 발송 불변성

*For any* 이상 상황 유형(배치 처리 실패, Fallback 활성화, P99 레이턴시 10ms 초과)에 대해, 모니터링 시스템은 항상 알림 발송을 트리거해야 한다. 어떤 이상 상황도 알림 없이 묵과되어서는 안 된다.

**Validates: Requirements 10.3**

---

### Property 17: A/B 배정 정보의 분석 저장소 기록 불변성

*For any* 유저 추천 서빙 요청에 대해, 처리 완료 후 분석 저장소에는 해당 유저의 `user_id`와 `ab_group` 필드가 포함된 레코드가 항상 기록되어야 한다. A/B 추적 레코드가 누락된 서빙은 허용되지 않는다.

**Validates: Requirements 10.4**

---

## Elasticsearch Index Design

### 인덱스 구성 개요

Book-Flow는 두 가지 ES 인덱스를 운영한다. `books` 인덱스는 도서 메타데이터와 벡터 임베딩을 저장하고, `book_chunks` 인덱스는 RAG용 도서 컨텍스트 청크를 저장한다.

### books 인덱스 매핑

```json
{
  "mappings": {
    "properties": {
      "book_id":                  { "type": "keyword" },
      "title":                    { "type": "text", "analyzer": "korean" },
      "author":                   { "type": "keyword" },
      "genre":                    { "type": "keyword" },
      "subgenre":                 { "type": "keyword" },
      "description":              { "type": "text", "analyzer": "korean" },
      "tags":                     { "type": "keyword" },
      "total_pages":              { "type": "integer" },
      "word_count":               { "type": "integer" },
      "difficulty_level":         { "type": "integer" },
      "engagement_score":         { "type": "float" },
      "platform_completion_rate": { "type": "float" },
      "published_at":             { "type": "date" },
      "embedding_vector": {
        "type": "dense_vector",
        "dims": 1024,
        "index": true,
        "similarity": "cosine"
      }
    }
  },
  "settings": {
    "number_of_shards": 3,
    "number_of_replicas": 1,
    "analysis": {
      "analyzer": {
        "korean": {
          "type": "custom",
          "tokenizer": "nori_tokenizer",
          "filter": ["nori_part_of_speech", "lowercase"]
        }
      }
    }
  }
}
```

### book_chunks 인덱스 매핑 (RAG용)

도서 설명, 독자 리뷰 요약, 감성 태그 등을 청크 단위로 저장한다.

```json
{
  "mappings": {
    "properties": {
      "chunk_id":       { "type": "keyword" },
      "book_id":        { "type": "keyword" },
      "chunk_type":     { "type": "keyword" },
      "chunk_text":     { "type": "text", "analyzer": "korean" },
      "chunk_index":    { "type": "integer" },
      "chunk_embedding": {
        "type": "dense_vector",
        "dims": 1024,
        "index": true,
        "similarity": "cosine"
      }
    }
  }
}
```

**청크 타입 정의**

| chunk_type | 설명 | 최대 토큰 |
|---|---|---|
| `description` | 출판사 제공 도서 소개 | 256 |
| `review_summary` | 독자 리뷰 요약 (상위 3건) | 256 |
| `mood_tags` | 감성/분위기 태그 문장화 | 128 |
| `reading_pattern` | 플랫폼 완독 패턴 요약 | 128 |

### 하이브리드 검색 쿼리 구조

BM25 점수(40%)와 벡터 유사도(60%)를 RRF(Reciprocal Rank Fusion)로 결합한다.

```python
def build_hybrid_search_query(query: BookSearchQuery) -> dict:
    knn = {
        "field": "embedding_vector",
        "query_vector": query.vector_embedding,
        "k": query.top_k * 3,    # 리랭킹 여유를 위해 3배 후보 확보
        "num_candidates": 150,
        "boost": 0.6
    }
    bm25 = {
        "bool": {
            "must": [{"match": {"description": query.text_query}}] if query.text_query else [{"match_all": {}}],
            "filter": _build_filters(query),
            "boost": 0.4
        }
    }
    return {
        "knn": knn,
        "query": bm25,
        "rank": {"rrf": {"window_size": 100, "rank_constant": 60}},
        "size": query.top_k * 3
    }

def _build_filters(query: BookSearchQuery) -> list:
    filters = []
    if query.genre_filter:
        filters.append({"terms": {"genre": query.genre_filter}})
    if query.max_reading_hours:
        max_pages = query.max_reading_hours * 60 * AVG_READING_SPEED_WPM / WORDS_PER_PAGE
        filters.append({"range": {"total_pages": {"lte": int(max_pages * 1.2)}}})
    if query.engagement_score_min:
        filters.append({"range": {"engagement_score": {"gte": query.engagement_score_min}}})
    return filters
```

---

## Embedding Pipeline

### 임베딩 생성 전략

Book-Flow는 **도서 임베딩**과 **유저 프로파일 임베딩** 두 가지를 운영한다.

```
도서 임베딩: 사전 배치 (신규 도서 등록 시 + 주 1회 전체 갱신)
유저 프로파일 임베딩: 새벽 배치 내 동적 생성 (유저별 독서 이력 기반)
```

### 임베딩 모델 선택 기준

| 모델 | 용도 | 임베딩 차원 | 비고 |
|---|---|---|---|
| bge-m3 | 도서 설명, 청크 임베딩 | 1024 | 다국어, 한국어 강점 |
| KoSimCSE | 유저 독서 이력 문장 임베딩 | 768 | 한국어 문장 유사도 특화 |

### 도서 임베딩 생성 파이프라인

```python
class BookEmbeddingPipeline:
    def __init__(self, embedding_server_url: str):
        self._endpoint = embedding_server_url  # bge-m3 자체 서빙 인스턴스

    def embed_book(self, book: BookMetadata) -> list[float]:
        """도서 설명 + 태그를 결합한 단일 임베딩 생성"""
        text = f"{book.title} {book.author} {' '.join(book.genre)} {book.description}"
        return self._call_embedding_server(text[:512])   # 최대 512 토큰

    def embed_book_chunks(self, book: BookMetadata) -> list[tuple[str, list[float]]]:
        """RAG용 청크별 임베딩 생성 (chunk_type, embedding) 튜플 목록"""
        chunks = self._split_into_chunks(book)
        return [(chunk_type, self._call_embedding_server(text)) for chunk_type, text in chunks]

    def _call_embedding_server(self, text: str) -> list[float]:
        response = httpx.post(f"{self._endpoint}/embed", json={"text": text}, timeout=5.0)
        response.raise_for_status()
        return response.json()["embedding"]
```

### 유저 프로파일 임베딩 생성

배치 시간에 유저의 최근 독서 이력을 자연어 문장으로 변환한 후 임베딩한다. 이 임베딩이 벡터 검색의 쿼리 벡터로 사용된다.

```python
def build_user_query_text(profile: UserProfile) -> str:
    """유저 독서 이력을 자연어 쿼리 문장으로 변환"""
    parts = []
    if profile.preferred_genres:
        parts.append(f"{' '.join(profile.preferred_genres)} 장르")
    if profile.preferred_authors:
        parts.append(f"{' '.join(profile.preferred_authors[:3])} 작가")
    if profile.recent_books_read:
        # 최근 읽은 책 제목 조회 후 포함
        parts.append("최근 읽은 책과 비슷한 분위기")
    if profile.peak_reading_hours:
        session_type = "출퇴근 시간대" if any(h in [7,8,9,18,19,20] for h in profile.peak_reading_hours) else "주말 독서"
        parts.append(session_type)
    return " ".join(parts) or "인기 도서 추천"
```

### 임베딩 갱신 주기

| 대상 | 갱신 주기 | 트리거 |
|---|---|---|
| 신규 도서 임베딩 | 등록 즉시 | 도서 등록 이벤트 |
| 전체 도서 임베딩 재생성 | 주 1회 (일요일 새벽) | Airflow 별도 DAG |
| 유저 프로파일 임베딩 | 매일 새벽 배치 | book_flow_daily_batch DAG |
| RAG 청크 임베딩 | 도서 등록/수정 시 | 도서 관리 이벤트 |

---

## RAG Strategy

### 개요

Reason_Generator가 개인화 추천 사유 문구를 생성할 때, LLM에 유저 프로파일과 도서 메타데이터만 넘기는 것이 아니라 **도서 관련 컨텍스트 청크를 ES에서 검색해서 프롬프트에 주입**한다. 이를 통해 "출퇴근 시간에 주로 읽으시는 패턴에 맞게, 180쪽 분량으로 이번 주 안에 완독하기 딱 좋아요"와 같은 구체적이고 신뢰도 높은 추천 문구를 생성한다.

### RAG 파이프라인 흐름

```
[Retrieval]
  유저 프로파일 임베딩 생성 (KoSimCSE)
    → book_chunks 인덱스 kNN 검색 (top_k=5 청크)
    → 관련 청크 텍스트 추출

[Augmentation]
  유저 독서 패턴 요약 + 검색된 청크 + 도서 메타데이터
    → 프롬프트 컨텍스트 구성 (토큰 예산: 최대 512 tokens)

[Generation]
  LLM_Router → ExaoneClient / LlamaKoreanClient
    → 한 문장 추천 사유 생성
    → Langfuse 트레이스 기록
```

### RAG 컨텍스트 구성

```python
class RAGContextBuilder:
    def __init__(self, search_engine: SearchEngine):
        self._search = search_engine

    def build_context(self, profile: UserProfile, book: BookMetadata) -> str:
        """
        프롬프트에 주입할 컨텍스트 문자열 구성.
        총 토큰 예산: 512 tokens 이내
        """
        # 1. 관련 청크 검색 (book_chunks 인덱스)
        chunks = self._search.retrieve_chunks(
            book_id=book.book_id,
            query_embedding=build_user_embedding(profile),
            top_k=3
        )

        # 2. 유저 독서 패턴 요약 (최대 100 tokens)
        user_summary = self._build_user_summary(profile)

        # 3. 도서 핵심 정보 (최대 150 tokens)
        book_summary = (
            f"제목: {book.title}, 저자: {book.author}, 장르: {'/'.join(book.genre)}, "
            f"분량: {book.total_pages}쪽, 완독률: {book.platform_completion_rate:.0%}, "
            f"몰입도: {book.engagement_score:.1f}/10"
        )

        # 4. 검색된 청크 (최대 250 tokens, 초과 시 truncation)
        chunk_text = "\n".join(c.chunk_text for c in chunks[:3])[:1000]

        return f"[독자 정보]\n{user_summary}\n\n[도서 정보]\n{book_summary}\n\n[도서 컨텍스트]\n{chunk_text}"

    def _build_user_summary(self, profile: UserProfile) -> str:
        hours_label = "출퇴근 시간대" if any(h in [7,8,9,18,19,20] for h in profile.peak_reading_hours) else "주말"
        return (
            f"구독 {profile.subscription_months}개월차, "
            f"최근 30일 완독 {profile.completed_books_last_30d}권, "
            f"주로 {hours_label} 독서, "
            f"잔여 결제일 {profile.next_billing_days}일, "
            f"평균 읽기 속도 {profile.avg_reading_speed_wpm:.0f} wpm"
        )
```

### LLM 프롬프트 구조

```python
PROMPT_TEMPLATE = {
    "system": (
        "당신은 독서 플랫폼의 개인화 추천 카피라이터입니다. "
        "독자의 현재 상황과 도서 특징을 결합하여 "
        "왜 지금 이 책을 읽어야 하는지 한 문장으로 설명하세요. "
        "구체적인 수치(분량, 기간)를 포함하면 더 좋습니다."
    ),
    "user": "{rag_context}\n\n위 정보를 바탕으로 이 책의 추천 이유를 한 문장으로 작성하세요."
}
```

### 토큰 예산 관리

| 구성 요소 | 최대 토큰 | 초과 시 처리 |
|---|---|---|
| System prompt | 80 | 고정 |
| 유저 정보 요약 | 100 | 필드 순서로 truncation |
| 도서 핵심 정보 | 150 | 선택 필드 제거 |
| RAG 청크 | 250 | 청크 수 감소 (3→2→1) |
| 출력 (추천 문구) | 60 | max_tokens 제한 |
| **총합** | **640** | — |

---

## Reranking Strategy

### 2단계 검색-리랭킹 파이프라인

ES 하이브리드 검색은 넓은 후보 풀(Recall)을 확보하는 데 최적화되어 있지만, 최종 추천 순서는 유저의 이탈 위험 등급과 독서 패턴을 반영한 정밀 리랭킹으로 결정한다.

```
[1단계 Recall — ES 하이브리드 검색]
  BM25 + kNN 벡터 검색 → 상위 50권 후보 확보
  (RRF 결합, 필터: 장르, 분량 제한 적용)

[2단계 Reranking — 스코어링 함수]
  후보 50권 × 리랭킹 스코어 계산
  → 위험 등급별 가중치 적용
  → 상위 20권 선별

[3단계 Diversity — MMR 다양성 보정]
  동일 장르 최대 3권, 동일 작가 최대 2권 제한
  → 최종 10권 확정
```

### 리랭킹 스코어링 함수

```python
@dataclass
class RerankingWeights:
    """위험 등급별 가중치 설정 (설정 파일에서 로드)"""
    completion_feasibility: float   # 완독 가능성 점수 가중치
    engagement:             float   # 몰입도 지수 가중치
    genre_match:            float   # 선호 장르 매칭 점수 가중치
    author_match:           float   # 선호 작가 매칭 가중치
    recency_penalty:        float   # 최근 읽은 책과 유사도 패널티 가중치

HIGH_RISK_WEIGHTS = RerankingWeights(
    completion_feasibility=0.40,   # 완독 가능성을 최우선
    engagement=0.35,
    genre_match=0.15,
    author_match=0.05,
    recency_penalty=0.05
)

LOW_RISK_WEIGHTS = RerankingWeights(
    completion_feasibility=0.10,   # 완독 가능성은 덜 중요
    engagement=0.25,
    genre_match=0.35,              # 취향 적합도 최우선
    author_match=0.25,
    recency_penalty=0.05
)

def rerank_score(book: BookMetadata, profile: UserProfile, weights: RerankingWeights) -> float:
    """
    [0, 1] 범위의 리랭킹 점수 계산
    """
    # 1. 완독 가능성: 잔여 일수 내 완독 가능한 분량이면 1.0, 초과하면 감점
    readable_pages = (profile.avg_reading_speed_wpm / WORDS_PER_PAGE
                      * AVG_DAILY_SESSION_MIN * profile.next_billing_days)
    feasibility = min(1.0, readable_pages / book.total_pages) if book.total_pages > 0 else 0.0

    # 2. 몰입도 (0~10 → 0~1 정규화)
    engagement = book.engagement_score / 10.0

    # 3. 장르 매칭 (선호 장르에 포함 여부)
    genre_match = 1.0 if any(g in profile.preferred_genres for g in book.genre) else 0.0

    # 4. 작가 매칭
    author_match = 1.0 if book.author in profile.preferred_authors else 0.0

    # 5. 최근 읽은 책과 유사도 패널티 (중복 장르 회피)
    recency_penalty = 1.0 if book.book_id not in profile.recent_books_read else 0.2

    return (
        weights.completion_feasibility * feasibility
        + weights.engagement * engagement
        + weights.genre_match * genre_match
        + weights.author_match * author_match
        + weights.recency_penalty * recency_penalty
    )
```

### MMR 다양성 보정 (Maximal Marginal Relevance)

리랭킹 상위 20권에서 동일 장르/작가 중복을 제한하여 최종 10권을 선정한다.

```python
def apply_diversity_filter(
    candidates: list[tuple[BookMetadata, float]],  # (book, rerank_score) 정렬된 목록
    max_per_genre: int = 3,
    max_per_author: int = 2,
    top_k: int = 10
) -> list[BookMetadata]:
    """
    MMR 방식: 점수 높은 순서대로 선택하되 장르/작가 제약 적용
    """
    selected = []
    genre_count: dict[str, int] = {}
    author_count: dict[str, int] = {}

    for book, score in candidates:
        if len(selected) >= top_k:
            break
        book_genres = book.genre if isinstance(book.genre, list) else [book.genre]
        genre_ok = all(genre_count.get(g, 0) < max_per_genre for g in book_genres)
        author_ok = author_count.get(book.author, 0) < max_per_author
        if genre_ok and author_ok:
            selected.append(book)
            for g in book_genres:
                genre_count[g] = genre_count.get(g, 0) + 1
            author_count[book.author] = author_count.get(book.author, 0) + 1

    return selected
```

### Recommendation_Engine 업데이트 흐름

```python
class RecommendationEngine:
    def recommend(self, user_id: str, risk_assessment: RiskAssessment) -> RecommendationResult:
        profile = self._load_profile(user_id)

        # 1단계: ES 하이브리드 검색 (50권 후보)
        query = self._build_search_query(profile, risk_assessment, top_k=50)
        candidates = self._search_engine.hybrid_search(query)

        # 2단계: 리랭킹 스코어 계산
        weights = HIGH_RISK_WEIGHTS if risk_assessment.risk_level == RiskLevel.HIGH else LOW_RISK_WEIGHTS
        scored = [(book, rerank_score(book, profile, weights)) for book in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        top20 = scored[:20]

        # 3단계: 다양성 보정 (MMR)
        final_books = apply_diversity_filter(top20, top_k=10)

        return RecommendationResult(
            user_id=user_id,
            risk_level=risk_assessment.risk_level,
            strategy=self._resolve_strategy(profile, risk_assessment),
            books=self._to_recommended_books(final_books),
            generated_at=datetime.utcnow()
        )
```

---

## LangGraph Orchestration

### 역할

Book-Flow 배치 파이프라인 내 추천 생성 단계(`recommend_*`, `generate_reasons`)는 유저별 상태(위험 등급, 콜드 스타트 여부, Fallback 여부)에 따라 복잡한 분기 처리가 필요하다. LangGraph는 이 분기 로직을 **명시적인 상태 다이어그램**으로 표현하여 Airflow 태스크 내부에서 실행된다.

### 상태 스키마

```python
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END

class RecommendationState(TypedDict):
    user_id: str
    risk_level: str                      # "HIGH" | "LOW" | None
    is_cold_start: bool
    profile_loaded: bool
    candidates: list                     # ES 검색 결과
    reranked: list                       # 리랭킹 완료 결과
    reasons: dict                        # {book_id: reason_text}
    use_fallback: bool                   # Fallback 경로 활성화 여부
    error: Optional[str]
```

### LangGraph 상태 다이어그램

```mermaid
stateDiagram-v2
    [*] --> load_profile
    load_profile --> check_cold_start: 프로파일 로드 성공
    load_profile --> fallback_route: 프로파일 로드 실패

    check_cold_start --> cold_start_recommend: is_cold_start = True
    check_cold_start --> classify_risk: is_cold_start = False

    classify_risk --> high_risk_recommend: risk_level = HIGH
    classify_risk --> low_risk_recommend: risk_level = LOW

    high_risk_recommend --> rerank: 후보 확보 성공
    low_risk_recommend --> rerank: 후보 확보 성공
    cold_start_recommend --> rerank: 후보 확보 성공

    high_risk_recommend --> fallback_route: 후보 없음
    low_risk_recommend --> fallback_route: 후보 없음

    rerank --> generate_reasons
    generate_reasons --> cache_result
    fallback_route --> cache_result

    cache_result --> [*]
```

### LangGraph 노드 구현

```python
def build_recommendation_graph() -> StateGraph:
    graph = StateGraph(RecommendationState)

    # 노드 등록
    graph.add_node("load_profile",          node_load_profile)
    graph.add_node("check_cold_start",      node_check_cold_start)
    graph.add_node("classify_risk",         node_classify_risk)
    graph.add_node("high_risk_recommend",   node_high_risk_recommend)
    graph.add_node("low_risk_recommend",    node_low_risk_recommend)
    graph.add_node("cold_start_recommend",  node_cold_start_recommend)
    graph.add_node("rerank",                node_rerank)
    graph.add_node("generate_reasons",      node_generate_reasons)
    graph.add_node("fallback_route",        node_fallback_route)
    graph.add_node("cache_result",          node_cache_result)

    # 진입점
    graph.set_entry_point("load_profile")

    # 엣지 정의
    graph.add_conditional_edges(
        "load_profile",
        lambda s: "check_cold_start" if not s.get("error") else "fallback_route"
    )
    graph.add_conditional_edges(
        "check_cold_start",
        lambda s: "cold_start_recommend" if s["is_cold_start"] else "classify_risk"
    )
    graph.add_conditional_edges(
        "classify_risk",
        lambda s: "high_risk_recommend" if s["risk_level"] == "HIGH" else "low_risk_recommend"
    )
    graph.add_conditional_edges(
        "high_risk_recommend",
        lambda s: "rerank" if s["candidates"] else "fallback_route"
    )
    graph.add_conditional_edges(
        "low_risk_recommend",
        lambda s: "rerank" if s["candidates"] else "fallback_route"
    )
    graph.add_edge("cold_start_recommend",  "rerank")
    graph.add_edge("rerank",                "generate_reasons")
    graph.add_edge("generate_reasons",      "cache_result")
    graph.add_edge("fallback_route",        "cache_result")
    graph.add_edge("cache_result",          END)

    return graph.compile()
```

### Airflow 태스크와의 연계

LangGraph 그래프는 Airflow의 `generate_reasons` 태스크 내에서 유저별로 병렬 실행된다.

```python
# Airflow DAG task
def run_recommendation_graph(user_ids: list[str]) -> BatchReport:
    graph = build_recommendation_graph()
    results = []
    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = {
            executor.submit(graph.invoke, {"user_id": uid, "is_cold_start": False, "use_fallback": False}): uid
            for uid in user_ids
        }
        for future in as_completed(futures):
            results.append(future.result())
    return compile_batch_report(results)
```

---

## User Scenarios

실제 서비스에서 Book-Flow가 어떻게 동작하는지 두 가지 대표 시나리오로 설명한다.

### 시나리오 1: 독서 슬럼프 직장인 — HIGH 위험 유저 방어

**유저 프로파일**: 구독 4개월차 직장인. 최근 30일간 앱을 3번 열었지만 책을 한 권도 완독하지 못함. 마지막으로 읽던 책은 30페이지에서 멈춤.

```
[현재 상황]
- 구독 기간: 4개월 → HIGH 위험 구간
- 최근 30일 완독: 0건 → HIGH 위험 판정
- 평균 독서 시간: 출퇴근 시간대 (08:00, 19:00) 각 15분
- 다음 결제일: 12일 후
- 평균 읽기 속도: 분당 1.2페이지

[Book-Flow 동작]
1. 배치에서 HIGH 위험 판정
2. 완독 가능 분량 계산: 1.2 × 15 × 12 = 216페이지 이내
3. 메인 화면: 200쪽 이하 + 몰입도 높은 에세이/단편 위주로 교체
4. 추천 카드 문구: "출퇴근 15분씩이면 12일 안에 완독할 수 있어요 📖"

[기대 효과]
완독 1건 → Day 30 Retention +19%p 선행 지표 충족
```

### 시나리오 2: 신규 가입 유저 — 콜드 스타트 → 개인화 전환

**유저 프로파일**: 가입 2주차. 가입 시 "자기계발, 경제경영" 선택. 현재 완독 1권, 50% 이상 열람 1권.

```
[현재 상황]
- 유효 독서 도서: 2권 (< 3권 → 콜드 스타트)
- 관심 장르: 자기계발, 경제경영

[Book-Flow 동작]
1. 콜드 스타트 전략: 관심 장르 내 완독률 상위 입문 도서 추천
2. 3번째 도서를 50% 이상 읽는 순간 개인화 전략으로 자동 전환
3. 이후 메인 화면: 실제 독서 이력 기반 개인화 추천으로 교체

[전환 트리거]
Signal_Collector가 50% 페이지 달성 감지 → 다음 배치에서 전략 전환
```

---

## Success Metrics & A/B Test Design

### 추천 전환 퍼널 — 비즈니스 가설 검증 구조

Book-Flow의 핵심 가설은 **"짧은 책 추천 → 완독 → 구독 유지"** 인과 관계가 성립한다는 것이다. 하지만 이 인과 관계는 검증 전까지는 가설에 불과하다. 실제 데이터를 보면 퍼널 어딘가에서 끊길 수 있다.

```
[추천 전환 퍼널]

노출 (메인 화면에 추천 카드 노출)
  ↓ 이탈 원인: 추천 자체를 보지 않음 (앱을 열지 않음)
클릭 (추천 카드 탭)
  ↓ 이탈 원인: 추천 문구가 흥미를 끌지 못함 / 책 자체가 안 맞음
독서 시작 (10% 이상 읽기 시작)
  ↓ 이탈 원인: 분량 계산이 틀려서 생각보다 길었음 / 내용이 기대와 다름
완독 (100% 또는 90% 이상)
  ↓ 이탈 원인: 완독했는데 만족도가 낮음 / 다음 책 추천이 없음
구독 유지 (다음 결제일 통과)
```

**퍼널 단계별 진단 지표**

| 퍼널 단계 | 측정 지표 | 이탈 시 의심 원인 | 대응 방향 |
|---|---|---|---|
| 노출 → 클릭 | CTR (보조) | 추천 문구가 개인화 안 됨 / 표지가 안 끌림 | 추천 사유 문구 품질 개선 |
| 클릭 → 독서 시작 | 클릭 후 독서 시작율 | 책 내용이 기대와 다름 | 장르/분위기 매칭 정확도 개선 |
| 독서 시작 → 완독 | 완독 전환율 | 분량 계산 오류 / 집중력 문제 | 읽기 속도 추정 정밀도 개선 |
| 완독 → 구독 유지 | Day 30 Retention | 완독 만족도 낮음 / 추천 연속성 없음 | 완독 후 다음 책 추천 연속성 강화 |

> **핵심 질문**: 추천 시스템이 실제로 퍼널 어느 단계에 기여하는가? 단계별 이탈률을 측정해야 "어디를 고치면 Retention이 오르는가"를 데이터로 알 수 있다.

### 핵심 성과 지표

| 지표 | 목표 | 측정 방법 | 측정 주기 |
|---|---|---|---|
| Day 30 Retention | 기존 대비 +12%p | 코호트 분석 (가입월 기준) | 월 1회 |
| HIGH 위험 유저 완독 전환율 | 31% → 63% | HIGH 판정 유저 중 30일 내 완독 1건 이상 비율 | 주 1회 |
| 클릭 후 독서 시작율 | 기준선 측정 후 설정 | 추천 클릭 → 10% 이상 독서 시작 비율 | 일 1회 |
| 추천 클릭률 (CTR) | 보조 지표 (상승이 목적 아님) | 메인 화면 추천 카드 클릭 수 / 노출 수 | 일 1회 |
| Fallback 노출율 | < 5% | Fallback 응답 수 / 전체 서빙 수 | 실시간 |
| 서빙 레이턴시 P99 | < 10ms | Prometheus 히스토그램 | 실시간 |

> **CTR과 Retention의 관계**: CTR이 높아도 완독으로 이어지지 않으면 의미 없다. Book-Flow의 성공 기준은 CTR이 아닌 완독 전환율과 Day 30 Retention이다.

### 단계별 검증 계획 (Phase-by-Phase)

Book-Flow를 한 번에 풀스택으로 검증하는 것보다, 가설을 단계적으로 검증하는 것이 리스크를 낮춘다.

```
Phase 1 — 기준선 검증 (2주)
  목표: "짧은 책 추천"만으로 완독 전환율이 오르는가?
  방법: LLM 없이 규칙 기반(분량 필터 + 몰입도 정렬)만으로 HIGH 유저에게 추천
  성공 기준: 완독 전환율 기존 31% 대비 통계적 유의미한 상승 확인

Phase 2 — LLM 문구 기여도 측정 (30일)
  목표: LLM 추천 사유 문구가 클릭율과 독서 시작율에 기여하는가?
  방법: Phase 1 결과 위에 LLM 문구 A/B 테스트 추가
  성공 기준: 문구 있는 그룹의 클릭 후 독서 시작율 > 없는 그룹

Phase 3 — Day 30 Retention 측정 (30일 이상)
  목표: 완독 경험이 실제로 구독 Retention에 기여하는가?
  방법: Phase 1+2 통합 운영 후 코호트 분석
  성공 기준: Day 30 Retention +12%p 달성
```

### A/B 테스트 설계 (LLM 모델 비교)

```
실험 목적: ExaoneClient(경량 한국어) vs LlamaKoreanClient(고성능 추론)
           — 어떤 모델의 추천 문구가 더 높은 완독 전환율을 만드는가

실험군 배정: user_id 해시 기반 50:50 (LLM_Router)
측정 기간: 최소 30일 (Day 30 Retention 측정 주기)
판정 기준:
  - 유의 수준: p-value < 0.05
  - 최소 효과 크기: Day 30 Retention +3%p 이상
  - 보조 지표: HIGH 위험 유저 완독 전환율

승자 모델 적용:
  - 유의미한 차이 확인 시 → LLM_Router 비율 조정 (80:20 → 100:0)
  - 차이 없을 시 → 비용 효율 기준으로 경량 모델(Exaone) 유지
```

---

## Service Constraints

실제 서비스화 시 고려해야 할 제약 사항을 정리한다.

### 개인정보 및 데이터 수집

- **수집 동의**: 페이지 이탈 지점, 읽기 속도 등 행동 데이터는 개인정보에 해당할 수 있으므로 명시적 동의 UI 필요
- **데이터 보존 기간**: 독서 행동 신호는 90일 보존 후 삭제. 추천 결과 캐시는 TTL로 자동 만료
- **동의 철회 시**: 행동 데이터 즉시 삭제, 이후 콜드 스타트 전략으로 전환

### 데이터 품질

- **읽기 속도 노이즈**: 앱 백그라운드 진입, 화면 잠금 등으로 비정상적인 세션 데이터 발생 가능. 10초 미만 세션 제외, 분당 0.1~100 페이지 범위 밖 값 이상치 처리
- **독서 이력 공백**: 구독 후 오랫동안 앱을 열지 않은 유저는 신호 데이터가 없음. 콜드 스타트 전략으로 처리
- **도서 메타데이터 품질**: 완독률, 몰입도 지수는 충분한 독자 수(최소 100명)가 확보된 도서에만 신뢰할 수 있음. 신간/희귀 도서는 플랫폼 평균값으로 대체

### 밀리의서재 특유 데이터 활용

밀리의서재가 보유한 데이터를 Book-Flow에 적극 활용할 수 있는 방안:

| 데이터 | 현재 활용 | 확장 활용 방안 |
|---|---|---|
| 플랫폼 완독률 | ✅ 몰입도 지수 계산에 사용 | 시간대별 완독률 분석으로 "아침 독서에 잘 맞는 책" 세분화 |
| 큐레이터 추천 목록 | ❌ 미활용 | 콜드 스타트 도서 풀에 편집자 큐레이션 가중치 부여 |
| 오디오북 청취 완료율 | ❌ 미활용 | 텍스트 완독률 보완 지표로 활용 (청취 완료 = 콘텐츠 소비 완료) |
| 도서 상세 페이지 체류 시간 | ❌ 미활용 | 추천 도서 클릭 후 구매/읽기 시작 전환율 측정 보완 |
| 검색 쿼리 로그 | ❌ 미활용 | 유저 관심사 임베딩 보완 (검색어 → 선호 주제 추출) |

### 운영 비용

- **GPU 비용**: vLLM 서버 2대(EXAONE + Llama) 상시 운영이 주요 비용. 배치 전용이므로 새벽 시간대만 스케일업하는 방식으로 비용 절감 가능
- **배치 처리 비용**: 전체 구독자 대상 LLM 추론이 가장 큰 비용 항목. 규칙 기반 대체 문구 비율을 높이면 비용 절감 가능하나 품질 저하 트레이드오프 존재
- **Redis 메모리**: 유저당 추천 결과 평균 2~3KB × 구독자 수. 100만 구독자 기준 약 3GB → 비용 부담 낮음

---

## Error Handling

### 오류 계층 및 처리 전략

Book-Flow는 배치 경로와 서빙 경로에서 발생하는 오류를 각각 독립적으로 처리한다. 서빙 오류가 배치 오류로 전파되거나, 배치 오류가 서빙 중단으로 이어지지 않도록 계층을 분리한다.

#### 컴포넌트별 오류 처리

| 컴포넌트 | 오류 상황 | 처리 방법 |
|---|---|---|
| Signal_Collector | 저장소 연결 오류 | 수집 실패 로깅 후 다음 사이클 재시도 |
| Signal_Collector | 잘못된 신호 데이터(음수 페이지 등) | 유효성 검사 후 거부, 오류 로깅 |
| Risk_Classifier | 독서 이력 DB 조회 실패 | LOW로 기본 분류, fallback_reason 기록 |
| Risk_Classifier | 예외 발생 | 예외 전파 없이 RiskAssessment(LOW) 반환 |
| Recommendation_Engine | Search_Engine 연결 실패 | Fallback_Handler 위임 |
| Recommendation_Engine | 빈 검색 결과 | Fallback_Handler 위임 |
| Reason_Generator | LLM 타임아웃 (3초) | 규칙 기반 대체 문구 반환 |
| Reason_Generator | LLM 서버 오류 | 규칙 기반 대체 문구 반환 |
| Cache_Store (서빙 시) | Redis 연결 실패 | Fallback_Handler 즉시 활성화 |
| Cache_Store (배치 시) | 쓰기 실패 | 배치 오류 기록, 기존 캐시 유지 |
| Batch_Processor | 개별 유저 처리 실패 | 해당 유저 건너뜀, 다음 유저 계속 처리 |
| Batch_Processor | SLA 초과 | Grafana 알람, 5분 이내 알림, Fallback 활성화 |

**설계 원칙**: Risk_Classifier는 절대 예외를 던지지 않는다. 불확실한 상황에서는 항상 안전한 기본값(LOW)으로 분류한다.

#### Fallback_Handler 계층 흐름

```
Layer 1: rec:{user_id}:current 조회
  ↓ 실패 (캐시 미스, TTL 만료, Redis 오류)
Layer 2: rec:{user_id}:prev 조회 (전날 캐시)
  ↓ 실패 (전날 캐시 없음)
Layer 3: global:popular_recs 반환 + 모니터링 로그 기록
  → 응답 보장 시간: 200ms 이내
```

**Layer 3 장애 대비**: 인기 도서 100건을 인메모리 LRU 캐시에도 보관하여 Redis 전체 장애 시에도 반환 가능.

#### LLM 타임아웃 처리 코드

```python
try:
    reason = llm_client.generate_recommendation_reason(user_profile, book_metadata)
    # 타임아웃: ExaoneClient 3초, LlamaKoreanClient 5초
except (httpx.TimeoutException, httpx.HTTPError, Exception) as e:
    reason = self._fallback_reason(user_profile, book)
    log_llm_fallback(user_id, book.book_id, type(e).__name__)
```

#### 오류 클래스 정의

```python
class BookFlowError(Exception):
    pass

class RiskClassificationError(BookFlowError):
    """이탈 위험 판정 실패. 항상 LOW 기본값으로 복구됨."""
    pass

class RecommendationError(BookFlowError):
    """추천 생성 실패. Fallback_Handler로 위임."""
    pass

class LLMClientError(BookFlowError):
    """LLM 호출 실패. 규칙 기반 문구로 복구."""
    pass

class CacheStoreError(BookFlowError):
    """Redis 캐시 오류. Fallback 계층 활성화."""
    pass

class BatchProcessorError(BookFlowError):
    """배치 처리 오류. SLA 초과 시 알림 발송."""
    pass
```

---

## Testing Strategy

### 이중 테스트 접근법

Book-Flow의 테스트는 **단위/예제 기반 테스트**와 **속성 기반 테스트(PBT)**를 병행한다.

- **단위 테스트**: 구체적인 예제, 경계값, 통합 지점 검증
- **속성 기반 테스트**: 보편적 불변 조건을 광범위한 입력으로 검증
- 두 방식은 상호 보완적이며 함께 사용해야 포괄적인 커버리지가 달성된다

### PBT 라이브러리 및 설정

```python
# 사용 라이브러리: Hypothesis (Python)
# pip install hypothesis

from hypothesis import given, settings
from hypothesis import strategies as st

# 기본 설정: 최소 100회 반복
@settings(max_examples=100)
@given(...)
def test_property_N(...):
    ...

# 태그 형식 (모든 PBT에 주석으로 명시)
# Feature: book-flow, Property N: {property_text}
```

### 속성 기반 테스트 예시

```python
# Feature: book-flow, Property 1: 이탈 위험 등급 판정의 결정론적 정확성
@settings(max_examples=500)
@given(
    subscription_months=st.integers(min_value=1, max_value=24),
    completed_books_last_30d=st.integers(min_value=0, max_value=30)
)
def test_risk_classifier_accuracy(subscription_months, completed_books_last_30d):
    profile = make_user_profile(subscription_months, completed_books_last_30d)
    result = risk_classifier.classify(profile.user_id)
    expected_high = (3 <= subscription_months <= 6) and (completed_books_last_30d == 0)
    assert result.risk_level == (RiskLevel.HIGH if expected_high else RiskLevel.LOW)


# Feature: book-flow, Property 10: 유저 그룹 배정의 결정론적 일관성 및 비율 수렴
@settings(max_examples=200)
@given(
    user_id=st.text(min_size=1, max_size=50),
    call_count=st.integers(min_value=2, max_value=10)
)
def test_llm_router_consistency(user_id, call_count):
    results = [router.get_client_for_user(user_id) for _ in range(call_count)]
    assert all(type(r) == type(results[0]) for r in results)


# Feature: book-flow, Property 14: Fallback 계층 순서 불변성 및 비어 있지 않음 보장
@settings(max_examples=100)
@given(reason=st.sampled_from(list(FallbackReason)))
def test_fallback_non_empty_and_latency(reason):
    import time
    start = time.perf_counter()
    result = fallback_handler.handle("u_test", reason)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert len(result.books) >= 1       # 비어 있지 않음
    assert elapsed_ms < 200             # 200ms 이내
```

### 단위 테스트 전략

단위 테스트는 속성 기반 테스트가 커버하지 않는 구체적인 케이스에 집중한다.

**집중 영역**:
- LLM_Client 인터페이스 계약 (다양한 구현체로 동일 동작)
- 규칙 기반 Fallback 문구에 필수 키워드 포함 여부
- Redis RENAME을 통한 원자적 캐시 교체 검증
- 콜드 스타트 전환 경계값 (read_books_total = 2 → 3)

**단위 테스트 우선순위**:
1. 높음: Risk_Classifier 경계값, LLM 타임아웃/실패 복구, Fallback 계층 전환
2. 중간: 콜드 스타트 전환 경계, 배치 리포트 생성, 메트릭 수집
3. 낮음: 로깅 포맷, 설정 파일 파싱

### 통합 테스트 전략

| 테스트 대상 | 검증 내용 | 방법 |
|---|---|---|
| Signal_Collector → Risk_Classifier | 신호 갱신 후 분류기가 갱신 데이터 사용 | 실제 저장소 연동 |
| Recommendation_Engine → Search_Engine | hybrid_search 호출 확인 | SearchEngine mock 주입 |
| Batch_Processor → Cache_Store | 배치 저장 후 Serving_API 조회 | Redis 컨테이너 |
| SLA 초과 → 알림 발송 | 배치 지연 시 알림 트리거 | Airflow DAG 단위 테스트 |
| 성능: P99 레이턴시 < 10ms | 캐시 히트 경로 부하 테스트 | k6 (동시 100 요청) |

### 스모크 테스트

배포 후 최소한의 정상 동작을 확인하는 단일 실행 테스트:

- Redis Sentinel 연결 확인
- Elasticsearch 클러스터 health check
- vLLM 엔드포인트 ping (EXAONE, Llama 각각)
- Nginx Ingress Controller 응답 확인
- Airflow DAG 등록 상태 확인
- Langfuse Cloud API 연결 확인 (LANGFUSE_PUBLIC_KEY 유효성)
- Prometheus scrape 타겟 상태 확인

### 테스트 환경 및 커버리지 목표

| 구분 | 도구 | 목표 |
|---|---|---|
| 단위/PBT | pytest + Hypothesis, fakeredis | 핵심 비즈니스 로직 라인 커버리지 90% 이상 |
| 통합 | pytest + Docker Compose (Redis, ES) | 컴포넌트 간 주요 통신 경로 전부 |
| 부하 | k6 (로컬 Redis mock) | P99 < 10ms @ 1,000 RPS |
| 스모크 | 배포 파이프라인 자동 실행 | 외부 인프라 연결 전부 |
| PBT Properties | Hypothesis (min_examples=100) | Correctness Properties 17개 전부 구현 |
