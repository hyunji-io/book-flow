# Requirements Document

## Introduction

Book-Flow는 구독형 도서 플랫폼의 **Churn 방어 추천 엔진**이다. 이 시스템은 구독 해지 위험이 높은 유저를 메인 화면에서 선제적으로 방어하는 것을 핵심 목표로 한다. 완독 이벤트에만 의존하는 기존 피드백 루프의 한계를 극복하기 위해, 독서 중간 신호(페이지 이탈 지점, 읽기 속도 변화, 집중 시간대)를 실시간으로 분석하여 유저의 이탈 위험 등급을 판정하고, 등급에 따라 차별화된 도서 추천과 개인화 추천 사유 문구를 제공한다.

핵심 성과 지표는 Day 30 Retention 12%p 상승이며, 배치 사전 계산과 Redis 캐싱을 통해 피크 트래픽 시간대에도 P99 레이턴시 10ms 미만을 보장한다. 외부 상용 AI 서비스 의존 없이 자체 오픈소스 인프라(vLLM, PostgreSQL+pgvector, Redis, Airflow 등)만으로 운영 비용을 최소화한다.

---

## Glossary

- **Book-Flow**: 본 문서에서 정의하는 Churn 방어 추천 엔진 시스템 전체
- **Recommendation_Engine**: 유저의 위험 등급과 독서 이력을 바탕으로 도서 목록과 추천 사유를 생성하는 핵심 컴포넌트
- **Risk_Classifier**: 유저별 이탈 위험 등급(HIGH / LOW)을 판정하는 컴포넌트
- **Signal_Collector**: 독서 중간 신호(페이지 이탈 지점, 읽기 속도, 집중 시간대)를 수집하는 컴포넌트
- **LLM_Router**: user_id 해시 기반으로 A/B 실험군을 분기하고 적절한 LLM 클라이언트를 선택하는 컴포넌트
- **LLM_Client**: LLM 모델 엔진과의 통신을 추상화한 인터페이스. 구체 구현체로 ExaoneClient, LlamaKoreanClient 등이 있음
- **Reason_Generator**: LLM_Client를 사용하여 개인화 추천 사유 문구를 생성하는 컴포넌트
- **Batch_Processor**: 새벽 시간대에 개인화 추천 결과 및 문구를 사전 계산하는 배치 파이프라인 (Apache Airflow 기반)
- **Cache_Store**: 배치 결과를 저장하고 서빙 시 즉시 조회할 수 있는 고속 저장소 (Redis 기반)
- **Search_Engine**: 도서 후보군을 하이브리드 검색(BM25 + 벡터 검색)으로 조회하는 컴포넌트 (Elasticsearch 기반)
- **Serving_API**: 유저 요청을 받아 Cache_Store에서 추천 결과를 조회하고 반환하는 FastAPI 기반 서빙 레이어
- **Fallback_Handler**: 캐시 미스 또는 시스템 장애 시 대체 추천 목록을 즉시 제공하는 컴포넌트
- **HIGH 위험 유저**: 구독 3~6개월 차이면서 최근 30일 내 완독 경험이 0건인 유저
- **LOW 위험 유저**: HIGH 위험 유저 기준에 해당하지 않는 일반 구독 유저
- **콜드 스타트 유저**: 완독 또는 50% 이상 열람 도서가 3권 미만인 신규 유저
- **중간 신호**: 완독 이벤트 발생 전에 수집되는 실시간 독서 행동 데이터 (페이지 이탈 지점, 읽기 속도 변화, 집중 시간대)
- **SLA**: 배치 처리 완료 보장 기준 시각 (06:00)
- **A/B 테스트**: user_id 해시 기반 50:50 분기로 두 가지 LLM 모델의 성능을 비교하는 실험

---

## Requirements

### Requirement 1: 이탈 위험 등급 판정

**User Story:** 추천 시스템 운영자로서, 나는 각 유저의 이탈 위험 등급을 실시간으로 판정하고 싶다. 그래야 등급에 맞는 추천 전략을 적용하여 구독 해지를 선제적으로 방어할 수 있기 때문이다.

#### Acceptance Criteria

1. WHEN 유저의 독서 이력이 조회되면, THE Risk_Classifier SHALL 최근 30일 내 완독 도서 수, 구독 기간, 중간 신호 데이터를 종합하여 해당 유저의 위험 등급을 HIGH 또는 LOW로 판정한다.
2. WHEN 유저가 구독 3개월 이상 6개월 이하이고 최근 30일 내 완독 도서 수가 0건이면, THE Risk_Classifier SHALL 해당 유저를 HIGH 위험으로 분류한다.
3. WHEN HIGH 위험 유저의 등급이 판정되면, THE Risk_Classifier SHALL 판정 결과를 Recommendation_Engine에 즉시 전달한다.
4. IF 유저의 독서 이력 데이터가 조회 불가능한 경우, THEN THE Risk_Classifier SHALL 해당 유저를 LOW 위험으로 기본 분류하고 오류 사유를 로깅한다.

---

### Requirement 2: 중간 신호 실시간 수집

**User Story:** 추천 시스템 운영자로서, 나는 유저가 독서를 완료하기 전에도 독서 행동 데이터를 실시간으로 수집하고 싶다. 그래야 완독 이벤트에만 의존하는 피드백 루프의 한계를 극복하고 즉각적인 개인화 추천이 가능하기 때문이다.

#### Acceptance Criteria

1. WHEN 유저가 도서 뷰어에서 페이지를 이탈하면, THE Signal_Collector SHALL 이탈 페이지 번호와 타임스탬프를 수집하여 저장한다.
2. WHEN 유저의 페이지 전환 속도가 직전 10분 평균 대비 50% 이상 감소하면, THE Signal_Collector SHALL 읽기 속도 저하 신호를 기록한다.
3. THE Signal_Collector SHALL 유저별 일별 독서 세션의 시작 및 종료 시각을 수집하여 집중 독서 시간대를 산출한다.
4. WHEN 수집된 중간 신호 데이터가 갱신되면, THE Signal_Collector SHALL 갱신된 데이터를 Risk_Classifier와 Recommendation_Engine이 접근 가능한 저장소에 반영한다.
5. IF 중간 신호 수집 중 저장소 연결 오류가 발생하면, THEN THE Signal_Collector SHALL 수집 실패를 로깅하고 다음 수집 사이클에서 재시도한다.

---

### Requirement 3: 위험 등급별 차별화 도서 추천

**User Story:** 구독 유저로서, 나는 나의 현재 독서 상태와 구독 유지 위험도에 맞는 도서를 메인 화면에서 추천받고 싶다. 그래야 독서 슬럼프를 극복하거나 취향에 맞는 새로운 책을 탐색할 수 있기 때문이다.

#### Acceptance Criteria

1. WHEN HIGH 위험 유저가 메인 화면을 요청하면, THE Recommendation_Engine SHALL 유저의 평균 읽기 속도를 기반으로 다음 결제일 전까지 완독 가능한 분량의 도서를 우선 추천한다.
2. WHEN HIGH 위험 유저에게 도서가 추천되면, THE Recommendation_Engine SHALL 몰입도 지수가 높은 도서를 우선 순위에 배치한다.
3. WHEN LOW 위험 유저가 메인 화면을 요청하면, THE Recommendation_Engine SHALL 유저의 선호 장르, 선호 작가, 독서 이력을 기반으로 탐색적 도서를 추천한다.
4. THE Recommendation_Engine SHALL 추천 도서 후보군 조회 시 Search_Engine의 하이브리드 검색(BM25 + 벡터 검색)을 사용한다.
5. IF Recommendation_Engine이 유저 맞춤 추천 결과를 생성하지 못하는 경우, THEN THE Recommendation_Engine SHALL Fallback_Handler에 처리를 위임한다.

---

### Requirement 4: 개인화 추천 사유 문구 생성

**User Story:** 구독 유저로서, 나는 추천된 도서가 왜 나에게 추천되었는지 구체적인 이유를 한 문장으로 보고 싶다. 그래야 추천의 신뢰성을 느끼고 도서를 열어볼 동기를 얻을 수 있기 때문이다.

#### Acceptance Criteria

1. WHEN 개인화 추천 도서 목록이 확정되면, THE Reason_Generator SHALL 유저의 최근 독서 이력과 해당 도서의 메타데이터를 결합하여 추천 사유 문구를 생성한다.
2. THE Reason_Generator SHALL 생성된 추천 사유 문구에 유저가 최근 읽은 도서 제목 또는 독서 패턴(예: 출퇴근 시간대 독서)과 추천 도서의 특징을 명시적으로 포함한다.
3. THE Reason_Generator SHALL LLM_Client 인터페이스를 통해 문구를 생성하며, 구체적인 LLM 모델 엔진에 직접 의존하지 않는다.
4. WHEN 문구 생성 요청이 발생하면, THE Reason_Generator SHALL 3초 이내에 문구 생성을 완료하거나 타임아웃 오류를 반환한다.
5. IF LLM_Client 호출이 실패하는 경우, THEN THE Reason_Generator SHALL 미리 정의된 규칙 기반 대체 문구를 반환한다.

---

### Requirement 5: A/B 테스트 기반 다중 LLM 모델 분기

**User Story:** 추천 시스템 엔지니어로서, 나는 서비스 중단 없이 여러 LLM 모델의 성능을 동시에 비교하고 싶다. 그래야 어떤 모델이 구독 Retention에 실질적으로 기여하는지 데이터로 검증할 수 있기 때문이다.

#### Acceptance Criteria

1. THE LLM_Router SHALL user_id의 해시 값을 기반으로 유저를 실험군(ExaoneClient)과 대조군(LlamaKoreanClient)에 50:50 비율로 배정한다.
2. WHEN 동일한 user_id로 LLM_Router가 호출되면, THE LLM_Router SHALL 매 호출마다 동일한 LLM_Client를 반환하여 유저 그룹 배정의 일관성을 보장한다.
3. THE LLM_Router SHALL 실험 비율을 코드 재배포 없이 설정 변경만으로 조정할 수 있도록 분기 로직을 설정 기반으로 관리한다.
4. WHEN 새로운 LLM 모델이 등록되면, THE LLM_Router SHALL 기존 서비스 중단 없이 해당 모델을 A/B 테스트 대상에 추가할 수 있어야 한다.
5. THE LLM_Client SHALL generate_recommendation_reason(user_profile, book_metadata) 인터페이스를 구현함으로써 비즈니스 로직과 모델 엔진을 완전히 분리한다.

---

### Requirement 6: 콜드 스타트 유저 추천

**User Story:** 신규 구독 유저로서, 나는 독서 이력이 부족해도 적합한 도서를 추천받고 싶다. 그래야 플랫폼에 빠르게 적응하고 첫 완독 성취감을 경험할 수 있기 때문이다.

#### Acceptance Criteria

1. WHEN 유저의 완독 또는 50% 이상 열람 도서 수가 3권 미만이면, THE Recommendation_Engine SHALL 콜드 스타트 전략을 적용한다.
2. WHILE 콜드 스타트 전략이 적용 중이면, THE Recommendation_Engine SHALL 유저가 가입 시 선택한 관심 장르와 플랫폼 전체 완독률 상위 도서 목록을 조합하여 추천한다.
3. WHEN 콜드 스타트 유저의 완독 또는 50% 이상 열람 도서 수가 3권 이상이 되면, THE Recommendation_Engine SHALL 콜드 스타트 전략에서 개인화 추천 전략으로 자동 전환한다.
4. IF 유저의 관심 장르 정보가 없는 경우, THEN THE Recommendation_Engine SHALL 플랫폼 전체 완독률 상위 입문용 도서 목록만으로 추천을 구성한다.

---

### Requirement 7: 새벽 배치 사전 계산 및 캐싱

**User Story:** 추천 시스템 운영자로서, 나는 피크 트래픽 시간대에 유저가 앱을 열 때 즉시 개인화 추천 결과가 노출되기를 원한다. 그래야 실시간 AI 연산 없이도 지연 없는 서비스를 제공하고 인프라 비용을 절감할 수 있기 때문이다.

#### Acceptance Criteria

1. THE Batch_Processor SHALL 매일 새벽 시간대에 전체 구독 유저의 개인화 추천 도서 목록과 추천 사유 문구를 사전 계산한다.
2. THE Batch_Processor SHALL 사전 계산된 추천 결과를 Cache_Store에 저장하여 Serving_API가 즉시 조회할 수 있도록 한다.
3. THE Batch_Processor SHALL SLA 기준인 06:00 이전까지 전체 배치 처리를 완료한다.
4. WHEN 배치 처리가 완료되면, THE Batch_Processor SHALL 처리된 유저 수, 소요 시간, 오류 수를 포함한 완료 리포트를 생성한다.
5. IF 배치 처리가 06:00 이전까지 완료되지 못하면, THEN THE Batch_Processor SHALL 실패를 5분 이내에 운영 담당자에게 알림으로 전달하고 Fallback_Handler를 활성화한다.

---

### Requirement 8: Fallback 및 장애 대응

**User Story:** 추천 시스템 운영자로서, 나는 배치 실패 또는 시스템 장애 시에도 유저가 중단 없이 추천 도서를 볼 수 있기를 원한다. 그래야 추천 시스템의 장애가 전체 서비스 다운타임으로 이어지지 않기 때문이다.

#### Acceptance Criteria

1. WHEN Serving_API가 Cache_Store에서 유저의 추천 결과 조회에 실패하면, THE Fallback_Handler SHALL 해당 유저의 전날 캐시 결과를 우선적으로 반환한다.
2. WHEN 전날 캐시 결과도 존재하지 않으면, THE Fallback_Handler SHALL 플랫폼 전체 인기 도서 기반의 표준 추천 목록을 즉시 반환한다.
3. WHEN 시스템 인프라 장애가 감지되면, THE Fallback_Handler SHALL 개인화 추천 대신 표준 추천 목록을 즉시 서빙하는 안전 모드로 전환한다.
4. IF Fallback_Handler가 표준 추천 목록을 반환하는 경우, THEN THE Fallback_Handler SHALL 해당 사실과 원인을 모니터링 시스템에 기록하여 운영 담당자가 추적할 수 있도록 한다.
5. THE Fallback_Handler SHALL 캐시 미스 또는 장애 발생 후 유저에게 추천 결과를 반환하기까지 200ms 이내에 응답한다.

---

### Requirement 9: 서빙 성능 및 레이턴시 보장

**User Story:** 구독 유저로서, 나는 출퇴근 피크 시간대에도 메인 화면이 즉시 로딩되기를 원한다. 그래야 짧은 이동 시간에 책 추천을 확인하고 독서를 시작할 수 있기 때문이다.

#### Acceptance Criteria

1. THE Serving_API SHALL 캐시 히트 시 추천 결과 응답을 P99 기준 10ms 이내에 반환한다.
2. WHILE 피크 트래픽 시간대(출퇴근 시간대)에 동시 요청이 증가하는 상황이어도, THE Serving_API SHALL P99 레이턴시 10ms 이내를 유지한다.
3. THE Serving_API SHALL Nginx를 통한 다중화 배포로 단일 인스턴스 장애가 전체 서빙 중단으로 이어지지 않도록 한다.

---

### Requirement 10: 실험 결과 추적 및 모니터링

**User Story:** 추천 시스템 운영자로서, 나는 A/B 테스트 결과와 시스템 건강 상태를 실시간으로 모니터링하고 싶다. 그래야 모델별 구독 Retention 기여도를 측정하고 시스템 이상을 즉시 감지할 수 있기 때문이다.

#### Acceptance Criteria

1. THE Book-Flow SHALL 모든 LLM 추론 요청에 대해 사용된 모델명, 실험군 배정 정보, 생성된 문구, 응답 시간을 Langfuse에 기록한다.
2. THE Book-Flow SHALL 배치 처리 완료 여부, 캐시 히트율, Fallback 발생 횟수, 서빙 레이턴시를 Grafana 대시보드에서 실시간으로 확인할 수 있도록 메트릭을 수집한다.
3. WHEN 배치 처리 실패, Fallback 활성화, 또는 P99 레이턴시가 10ms를 초과하는 이상 상황이 감지되면, THE Book-Flow SHALL 5분 이내에 운영 담당자에게 알림을 발송한다.
4. THE Book-Flow SHALL A/B 테스트 실험군별 Day 30 Retention을 추적할 수 있도록 유저 그룹 배정 정보를 분석 저장소에 기록한다.

---

### Requirement 11: 성과 측정 지표 및 A/B 테스트 판정

**User Story:** 추천 시스템 운영자로서, 나는 Book-Flow가 실제로 구독 Retention에 기여하는지 데이터로 검증하고 싶다. 그래야 추천 전략의 효과를 객관적으로 판단하고 개선 방향을 결정할 수 있기 때문이다.

#### Acceptance Criteria

1. THE Book-Flow SHALL 아래 핵심 지표를 주간 단위로 측정하고 Grafana에 노출한다.
   - **Day 30 Retention (주 지표)**: 추천 시스템 적용 전후 비교 및 A/B 실험군 간 비교
   - **완독 전환율**: HIGH 위험 유저 중 다음 결제일 전 1권 이상 완독 성공 비율 (목표: 31% → 63%)
   - **추천 클릭률 (CTR)**: 메인 화면 추천 도서 클릭 비율 (보조 지표, CTR 상승이 목적이 아님을 명시)
   - **Fallback 노출율**: 전체 서빙 중 Fallback 응답 비율 (품질 지표)
2. THE Book-Flow SHALL A/B 테스트 결과를 판정할 때 다음 기준을 적용한다.
   - 최소 실험 기간: 30일 (Day 30 Retention 측정 주기에 맞춤)
   - 통계적 유의 수준: p-value < 0.05
   - 최소 효과 크기: Day 30 Retention 기준 +3%p 이상
3. WHEN A/B 테스트 실험군 간 Day 30 Retention 차이가 통계적으로 유의미하게 확인되면, THE Book-Flow SHALL 우수 모델을 전체 트래픽에 점진적으로 적용할 수 있도록 LLM_Router 비율 조정을 지원한다.

---

### Requirement 12: 독서 행동 데이터 수집 동의 및 개인정보 보호

**User Story:** 구독 유저로서, 나는 내 독서 행동 데이터가 어떻게 사용되는지 알고 동의할 수 있기를 원한다. 그래야 서비스를 신뢰하고 계속 이용할 수 있기 때문이다.

#### Acceptance Criteria

1. THE Book-Flow SHALL 페이지 이탈 지점, 읽기 속도, 독서 세션 등 독서 행동 데이터를 수집하기 전에 유저의 명시적 동의를 확인한다.
2. THE Book-Flow SHALL 독서 행동 데이터를 추천 목적 외의 용도로 사용하지 않으며, 데이터 보존 기간을 90일로 제한한다.
3. IF 유저가 데이터 수집에 동의하지 않는 경우, THEN THE Book-Flow SHALL 콜드 스타트 전략과 동일하게 플랫폼 인기 도서 기반으로만 추천을 제공한다.
4. THE Book-Flow SHALL 유저 식별자를 추천 결과 캐시 키에 직접 노출하지 않고 해시 처리된 형태로 저장한다.

---

### Requirement 13: 데이터 품질 관리

**User Story:** 추천 시스템 운영자로서, 나는 노이즈가 섞인 독서 신호가 추천 품질을 저하시키지 않기를 원한다. 그래야 잘못된 데이터로 인한 오추천을 방지할 수 있기 때문이다.

#### Acceptance Criteria

1. THE Signal_Collector SHALL 수집된 신호에 대해 기본 유효성 검사를 수행한다.
   - 페이지 번호: 0 이상, 도서 총 페이지 수 이하
   - 읽기 속도: 0.1 wpm 이상 100 wpm 이하 (비현실적 값 제거)
   - 세션 시간: 10초 이상 (오탈자 또는 앱 오류로 인한 극초단 세션 제외)
2. WHEN 동일 유저에 대해 비정상적으로 많은 신호(1분 내 100건 이상)가 수집되면, THE Signal_Collector SHALL 해당 신호를 이상치로 표시하고 추천 계산에서 제외한다.
3. THE Batch_Processor SHALL 배치 실행 전 각 유저의 신호 데이터 완결성을 확인하고, 데이터가 부족한 유저(최근 30일 신호 0건)는 콜드 스타트 전략으로 처리한다.
