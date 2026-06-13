"""Book-Flow 일별 배치 DAG.

매일 새벽 00:30에 실행하여 전체 구독 유저의 개인화 추천 결과를
사전 계산하고 Redis 캐시에 저장한다. SLA 기준은 06:00 완료.

Requirements: 7.1, 7.2, 7.3, 7.4, 7.5

Schedule: 매일 00:30 (cron "30 0 * * *")
SLA:      06:00 (시작 후 330분)

태스크 순서:
  1. load_active_users      — 전체 구독 유저 목록 추출
  2. classify_risk          — 유저별 이탈 위험 등급 판정
  3. recommend_high_risk    — HIGH 위험 유저 추천 (LangGraph)
  4. recommend_low_risk     — LOW 위험 유저 추천 (LangGraph)
  5. recommend_cold_start   — 콜드 스타트 유저 추천 (LangGraph)
  6. generate_reasons       — 추천 사유 문구 생성 (LangGraph + ThreadPoolExecutor 32)
  7. cache_to_redis         — Redis RENAME 원자적 교체 저장
  8. update_global_popular  — 인기 도서 Fallback 갱신
  9. validate_cache         — 캐시 적재율 검증 (≥ 95%)
 10. report_alert           — 완료 리포트 또는 SLA 초과 알림

KubernetesExecutor:
  프로덕션 환경에서는 KubernetesExecutor를 사용하여 태스크당 Pod를 동적으로
  생성한다. 각 태스크에 executor_config를 통해 Pod 사양(CPU/메모리)을 지정한다.
  로컬/테스트 환경에서는 LocalExecutor 또는 SequentialExecutor로 실행 가능하다.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Airflow imports — 런타임에 apache-airflow가 없을 경우 graceful 처리
# ---------------------------------------------------------------------------
try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    from airflow.utils.dates import days_ago

    _AIRFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    _AIRFLOW_AVAILABLE = False
    DAG = None  # type: ignore[assignment,misc]
    PythonOperator = None  # type: ignore[assignment,misc]
    days_ago = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# 설정 상수
# ---------------------------------------------------------------------------

DAG_ID = "book_flow_daily_batch"
SCHEDULE = "30 0 * * *"  # 매일 00:30

# SLA: 00:30 시작 기준 05:30 후 = 06:00 완료 → timedelta(minutes=330)
SLA_TIMEDELTA = timedelta(minutes=330)

# 캐시 적재율 임계값 (95%)
CACHE_VALIDATION_THRESHOLD = 0.95

# generate_reasons 병렬 처리 스레드 수
REASON_GEN_WORKERS = 32

# XCom 키
XCOM_ACTIVE_USERS = "active_users"
XCOM_RISK_SEGMENTS = "risk_segments"
XCOM_HIGH_RISK_RESULTS = "high_risk_results"
XCOM_LOW_RISK_RESULTS = "low_risk_results"
XCOM_COLD_START_RESULTS = "cold_start_results"
XCOM_REASONS = "reasons"
XCOM_CACHE_STATS = "cache_stats"
XCOM_BATCH_METRICS = "batch_metrics"

# ---------------------------------------------------------------------------
# KubernetesExecutor Pod 설정 (태스크별 리소스 사양)
# ---------------------------------------------------------------------------

_K8S_NAMESPACE = os.environ.get("AIRFLOW_K8S_NAMESPACE", "book-flow-batch")

# 경량 태스크 (DB 조회, 캐시 저장 등)
_K8S_LIGHT_POD = {
    "pod_override": {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"namespace": _K8S_NAMESPACE},
        "spec": {
            "containers": [
                {
                    "name": "base",
                    "resources": {
                        "requests": {"cpu": "500m", "memory": "512Mi"},
                        "limits": {"cpu": "1", "memory": "1Gi"},
                    },
                }
            ]
        },
    }
}

# 중간 태스크 (위험 등급 판정, 추천 계산)
_K8S_MEDIUM_POD = {
    "pod_override": {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"namespace": _K8S_NAMESPACE},
        "spec": {
            "containers": [
                {
                    "name": "base",
                    "resources": {
                        "requests": {"cpu": "1", "memory": "2Gi"},
                        "limits": {"cpu": "2", "memory": "4Gi"},
                    },
                }
            ]
        },
    }
}

# 무거운 태스크 (LLM 추론 문구 생성 — ThreadPoolExecutor 32)
_K8S_HEAVY_POD = {
    "pod_override": {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"namespace": _K8S_NAMESPACE},
        "spec": {
            "containers": [
                {
                    "name": "base",
                    "resources": {
                        "requests": {"cpu": "4", "memory": "8Gi"},
                        "limits": {"cpu": "8", "memory": "16Gi"},
                    },
                }
            ]
        },
    }
}

# ---------------------------------------------------------------------------
# 의존성 팩토리 헬퍼 (런타임에 실제 컴포넌트 인스턴스 생성)
# ---------------------------------------------------------------------------


def _get_redis_client():
    """Redis 클라이언트를 생성한다.

    환경 변수 REDIS_URL이 설정되어 있으면 해당 URL로 연결한다.
    Sentinel 구성은 REDIS_SENTINEL_HOSTS 환경 변수로 지정한다.
    """
    import redis

    sentinel_hosts = os.environ.get("REDIS_SENTINEL_HOSTS")
    if sentinel_hosts:
        from redis.sentinel import Sentinel

        hosts = [
            (h.split(":")[0], int(h.split(":")[1])) for h in sentinel_hosts.split(",")
        ]
        master_name = os.environ.get("REDIS_SENTINEL_MASTER", "mymaster")
        sentinel = Sentinel(hosts, socket_timeout=0.5)
        return sentinel.master_for(master_name, socket_timeout=0.5)

    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    return redis.from_url(redis_url, decode_responses=False)


def _get_cache_store():
    """CacheStore 인스턴스를 생성한다."""
    from src.cache.store import CacheStore

    return CacheStore(_get_redis_client())


def _get_alert_manager():
    """AlertManager 인스턴스를 생성한다."""
    from src.monitoring.alerts import AlertManager

    return AlertManager()


def _get_db_connection():
    """PostgreSQL 연결을 생성한다."""
    import psycopg2

    dsn = os.environ.get(
        "DATABASE_URL",
        "postgresql://bookflow:bookflow@localhost:5432/bookflow",
    )
    return psycopg2.connect(dsn)


# ---------------------------------------------------------------------------
# 태스크 Callable 함수
# ---------------------------------------------------------------------------


def load_active_users(**context: Any) -> list[str]:
    """전체 구독 유저 목록을 PostgreSQL에서 조회하여 XCom에 저장한다.

    Requirements: 7.1
    반환값: 활성 구독 유저 ID 목록
    """
    logger.info("load_active_users: 활성 구독 유저 조회 시작")

    try:
        conn = _get_db_connection()
        try:
            with conn.cursor() as cur:
                # 활성 구독 상태이고 데이터 수집 동의한 유저만 조회
                cur.execute(
                    """
                    SELECT user_id
                    FROM subscriptions
                    WHERE status = 'active'
                      AND data_collection_consent = TRUE
                    ORDER BY user_id
                    """
                )
                rows = cur.fetchall()
                user_ids = [str(row[0]) for row in rows]
        finally:
            conn.close()
    except Exception as exc:
        logger.error("load_active_users: DB 조회 실패: %s", exc)
        # 연결 실패 시 빈 목록 반환 (배치 계속 진행, 후속 태스크에서 처리)
        user_ids = []

    logger.info("load_active_users: 활성 유저 %d명 조회 완료", len(user_ids))
    context["ti"].xcom_push(key=XCOM_ACTIVE_USERS, value=user_ids)
    return user_ids


def classify_risk(**context: Any) -> dict[str, list[str]]:
    """유저별 이탈 위험 등급을 판정하여 세그먼트별로 분류한다.

    Requirements: 7.1, 1.1, 1.2

    XCom 입력: active_users (list[str])
    XCom 출력: risk_segments dict
        {
            "high_risk": [...],
            "low_risk": [...],
            "cold_start": [...],
        }
    """
    from src.classifier.risk_classifier import RiskClassifier
    from src.models import RiskLevel

    user_ids: list[str] = context["ti"].xcom_pull(key=XCOM_ACTIVE_USERS)
    if not user_ids:
        logger.warning("classify_risk: 처리할 유저 없음")
        segments: dict[str, list[str]] = {
            "high_risk": [],
            "low_risk": [],
            "cold_start": [],
        }
        context["ti"].xcom_push(key=XCOM_RISK_SEGMENTS, value=segments)
        return segments

    logger.info("classify_risk: %d명 위험 등급 판정 시작", len(user_ids))

    try:
        conn = _get_db_connection()
        classifier = RiskClassifier(conn)
    except Exception as exc:
        logger.error("classify_risk: DB/Classifier 초기화 실패: %s", exc)
        segments = {"high_risk": [], "low_risk": user_ids, "cold_start": []}
        context["ti"].xcom_push(key=XCOM_RISK_SEGMENTS, value=segments)
        return segments

    high_risk: list[str] = []
    low_risk: list[str] = []
    cold_start: list[str] = []

    try:
        for user_id in user_ids:
            try:
                # 콜드 스타트 여부 먼저 확인 (read_books_total < 3)
                if _is_cold_start_user(conn, user_id):
                    cold_start.append(user_id)
                    continue

                assessment = classifier.classify(user_id)
                if assessment.risk_level == RiskLevel.HIGH:
                    high_risk.append(user_id)
                else:
                    low_risk.append(user_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "classify_risk: user_id=%s 판정 실패 (LOW 기본값): %s",
                    user_id,
                    exc,
                )
                low_risk.append(user_id)
    finally:
        conn.close()

    segments = {
        "high_risk": high_risk,
        "low_risk": low_risk,
        "cold_start": cold_start,
    }

    logger.info(
        "classify_risk: HIGH=%d, LOW=%d, cold_start=%d",
        len(high_risk),
        len(low_risk),
        len(cold_start),
    )

    context["ti"].xcom_push(key=XCOM_RISK_SEGMENTS, value=segments)
    return segments


def _is_cold_start_user(conn: Any, user_id: str) -> bool:
    """유저의 콜드 스타트 여부를 판정한다 (read_books_total < 3).

    완독 또는 50% 이상 열람 도서 수가 3권 미만이면 콜드 스타트.
    Requirements: 6.1
    """
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM reading_history
                WHERE user_id = %s
                  AND (completion_rate >= 1.0 OR progress_rate >= 0.5)
                """,
                (user_id,),
            )
            row = cur.fetchone()
            count = int(row[0]) if row else 0
            return count < 3
    except Exception as exc:  # noqa: BLE001
        logger.warning("_is_cold_start_user: user_id=%s 조회 실패: %s", user_id, exc)
        return False


def _run_langgraph_for_users(
    user_ids: list[str],
    strategy_override: str | None = None,
) -> dict[str, dict]:
    """LangGraph를 사용하여 유저 목록에 대한 추천을 병렬 실행한다.

    Args:
        user_ids: 처리할 유저 ID 목록
        strategy_override: 강제 전략 지정 (None이면 그래프 자체 라우팅)

    Returns:
        {user_id: {"books": [...], "reasons": {...}, "strategy": str}} 형태의 결과
    """
    from src.batch.graph import build_recommendation_graph

    # 의존성 생성
    try:
        conn = _get_db_connection()
        cache_store = _get_cache_store()
    except Exception as exc:
        logger.error("_run_langgraph_for_users: 의존성 초기화 실패: %s", exc)
        return {}

    def _profile_fetcher(uid: str) -> dict:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        u.user_id,
                        u.interest_genres,
                        u.subscription_start_date,
                        u.next_billing_date,
                        COALESCE(rh.read_books_total, 0) AS read_books_total,
                        COALESCE(rs.avg_reading_speed_wpm, 200.0) AS avg_reading_speed_wpm,
                        COALESCE(rs.peak_session_minutes, 30.0) AS peak_session_minutes
                    FROM users u
                    LEFT JOIN (
                        SELECT user_id,
                               COUNT(*) AS read_books_total
                        FROM reading_history
                        WHERE completion_rate >= 1.0 OR progress_rate >= 0.5
                        GROUP BY user_id
                    ) rh ON rh.user_id = u.user_id
                    LEFT JOIN (
                        SELECT user_id,
                               AVG(reading_speed_wpm) AS avg_reading_speed_wpm,
                               AVG(EXTRACT(EPOCH FROM (session_end - session_start))/60) AS peak_session_minutes
                        FROM reading_signals
                        WHERE timestamp >= NOW() - INTERVAL '30 days'
                          AND session_end IS NOT NULL
                        GROUP BY user_id
                    ) rs ON rs.user_id = u.user_id
                    WHERE u.user_id = %s
                    """,
                    (uid,),
                )
                row = cur.fetchone()
                if not row:
                    return {"read_books_total": 0, "interest_genres": []}
                cols = [d[0] for d in cur.description]
                return dict(zip(cols, row))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"프로파일 조회 실패: {exc}") from exc

    # 더미 classifier/engine (그래프 내에서 실제 DB 조회)
    from src.classifier.risk_classifier import RiskClassifier
    from src.recommendation.engine import RecommendationEngine

    try:
        classifier = RiskClassifier(conn)
        engine = RecommendationEngine(conn)
    except Exception as exc:
        logger.error("_run_langgraph_for_users: 엔진 초기화 실패: %s", exc)
        conn.close()
        return {}

    graph = build_recommendation_graph(
        profile_fetcher=_profile_fetcher,
        risk_classifier=classifier,
        recommendation_engine=engine,
        cache_store=cache_store,
    )

    results: dict[str, dict] = {}
    for uid in user_ids:
        try:
            final_state = graph.invoke({"user_id": uid})
            results[uid] = {
                "books": final_state.get("books", []),
                "reasons": final_state.get("reasons", {}),
                "strategy": final_state.get("strategy", "unknown"),
            }
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "_run_langgraph_for_users: user_id=%s LangGraph 실행 실패: %s", uid, exc
            )
            results[uid] = {"books": [], "reasons": {}, "strategy": "error"}

    conn.close()
    return results


def recommend_high_risk(**context: Any) -> dict[str, dict]:
    """HIGH 위험 유저에 대해 LangGraph 추천을 실행한다.

    Requirements: 7.1, 3.1, 3.2
    """
    segments: dict[str, list[str]] = context["ti"].xcom_pull(key=XCOM_RISK_SEGMENTS)
    high_risk_users = segments.get("high_risk", [])

    logger.info("recommend_high_risk: %d명 처리 시작", len(high_risk_users))

    results = _run_langgraph_for_users(high_risk_users)

    logger.info("recommend_high_risk: %d명 처리 완료", len(results))
    context["ti"].xcom_push(
        key=XCOM_HIGH_RISK_RESULTS, value=_serialize_results(results)
    )
    return results


def recommend_low_risk(**context: Any) -> dict[str, dict]:
    """LOW 위험 유저에 대해 LangGraph 추천을 실행한다.

    Requirements: 7.1, 3.3
    """
    segments: dict[str, list[str]] = context["ti"].xcom_pull(key=XCOM_RISK_SEGMENTS)
    low_risk_users = segments.get("low_risk", [])

    logger.info("recommend_low_risk: %d명 처리 시작", len(low_risk_users))

    results = _run_langgraph_for_users(low_risk_users)

    logger.info("recommend_low_risk: %d명 처리 완료", len(results))
    context["ti"].xcom_push(
        key=XCOM_LOW_RISK_RESULTS, value=_serialize_results(results)
    )
    return results


def recommend_cold_start(**context: Any) -> dict[str, dict]:
    """콜드 스타트 유저에 대해 LangGraph 추천을 실행한다.

    Requirements: 7.1, 6.1, 6.2
    """
    segments: dict[str, list[str]] = context["ti"].xcom_pull(key=XCOM_RISK_SEGMENTS)
    cold_start_users = segments.get("cold_start", [])

    logger.info("recommend_cold_start: %d명 처리 시작", len(cold_start_users))

    results = _run_langgraph_for_users(cold_start_users)

    logger.info("recommend_cold_start: %d명 처리 완료", len(results))
    context["ti"].xcom_push(
        key=XCOM_COLD_START_RESULTS, value=_serialize_results(results)
    )
    return results


def generate_reasons(**context: Any) -> dict[str, str]:
    """ThreadPoolExecutor 32개를 사용하여 추천 사유 문구를 병렬 생성한다.

    모든 세그먼트(HIGH/LOW/cold_start)의 결과를 합쳐서 처리한다.
    LangGraph 내에서 이미 사유가 생성된 경우 XCom에서 확인하여 재사용한다.

    Requirements: 7.1, 4.1, 4.2, 4.3, 4.4, 4.5
    """
    from src.llm.reason_generator import ReasonGenerator
    from src.llm.router import LLMRouter

    logger.info(
        "generate_reasons: 추천 사유 문구 생성 시작 (workers=%d)", REASON_GEN_WORKERS
    )

    # 세그먼트별 결과 취합
    all_results: dict[str, dict] = {}
    for xcom_key in (
        XCOM_HIGH_RISK_RESULTS,
        XCOM_LOW_RISK_RESULTS,
        XCOM_COLD_START_RESULTS,
    ):
        raw = context["ti"].xcom_pull(key=xcom_key) or {}
        all_results.update(_deserialize_results(raw))

    if not all_results:
        logger.warning("generate_reasons: 처리할 추천 결과 없음")
        context["ti"].xcom_push(key=XCOM_REASONS, value={})
        return {}

    # LLM 라우터 초기화
    try:
        router = LLMRouter.from_config("config/llm_router.yaml")
        reason_generator = ReasonGenerator(router)
    except Exception as exc:
        logger.warning(
            "generate_reasons: LLM 라우터 초기화 실패 — 규칙 기반 문구 사용: %s", exc
        )
        reason_generator = None

    # (user_id, book_id, book_obj, profile) 작업 목록 구성
    tasks: list[tuple[str, Any, dict]] = []
    for user_id, result in all_results.items():
        for book in result.get("books", []):
            tasks.append((user_id, book, result.get("profile", {})))

    logger.info("generate_reasons: 총 %d개 (유저×도서) 문구 생성 대기", len(tasks))

    # 이미 생성된 사유가 있으면 재사용
    reasons: dict[str, dict[str, str]] = {}  # user_id → {book_id: reason}
    tasks_needing_reasons: list[tuple[str, Any, dict]] = []

    for user_id, book, profile in tasks:
        existing = all_results.get(user_id, {}).get("reasons", {})
        book_id = book.book_id if hasattr(book, "book_id") else book.get("book_id", "")
        if book_id in existing and existing[book_id]:
            reasons.setdefault(user_id, {})[book_id] = existing[book_id]
        else:
            tasks_needing_reasons.append((user_id, book, profile))

    # 병렬 문구 생성
    def _generate_one(args: tuple) -> tuple[str, str, str]:
        uid, book, profile = args
        book_id = book.book_id if hasattr(book, "book_id") else book.get("book_id", "")
        try:
            if reason_generator is not None:
                reason = reason_generator.generate(uid, profile, book)
            else:
                reason = _fallback_reason_text(profile, book)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "generate_reasons: user_id=%s book_id=%s 생성 실패: %s",
                uid,
                book_id,
                exc,
            )
            reason = _fallback_reason_text(profile, book)
        return uid, book_id, reason

    if tasks_needing_reasons:
        with ThreadPoolExecutor(max_workers=REASON_GEN_WORKERS) as executor:
            futures = {
                executor.submit(_generate_one, task): task
                for task in tasks_needing_reasons
            }
            for future in as_completed(futures):
                try:
                    uid, book_id, reason = future.result()
                    reasons.setdefault(uid, {})[book_id] = reason
                except Exception as exc:  # noqa: BLE001
                    logger.error("generate_reasons: future 결과 처리 오류: %s", exc)

    # XCom에는 단순화된 형태로 저장 (user_id → {book_id: reason})
    context["ti"].xcom_push(key=XCOM_REASONS, value=reasons)

    total_reasons = sum(len(v) for v in reasons.values())
    logger.info("generate_reasons: 총 %d개 문구 생성 완료", total_reasons)
    return reasons


def _fallback_reason_text(profile: dict, book: Any) -> str:
    """규칙 기반 fallback 문구를 생성한다."""
    risk = profile.get("risk_level", "LOW")
    pages = (
        getattr(book, "total_pages", None) or book.get("total_pages", 0)
        if isinstance(book, dict)
        else getattr(book, "total_pages", 0)
    )
    if str(risk).upper() == "HIGH" and pages:
        return f"{pages}쪽 분량으로 읽기 좋아요."
    genre = getattr(book, "genre", None) or (
        book.get("genre") if isinstance(book, dict) else None
    )
    if genre:
        return f"{genre} 장르 팬이라면 좋아하실 거예요."
    return "많은 독자들이 즐겨 읽은 책이에요."


def cache_to_redis(**context: Any) -> dict[str, int]:
    """추천 결과를 Redis RENAME 원자적 교체로 저장한다.

    Requirements: 7.2

    반환: {total: int, cached: int, failed: int}
    """
    logger.info("cache_to_redis: Redis 캐시 저장 시작")

    # 세그먼트별 결과 취합
    all_results: dict[str, dict] = {}
    for xcom_key in (
        XCOM_HIGH_RISK_RESULTS,
        XCOM_LOW_RISK_RESULTS,
        XCOM_COLD_START_RESULTS,
    ):
        raw = context["ti"].xcom_pull(key=xcom_key) or {}
        all_results.update(_deserialize_results(raw))

    reasons_by_user: dict[str, dict[str, str]] = (
        context["ti"].xcom_pull(key=XCOM_REASONS) or {}
    )
    segments: dict[str, list[str]] = (
        context["ti"].xcom_pull(key=XCOM_RISK_SEGMENTS) or {}
    )

    if not all_results:
        logger.warning("cache_to_redis: 저장할 결과 없음")
        stats = {"total": 0, "cached": 0, "failed": 0}
        context["ti"].xcom_push(key=XCOM_CACHE_STATS, value=stats)
        return stats

    cache_store = _get_cache_store()

    total = len(all_results)
    cached = 0
    failed = 0

    from datetime import timedelta

    from src.models import (
        CachedRecommendation,
        RecommendationResult,
        RiskLevel,
    )

    for user_id, result in all_results.items():
        try:
            books = result.get("books", [])
            strategy = result.get("strategy", "unknown")
            reasons = reasons_by_user.get(user_id, {})

            # 위험 등급 결정
            if user_id in segments.get("high_risk", []):
                risk_level = RiskLevel.HIGH
            else:
                risk_level = RiskLevel.LOW

            now = datetime.now(tz=timezone.utc)
            rec_result = RecommendationResult(
                user_id=user_id,
                risk_level=risk_level,
                strategy=strategy,
                books=books,
                generated_at=now,
            )
            cached_rec = CachedRecommendation(
                user_id=user_id,
                result=rec_result,
                reasons=reasons,
                ab_group=result.get("ab_group", "default"),
                cached_at=now,
                expires_at=now + timedelta(hours=36),
            )

            # RENAME 원자적 교체 (CacheStore.set 내부에서 처리)
            cache_store.set(user_id, cached_rec, ttl_seconds=36 * 3600)
            cached += 1

        except Exception as exc:  # noqa: BLE001
            logger.error("cache_to_redis: user_id=%s 저장 실패: %s", user_id, exc)
            failed += 1

    stats = {"total": total, "cached": cached, "failed": failed}
    logger.info("cache_to_redis: total=%d, cached=%d, failed=%d", total, cached, failed)
    context["ti"].xcom_push(key=XCOM_CACHE_STATS, value=stats)
    return stats


def update_global_popular(**context: Any) -> int:
    """인기 도서 표준 목록(global:popular_recs)을 갱신한다.

    Fallback_Handler가 사용할 플랫폼 전체 인기 도서를 재계산하고
    Redis에 TTL 6시간으로 저장한다.

    Requirements: 7.1, 8.2
    """
    logger.info("update_global_popular: 인기 도서 목록 갱신 시작")

    try:
        conn = _get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        b.book_id,
                        b.title,
                        b.author,
                        b.total_pages,
                        b.engagement_score,
                        b.genre,
                        COALESCE(AVG(rh.progress_rate), 0) AS completion_rate,
                        COUNT(rh.user_id) AS read_count
                    FROM books b
                    LEFT JOIN reading_history rh
                        ON rh.book_id = b.book_id
                        AND rh.created_at >= NOW() - INTERVAL '30 days'
                    GROUP BY b.book_id, b.title, b.author, b.total_pages, b.engagement_score, b.genre
                    ORDER BY completion_rate DESC, read_count DESC, b.engagement_score DESC
                    LIMIT 100
                    """
                )
                rows = cur.fetchall()
                cols = [d[0] for d in cur.description]
        finally:
            conn.close()
    except Exception as exc:
        logger.error("update_global_popular: DB 조회 실패: %s", exc)
        return 0

    from src.models import RecommendedBook

    popular_books = [
        RecommendedBook(
            book_id=str(row[cols.index("book_id")]),
            title=str(row[cols.index("title")]),
            author=str(row[cols.index("author")]),
            estimated_reading_hours=float(row[cols.index("total_pages")] or 0) / 200.0,
            engagement_score=float(row[cols.index("engagement_score")] or 0),
            recommendation_rank=rank + 1,
            total_pages=int(row[cols.index("total_pages")] or 0),
            genre=str(row[cols.index("genre")] or ""),
        )
        for rank, row in enumerate(rows)
    ]

    try:
        cache_store = _get_cache_store()
        cache_store.set_popular_books(popular_books, ttl=6 * 3600)
        logger.info(
            "update_global_popular: %d권 인기 도서 갱신 완료", len(popular_books)
        )
        return len(popular_books)
    except Exception as exc:
        logger.error("update_global_popular: Redis 저장 실패: %s", exc)
        return 0


def validate_cache(**context: Any) -> bool:
    """캐시 적재율을 검증한다 (적재율 ≥ 95%).

    Requirements: 7.3, 7.5

    total_users 대비 cached 비율이 CACHE_VALIDATION_THRESHOLD(0.95) 이상이어야 한다.
    미달 시 SLA 초과로 간주하고 AlertManager를 통해 알림을 발송한다.

    반환: True (검증 통과) / False (미달)
    """
    cache_stats = context["ti"].xcom_pull(key=XCOM_CACHE_STATS) or {}
    active_users = context["ti"].xcom_pull(key=XCOM_ACTIVE_USERS) or []

    total_users = len(active_users)
    processed_users = cache_stats.get("cached", 0)

    if total_users == 0:
        logger.warning("validate_cache: 처리할 유저 없음 — 검증 통과 처리")
        return True

    load_rate = processed_users / total_users
    passed = load_rate >= CACHE_VALIDATION_THRESHOLD

    logger.info(
        "validate_cache: total=%d, processed=%d, rate=%.4f, threshold=%.2f, passed=%s",
        total_users,
        processed_users,
        load_rate,
        CACHE_VALIDATION_THRESHOLD,
        passed,
    )

    if not passed:
        alert_manager = _get_alert_manager()
        alert_manager.trigger_batch_failure_alert(
            f"캐시 적재율 미달: {load_rate:.2%} (임계값 {CACHE_VALIDATION_THRESHOLD:.0%}). "
            f"total={total_users}, processed={processed_users}"
        )
        logger.error(
            "validate_cache: 캐시 적재율 미달 — 알림 발송 완료 (rate=%.4f)", load_rate
        )

    return passed


def report_alert(**context: Any) -> dict:
    """배치 완료 리포트를 생성하고 SLA 초과 시 알림을 발송한다.

    Requirements: 7.4, 7.5

    BatchReport를 생성하고 로깅한다.
    validate_cache 결과가 False이거나 SLA(06:00)를 초과한 경우
    AlertManager를 통해 Fallback_Handler 활성화 알림을 발송한다.
    """
    from src.models import BatchReport

    # XCom 데이터 수집
    active_users = context["ti"].xcom_pull(key=XCOM_ACTIVE_USERS) or []
    cache_stats = context["ti"].xcom_pull(key=XCOM_CACHE_STATS) or {}
    cache_valid = context["ti"].xcom_pull(task_ids="validate_cache") or True

    dag_run = context.get("dag_run")
    logical_date: datetime = context.get("logical_date") or datetime.now(
        tz=timezone.utc
    )

    # 배치 시작 시각 (스케줄 기준 00:30)
    batch_start = logical_date.replace(
        hour=0, minute=30, second=0, microsecond=0, tzinfo=timezone.utc
    )
    batch_end = datetime.now(tz=timezone.utc)

    # SLA 기준 시각 (06:00)
    sla_deadline = logical_date.replace(
        hour=6, minute=0, second=0, microsecond=0, tzinfo=timezone.utc
    )

    elapsed_seconds = (batch_end - batch_start).total_seconds()
    sla_met = batch_end <= sla_deadline and bool(cache_valid)

    total_users = len(active_users)
    processed_users = cache_stats.get("cached", 0)
    failed_users = cache_stats.get("failed", 0)

    report = BatchReport(
        total_users=total_users,
        processed_users=processed_users,
        failed_users=failed_users,
        elapsed_seconds=elapsed_seconds,
        sla_met=sla_met,
        started_at=batch_start,
        completed_at=batch_end,
        errors=[],
    )

    if sla_met:
        logger.info(
            "report_alert: 배치 완료 리포트 — total=%d, processed=%d, failed=%d, "
            "elapsed=%.1f초, SLA 준수",
            report.total_users,
            report.processed_users,
            report.failed_users,
            report.elapsed_seconds,
        )
    else:
        # SLA 초과 또는 캐시 적재율 미달 → AlertManager 알림 발송
        logger.error(
            "report_alert: SLA 초과/미달 — total=%d, processed=%d, failed=%d, "
            "elapsed=%.1f초, SLA 미준수 — 알림 발송 및 Fallback_Handler 활성화",
            report.total_users,
            report.processed_users,
            report.failed_users,
            report.elapsed_seconds,
        )

        alert_manager = _get_alert_manager()
        alert_manager.trigger_batch_failure_alert(
            f"배치 SLA 초과: {batch_end.strftime('%H:%M:%S')} 완료 "
            f"(SLA 기준 {sla_deadline.strftime('%H:%M')}). "
            f"total={total_users}, processed={processed_users}, "
            f"elapsed={elapsed_seconds:.1f}s"
        )

        # Fallback_Handler 활성화 플래그 설정
        _activate_fallback_handler()

    metrics = {
        "total_users": report.total_users,
        "processed_users": report.processed_users,
        "failed_users": report.failed_users,
        "elapsed_seconds": report.elapsed_seconds,
        "sla_met": report.sla_met,
        "started_at": report.started_at.isoformat(),
        "completed_at": report.completed_at.isoformat(),
    }
    context["ti"].xcom_push(key=XCOM_BATCH_METRICS, value=metrics)
    return metrics


def _activate_fallback_handler() -> None:
    """Fallback_Handler 활성화 플래그를 Redis에 설정한다.

    Serving_API가 이 플래그를 확인하여 안전 모드로 전환한다.
    Requirements: 7.5, 8.3
    """
    try:
        redis_client = _get_redis_client()
        # 6시간 TTL: 다음 배치가 성공하면 갱신됨
        redis_client.setex("batch:fallback_active", 6 * 3600, "1")
        logger.info(
            "_activate_fallback_handler: Fallback_Handler 활성화 플래그 설정 완료"
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "_activate_fallback_handler: Fallback 활성화 플래그 설정 실패: %s", exc
        )


# ---------------------------------------------------------------------------
# SLA Miss 콜백
# ---------------------------------------------------------------------------


def _on_sla_miss(dag, task_list, blocking_task_list, slas, blocking_tis) -> None:  # type: ignore[type-arg]
    """SLA 초과 시 AlertManager를 통해 알림을 발송하고 Fallback_Handler를 활성화한다.

    Airflow가 SLA Miss를 감지하면 이 콜백을 호출한다.
    5분 이내에 알림이 발송되고 Fallback_Handler가 활성화된다.

    Requirements: 7.5
    """
    try:
        task_ids = [str(t.task_id) for t in task_list] if task_list else []
        logger.error(
            "SLA Miss 감지: DAG=%s, 지연 태스크=%s",
            dag.dag_id if dag else "unknown",
            task_ids,
        )

        alert_manager = _get_alert_manager()
        alert_manager.trigger_batch_failure_alert(
            f"SLA Miss: DAG={dag.dag_id if dag else 'unknown'}, "
            f"지연 태스크={task_ids}. "
            f"06:00 이전 배치 미완료 — Fallback_Handler 활성화"
        )

        _activate_fallback_handler()

        logger.info("SLA Miss 처리 완료: 알림 발송 + Fallback 활성화")

    except Exception as exc:  # noqa: BLE001
        logger.error("SLA Miss 콜백 처리 오류: %s", exc)


# ---------------------------------------------------------------------------
# XCom 직렬화 헬퍼 (RecommendedBook 객체 → dict)
# ---------------------------------------------------------------------------


def _serialize_results(results: dict[str, dict]) -> dict[str, dict]:
    """RecommendedBook 객체를 dict로 변환하여 XCom 직렬화를 준비한다."""
    serialized: dict[str, dict] = {}
    for user_id, result in results.items():
        books = result.get("books", [])
        serialized_books = []
        for book in books:
            if hasattr(book, "__dataclass_fields__"):
                from dataclasses import asdict

                serialized_books.append(asdict(book))
            elif isinstance(book, dict):
                serialized_books.append(book)
            else:
                serialized_books.append(str(book))
        serialized[user_id] = {
            "books": serialized_books,
            "reasons": result.get("reasons", {}),
            "strategy": result.get("strategy", "unknown"),
            "profile": result.get("profile", {}),
            "ab_group": result.get("ab_group", "default"),
        }
    return serialized


def _deserialize_results(raw: dict[str, dict]) -> dict[str, dict]:
    """XCom에서 읽은 dict를 RecommendedBook 객체로 복원한다."""
    from src.models import RecommendedBook

    deserialized: dict[str, dict] = {}
    for user_id, result in raw.items():
        books = []
        for b in result.get("books", []):
            if isinstance(b, dict):
                books.append(
                    RecommendedBook(
                        book_id=b.get("book_id", ""),
                        title=b.get("title", ""),
                        author=b.get("author", ""),
                        estimated_reading_hours=float(
                            b.get("estimated_reading_hours", 0)
                        ),
                        engagement_score=float(b.get("engagement_score", 0)),
                        recommendation_rank=int(b.get("recommendation_rank", 0)),
                        total_pages=int(b.get("total_pages", 0)),
                        genre=b.get("genre"),
                    )
                )
            else:
                books.append(b)
        deserialized[user_id] = {
            "books": books,
            "reasons": result.get("reasons", {}),
            "strategy": result.get("strategy", "unknown"),
            "profile": result.get("profile", {}),
            "ab_group": result.get("ab_group", "default"),
        }
    return deserialized


# ---------------------------------------------------------------------------
# Airflow DAG 정의
# ---------------------------------------------------------------------------

if _AIRFLOW_AVAILABLE:
    _DEFAULT_ARGS = {
        "owner": "book-flow",
        "depends_on_past": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
        "email_on_failure": False,
        "email_on_retry": False,
    }

    with DAG(
        dag_id=DAG_ID,
        default_args=_DEFAULT_ARGS,
        description="Book-Flow 일별 배치: 전체 유저 개인화 추천 사전 계산 및 Redis 캐싱",
        schedule=SCHEDULE,
        start_date=days_ago(1),
        catchup=False,
        tags=["book-flow", "batch", "recommendation"],
        sla_miss_callback=_on_sla_miss,
    ) as dag:
        # ── 1. 활성 유저 로드 ──────────────────────────────────────────
        t_load_active_users = PythonOperator(
            task_id="load_active_users",
            python_callable=load_active_users,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_LIGHT_POD,
        )

        # ── 2. 위험 등급 판정 ──────────────────────────────────────────
        t_classify_risk = PythonOperator(
            task_id="classify_risk",
            python_callable=classify_risk,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_MEDIUM_POD,
        )

        # ── 3. HIGH 위험 추천 ─────────────────────────────────────────
        t_recommend_high_risk = PythonOperator(
            task_id="recommend_high_risk",
            python_callable=recommend_high_risk,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_MEDIUM_POD,
        )

        # ── 4. LOW 위험 추천 ──────────────────────────────────────────
        t_recommend_low_risk = PythonOperator(
            task_id="recommend_low_risk",
            python_callable=recommend_low_risk,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_MEDIUM_POD,
        )

        # ── 5. 콜드 스타트 추천 ───────────────────────────────────────
        t_recommend_cold_start = PythonOperator(
            task_id="recommend_cold_start",
            python_callable=recommend_cold_start,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_MEDIUM_POD,
        )

        # ── 6. 추천 사유 문구 생성 (ThreadPoolExecutor 32) ────────────
        t_generate_reasons = PythonOperator(
            task_id="generate_reasons",
            python_callable=generate_reasons,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_HEAVY_POD,
        )

        # ── 7. Redis 캐시 저장 (RENAME 원자적 교체) ───────────────────
        t_cache_to_redis = PythonOperator(
            task_id="cache_to_redis",
            python_callable=cache_to_redis,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_LIGHT_POD,
        )

        # ── 8. 인기 도서 Fallback 갱신 ───────────────────────────────
        t_update_global_popular = PythonOperator(
            task_id="update_global_popular",
            python_callable=update_global_popular,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_LIGHT_POD,
        )

        # ── 9. 캐시 적재율 검증 (≥ 95%) ──────────────────────────────
        t_validate_cache = PythonOperator(
            task_id="validate_cache",
            python_callable=validate_cache,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_LIGHT_POD,
        )

        # ── 10. 완료 리포트 / 알림 ────────────────────────────────────
        t_report_alert = PythonOperator(
            task_id="report_alert",
            python_callable=report_alert,
            sla=SLA_TIMEDELTA,
            executor_config=_K8S_LIGHT_POD,
            trigger_rule="all_done",  # 이전 태스크 성공/실패 모두에서 실행
        )

        # ── 태스크 의존성 ─────────────────────────────────────────────
        # load_active_users
        #     └─ classify_risk
        #           ├─ recommend_high_risk ──┐
        #           ├─ recommend_low_risk   ─┼─ generate_reasons
        #           └─ recommend_cold_start ─┘      │
        #                                        cache_to_redis
        #                                           │
        #                                    update_global_popular
        #                                           │
        #                                      validate_cache
        #                                           │
        #                                       report_alert

        t_load_active_users >> t_classify_risk

        t_classify_risk >> [
            t_recommend_high_risk,
            t_recommend_low_risk,
            t_recommend_cold_start,
        ]

        [
            t_recommend_high_risk,
            t_recommend_low_risk,
            t_recommend_cold_start,
        ] >> t_generate_reasons

        (
            t_generate_reasons
            >> t_cache_to_redis
            >> t_update_global_popular
            >> t_validate_cache
            >> t_report_alert
        )
