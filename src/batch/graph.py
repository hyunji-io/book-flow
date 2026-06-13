"""LangGraph 추천 상태 머신 (Batch_Processor 오케스트레이션).

유저별 추천 분기(콜드 스타트 / HIGH / LOW / Fallback)를 명시적 상태 다이어그램으로
표현하여 테스트 가능성과 확장성을 확보한다.

Requirements: 3.1, 3.2, 3.3, 6.1, 6.2, 6.3

노드 흐름:
    load_profile
        ↓ (success)              ↓ (error → fallback_route)
    check_cold_start         fallback_route
        ↓ (not cold)
    classify_risk
        ↓ HIGH                   ↓ LOW             ↓ (cold start)
    high_risk_recommend  low_risk_recommend  cold_start_recommend
        ↓                        ↓                  ↓
                         rerank (HIGH/LOW only)
                                 ↓
                         generate_reasons
                                 ↓
                         cache_result
                                 ↓ (END)
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import StateGraph

from src.models import (
    RecommendedBook,
    RecommendationResult,
    RiskAssessment,
    RiskLevel,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 상태 스키마
# ---------------------------------------------------------------------------

END = "__end__"


class RecommendationState(TypedDict, total=False):
    """LangGraph 노드 간 공유 상태.

    Attributes:
        user_id: 추천 대상 유저 식별자 (필수).
        profile: 유저 프로파일 dict. load_profile 노드가 채운다.
        risk_assessment: RiskAssessment 객체. classify_risk 노드가 채운다.
        books: 추천 도서 목록. 각 recommend 노드 및 rerank 노드가 채운다.
        reasons: book_id → 추천 사유 문구. generate_reasons 노드가 채운다.
        strategy: 추천 전략 문자열 ("high_risk" | "low_risk" | "cold_start" | "fallback").
        error: 오류 발생 시 사유 문자열. fallback_route 노드가 읽는다.
        is_cold_start: 콜드 스타트 여부. check_cold_start 노드가 채운다.
    """

    user_id: str
    profile: Optional[dict]
    risk_assessment: Optional[RiskAssessment]
    books: list[RecommendedBook]
    reasons: dict[str, str]
    strategy: Optional[str]
    error: Optional[str]
    is_cold_start: Optional[bool]


# ---------------------------------------------------------------------------
# 노드 팩토리 함수 (의존성 주입을 클로저로 처리)
# ---------------------------------------------------------------------------


def make_load_profile_node(
    profile_fetcher: Callable[[str], dict],
) -> Callable[[RecommendationState], dict]:
    """load_profile 노드를 생성한다.

    유저 프로파일을 조회하여 상태에 저장한다.
    실패 시 error 필드를 설정한다.

    Args:
        profile_fetcher: user_id → profile dict 반환 callable.

    Returns:
        노드 함수 (state → partial state update dict).
    """

    def load_profile(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        try:
            profile = profile_fetcher(user_id)
            logger.debug("load_profile: user_id=%s 프로파일 로드 완료", user_id)
            return {"profile": profile, "error": None}
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "load_profile: user_id=%s 프로파일 로드 실패: %r", user_id, exc
            )
            return {"profile": None, "error": f"프로파일 로드 실패: {exc!r}"}

    return load_profile


def make_check_cold_start_node(
    cold_start_threshold: int = 3,
) -> Callable[[RecommendationState], dict]:
    """check_cold_start 노드를 생성한다.

    프로파일의 read_books_total이 임계값 미만이면 콜드 스타트로 판정한다.

    Args:
        cold_start_threshold: 콜드 스타트 경계값 (기본 3).

    Returns:
        노드 함수.
    """

    def check_cold_start(state: RecommendationState) -> dict:
        profile = state.get("profile") or {}
        read_books_total = int(profile.get("read_books_total", 0))
        is_cold_start = read_books_total < cold_start_threshold
        logger.debug(
            "check_cold_start: read_books_total=%d, is_cold_start=%s",
            read_books_total,
            is_cold_start,
        )
        return {"is_cold_start": is_cold_start}

    return check_cold_start


def make_classify_risk_node(
    risk_classifier: Any,
) -> Callable[[RecommendationState], dict]:
    """classify_risk 노드를 생성한다.

    RiskClassifier를 사용하여 유저 위험 등급을 판정한다.

    Args:
        risk_classifier: RiskClassifier 인스턴스 (classify 메서드 보유).

    Returns:
        노드 함수.
    """

    def classify_risk(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        try:
            assessment = risk_classifier.classify(user_id)
            logger.debug(
                "classify_risk: user_id=%s risk_level=%s",
                user_id,
                assessment.risk_level,
            )
            return {"risk_assessment": assessment}
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "classify_risk: user_id=%s 위험 등급 판정 실패: %r", user_id, exc
            )
            # 실패 시 LOW 기본값 유지 (RiskClassifier 자체가 흡수하지만 안전망 추가)
            from datetime import datetime, timezone

            fallback_assessment = RiskAssessment(
                user_id=user_id,
                risk_level=RiskLevel.LOW,
                completed_books_last_30d=0,
                subscription_months=0,
                assessed_at=datetime.now(tz=timezone.utc),
                fallback_reason=f"위험 등급 판정 실패: {exc!r}",
            )
            return {"risk_assessment": fallback_assessment}

    return classify_risk


def make_high_risk_recommend_node(
    recommendation_engine: Any,
) -> Callable[[RecommendationState], dict]:
    """high_risk_recommend 노드를 생성한다.

    HIGH 위험 유저를 위한 완독 가능 분량 기반 추천을 수행한다.

    Args:
        recommendation_engine: RecommendationEngine 인스턴스.

    Returns:
        노드 함수.
    """

    def high_risk_recommend(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        profile = state.get("profile") or {}
        risk_assessment = state.get("risk_assessment")

        try:
            books = recommendation_engine._recommend_high_risk(user_id, profile)
            logger.debug(
                "high_risk_recommend: user_id=%s books_count=%d",
                user_id,
                len(books),
            )
            return {"books": books, "strategy": "high_risk"}
        except Exception as exc:  # noqa: BLE001
            logger.error("high_risk_recommend: user_id=%s 실패: %r", user_id, exc)
            return {"books": [], "strategy": "high_risk", "error": str(exc)}

    return high_risk_recommend


def make_low_risk_recommend_node(
    recommendation_engine: Any,
) -> Callable[[RecommendationState], dict]:
    """low_risk_recommend 노드를 생성한다.

    LOW 위험 유저를 위한 선호 기반 탐색적 추천을 수행한다.

    Args:
        recommendation_engine: RecommendationEngine 인스턴스.

    Returns:
        노드 함수.
    """

    def low_risk_recommend(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        profile = state.get("profile") or {}

        try:
            books = recommendation_engine._recommend_low_risk(user_id, profile)
            logger.debug(
                "low_risk_recommend: user_id=%s books_count=%d",
                user_id,
                len(books),
            )
            return {"books": books, "strategy": "low_risk"}
        except Exception as exc:  # noqa: BLE001
            logger.error("low_risk_recommend: user_id=%s 실패: %r", user_id, exc)
            return {"books": [], "strategy": "low_risk", "error": str(exc)}

    return low_risk_recommend


def make_cold_start_recommend_node(
    recommendation_engine: Any,
) -> Callable[[RecommendationState], dict]:
    """cold_start_recommend 노드를 생성한다.

    콜드 스타트 유저를 위한 관심 장르 + 인기 도서 기반 추천을 수행한다.

    Args:
        recommendation_engine: RecommendationEngine 인스턴스.

    Returns:
        노드 함수.
    """

    def cold_start_recommend(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        profile = state.get("profile") or {}

        try:
            books = recommendation_engine._recommend_cold_start(user_id, profile)
            logger.debug(
                "cold_start_recommend: user_id=%s books_count=%d",
                user_id,
                len(books),
            )
            return {"books": books, "strategy": "cold_start"}
        except Exception as exc:  # noqa: BLE001
            logger.error("cold_start_recommend: user_id=%s 실패: %r", user_id, exc)
            return {"books": [], "strategy": "cold_start", "error": str(exc)}

    return cold_start_recommend


def make_rerank_node(
    recommendation_engine: Any,
) -> Callable[[RecommendationState], dict]:
    """rerank 노드를 생성한다.

    HIGH/LOW 위험 유저 추천 결과에 리랭킹을 적용한다.
    cold_start 전략은 이미 diversity 필터를 거쳤으므로 이 노드를 건너뛴다.

    Args:
        recommendation_engine: RecommendationEngine 인스턴스 (가중치 결정용).

    Returns:
        노드 함수.
    """
    from src.recommendation.diversity import apply_diversity_filter
    from src.recommendation.reranking import (
        HIGH_RISK_WEIGHTS,
        LOW_RISK_WEIGHTS,
        rerank_score,
    )

    def rerank(state: RecommendationState) -> dict:
        books = state.get("books") or []
        strategy = state.get("strategy")
        profile = state.get("profile") or {}

        if not books:
            logger.debug("rerank: 도서 목록이 비어 있어 리랭킹 건너뜀")
            return {"books": []}

        # cold_start는 이미 처리됨 → 재랭킹 없이 그대로 반환
        if strategy == "cold_start":
            return {"books": books}

        weights = HIGH_RISK_WEIGHTS if strategy == "high_risk" else LOW_RISK_WEIGHTS

        try:
            scored = sorted(
                books,
                key=lambda b: rerank_score(b, profile, weights),
                reverse=True,
            )
            reranked = apply_diversity_filter(scored[:20], max_results=10)
            logger.debug("rerank: strategy=%s, final_count=%d", strategy, len(reranked))
            return {"books": reranked}
        except Exception as exc:  # noqa: BLE001
            logger.error("rerank: 리랭킹 실패: %r", exc)
            return {"books": books}  # 실패 시 원본 목록 유지

    return rerank


def make_generate_reasons_node(
    reason_generator: Any,
) -> Callable[[RecommendationState], dict]:
    """generate_reasons 노드를 생성한다.

    추천 도서 목록에 대해 LLM 기반 추천 사유 문구를 생성한다.

    Args:
        reason_generator: ReasonGenerator 인스턴스 (generate 메서드 보유).
                          None이면 규칙 기반 기본 문구를 사용한다.

    Returns:
        노드 함수.
    """

    def generate_reasons(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        books = state.get("books") or []
        profile = state.get("profile") or {}

        if not books:
            return {"reasons": {}}

        reasons: dict[str, str] = {}

        for book in books:
            try:
                if reason_generator is not None:
                    reason = reason_generator.generate(user_id, profile, book)
                else:
                    # reason_generator가 없는 경우 기본 문구 사용
                    reason = _default_reason(profile, book)
                reasons[book.book_id] = reason
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "generate_reasons: book_id=%s 사유 생성 실패 (기본 문구 사용): %r",
                    book.book_id,
                    exc,
                )
                reasons[book.book_id] = _default_reason(profile, book)

        logger.debug(
            "generate_reasons: user_id=%s, reasons_count=%d", user_id, len(reasons)
        )
        return {"reasons": reasons}

    return generate_reasons


def _default_reason(profile: dict, book: RecommendedBook) -> str:
    """규칙 기반 기본 추천 사유 문구를 생성한다.

    HIGH 유저: "{total_pages}쪽 분량으로 읽기 좋아요."
    LOW 유저 (장르 있음): "{genre} 장르 팬이라면 좋아하실 거예요."
    기타: "많은 독자들이 즐겨 읽은 책이에요."
    """
    strategy = profile.get("risk_level", "LOW")
    if strategy == "HIGH" or profile.get("strategy") == "high_risk":
        pages = book.total_pages or int(book.estimated_reading_hours * 200)
        return f"{pages}쪽 분량으로 읽기 좋아요."

    if book.genre:
        return f"{book.genre} 장르 팬이라면 좋아하실 거예요."

    return "많은 독자들이 즐겨 읽은 책이에요."


def make_fallback_route_node(
    fallback_handler: Any,
) -> Callable[[RecommendationState], dict]:
    """fallback_route 노드를 생성한다.

    프로파일 로드 실패 또는 추천 결과 없음 시 Fallback_Handler에 위임한다.

    Args:
        fallback_handler: FallbackHandler 인스턴스 (handle 메서드 보유).
                          None이면 빈 결과를 반환한다.

    Returns:
        노드 함수.
    """

    def fallback_route(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        error = state.get("error", "알 수 없는 오류")
        logger.warning("fallback_route: user_id=%s, error=%s", user_id, error)

        fallback_books: list[RecommendedBook] = []

        if fallback_handler is not None:
            try:
                result = fallback_handler.handle(user_id, "RECOMMENDATION_FAILURE")
                if hasattr(result, "books") and result.books:
                    fallback_books = result.books
            except Exception as exc:  # noqa: BLE001
                logger.error("fallback_route: FallbackHandler도 실패: %r", exc)

        return {
            "books": fallback_books,
            "strategy": "fallback",
            "reasons": {},
        }

    return fallback_route


def make_cache_result_node(
    cache_store: Any,
) -> Callable[[RecommendationState], dict]:
    """cache_result 노드를 생성한다.

    추천 결과와 사유 문구를 Redis 캐시에 저장한다.

    Args:
        cache_store: CacheStore 인스턴스 (set 메서드 보유).
                     None이면 캐시 저장을 건너뛴다.

    Returns:
        노드 함수.
    """

    def cache_result(state: RecommendationState) -> dict:
        user_id = state["user_id"]
        books = state.get("books") or []
        reasons = state.get("reasons") or {}
        strategy = state.get("strategy", "unknown")
        risk_assessment = state.get("risk_assessment")

        if not books:
            logger.debug("cache_result: 도서 목록 비어 있어 캐시 저장 건너뜀")
            # LangGraph requires at least one field write — keep existing books value
            return {"books": books}

        if cache_store is None:
            logger.debug("cache_result: cache_store 없음 — 캐시 저장 건너뜀")
            return {"books": books}

        try:
            from datetime import datetime, timedelta, timezone

            from src.models import (
                CachedRecommendation,
                RecommendationResult,
                RiskLevel,
            )

            risk_level = (
                risk_assessment.risk_level if risk_assessment else RiskLevel.LOW
            )

            result = RecommendationResult(
                user_id=user_id,
                risk_level=risk_level,
                strategy=strategy,
                books=books,
                generated_at=datetime.now(tz=timezone.utc),
            )

            now = datetime.now(tz=timezone.utc)
            cached = CachedRecommendation(
                user_id=user_id,
                result=result,
                reasons=reasons,
                ab_group="default",  # LLM_Router A/B 그룹 (추후 상태에서 주입)
                cached_at=now,
                expires_at=now + timedelta(hours=36),
            )

            cache_store.set(user_id, cached, ttl_seconds=36 * 3600)
            logger.debug(
                "cache_result: user_id=%s 캐시 저장 완료 (strategy=%s)",
                user_id,
                strategy,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("cache_result: user_id=%s 캐시 저장 실패: %r", user_id, exc)

        # LangGraph requires at least one state field write
        return {"books": books}

    return cache_result


# ---------------------------------------------------------------------------
# 조건부 엣지 라우터
# ---------------------------------------------------------------------------


def route_after_load_profile(state: RecommendationState) -> str:
    """load_profile 이후 분기 결정.

    프로파일 로드 실패(error 존재) → fallback_route
    성공 → check_cold_start
    """
    if state.get("error"):
        return "fallback_route"
    return "check_cold_start"


def route_after_check_cold_start(state: RecommendationState) -> str:
    """check_cold_start 이후 분기 결정.

    콜드 스타트 → cold_start_recommend
    아님 → classify_risk
    """
    if state.get("is_cold_start"):
        return "cold_start_recommend"
    return "classify_risk"


def route_after_classify_risk(state: RecommendationState) -> str:
    """classify_risk 이후 분기 결정.

    HIGH → high_risk_recommend
    LOW → low_risk_recommend
    """
    risk_assessment = state.get("risk_assessment")
    if risk_assessment and risk_assessment.risk_level == RiskLevel.HIGH:
        return "high_risk_recommend"
    return "low_risk_recommend"


def route_after_recommend(state: RecommendationState) -> str:
    """추천 노드 이후 분기 결정.

    도서 목록이 비어 있으면 → fallback_route
    아니면 → rerank
    """
    books = state.get("books") or []
    if not books:
        return "fallback_route"
    return "rerank"


def route_after_fallback(state: RecommendationState) -> str:
    """fallback_route 이후 분기 결정.

    항상 generate_reasons로 진행 (fallback 사유도 생성 시도)
    """
    return "generate_reasons"


# ---------------------------------------------------------------------------
# 그래프 빌더
# ---------------------------------------------------------------------------


def build_recommendation_graph(
    profile_fetcher: Callable[[str], dict],
    risk_classifier: Any,
    recommendation_engine: Any,
    reason_generator: Optional[Any] = None,
    fallback_handler: Optional[Any] = None,
    cache_store: Optional[Any] = None,
    cold_start_threshold: int = 3,
) -> Any:
    """컴파일된 LangGraph 추천 상태 머신을 빌드하고 반환한다.

    10개 노드와 조건부 엣지를 구성하여 유저별 추천 분기를 명시적 상태 다이어그램으로
    표현한다.

    Args:
        profile_fetcher: user_id → profile dict callable.
        risk_classifier: RiskClassifier 인스턴스.
        recommendation_engine: RecommendationEngine 인스턴스.
        reason_generator: ReasonGenerator 인스턴스 (None이면 규칙 기반 대체).
        fallback_handler: FallbackHandler 인스턴스 (None이면 빈 목록 반환).
        cache_store: CacheStore 인스턴스 (None이면 캐시 저장 생략).
        cold_start_threshold: 콜드 스타트 경계값 (기본 3).

    Returns:
        컴파일된 LangGraph CompiledGraph 객체.
        `.invoke({"user_id": "..."})` 로 실행 가능.

    Usage:
        >>> graph = build_recommendation_graph(
        ...     profile_fetcher=my_fetcher,
        ...     risk_classifier=my_classifier,
        ...     recommendation_engine=my_engine,
        ... )
        >>> final_state = graph.invoke({"user_id": "user-001"})
        >>> final_state["books"]  # 최종 추천 도서 목록
        >>> final_state["reasons"]  # 추천 사유 dict
    """
    # 노드 함수 생성 (클로저로 의존성 주입)
    load_profile_fn = make_load_profile_node(profile_fetcher)
    check_cold_start_fn = make_check_cold_start_node(cold_start_threshold)
    classify_risk_fn = make_classify_risk_node(risk_classifier)
    high_risk_recommend_fn = make_high_risk_recommend_node(recommendation_engine)
    low_risk_recommend_fn = make_low_risk_recommend_node(recommendation_engine)
    cold_start_recommend_fn = make_cold_start_recommend_node(recommendation_engine)
    rerank_fn = make_rerank_node(recommendation_engine)
    generate_reasons_fn = make_generate_reasons_node(reason_generator)
    fallback_route_fn = make_fallback_route_node(fallback_handler)
    cache_result_fn = make_cache_result_node(cache_store)

    # StateGraph 생성
    graph = StateGraph(RecommendationState)

    # 노드 등록 (10개)
    graph.add_node("load_profile", load_profile_fn)
    graph.add_node("check_cold_start", check_cold_start_fn)
    graph.add_node("classify_risk", classify_risk_fn)
    graph.add_node("high_risk_recommend", high_risk_recommend_fn)
    graph.add_node("low_risk_recommend", low_risk_recommend_fn)
    graph.add_node("cold_start_recommend", cold_start_recommend_fn)
    graph.add_node("rerank", rerank_fn)
    graph.add_node("generate_reasons", generate_reasons_fn)
    graph.add_node("fallback_route", fallback_route_fn)
    graph.add_node("cache_result", cache_result_fn)

    # 진입점 설정
    graph.set_entry_point("load_profile")

    # 조건부 엣지: load_profile → (check_cold_start | fallback_route)
    graph.add_conditional_edges(
        "load_profile",
        route_after_load_profile,
        {
            "check_cold_start": "check_cold_start",
            "fallback_route": "fallback_route",
        },
    )

    # 조건부 엣지: check_cold_start → (classify_risk | cold_start_recommend)
    graph.add_conditional_edges(
        "check_cold_start",
        route_after_check_cold_start,
        {
            "classify_risk": "classify_risk",
            "cold_start_recommend": "cold_start_recommend",
        },
    )

    # 조건부 엣지: classify_risk → (high_risk_recommend | low_risk_recommend)
    graph.add_conditional_edges(
        "classify_risk",
        route_after_classify_risk,
        {
            "high_risk_recommend": "high_risk_recommend",
            "low_risk_recommend": "low_risk_recommend",
        },
    )

    # 조건부 엣지: high_risk_recommend → (rerank | fallback_route)
    graph.add_conditional_edges(
        "high_risk_recommend",
        route_after_recommend,
        {
            "rerank": "rerank",
            "fallback_route": "fallback_route",
        },
    )

    # 조건부 엣지: low_risk_recommend → (rerank | fallback_route)
    graph.add_conditional_edges(
        "low_risk_recommend",
        route_after_recommend,
        {
            "rerank": "rerank",
            "fallback_route": "fallback_route",
        },
    )

    # 조건부 엣지: cold_start_recommend → (rerank | fallback_route)
    graph.add_conditional_edges(
        "cold_start_recommend",
        route_after_recommend,
        {
            "rerank": "rerank",
            "fallback_route": "fallback_route",
        },
    )

    # fallback_route → generate_reasons (항상)
    graph.add_conditional_edges(
        "fallback_route",
        route_after_fallback,
        {
            "generate_reasons": "generate_reasons",
        },
    )

    # 직선 엣지: rerank → generate_reasons → cache_result → END
    graph.add_edge("rerank", "generate_reasons")
    graph.add_edge("generate_reasons", "cache_result")
    graph.set_finish_point("cache_result")

    return graph.compile()
