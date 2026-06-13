"""Property 10: 유저 그룹 배정의 결정론적 일관성 및 비율 수렴.

Hypothesis Property-Based 테스트.

**Validates: Requirements 5.1, 5.2, 5.3**
"""

from __future__ import annotations

from unittest.mock import MagicMock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.llm.client import LLMClient
from src.llm.router import ABTestConfig, LLMRouter


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------


def _make_mock_client(name: str = "mock") -> MagicMock:
    mock = MagicMock(spec=LLMClient)
    mock.__class__.__name__ = name
    return mock


def _make_50_50_router() -> tuple[LLMRouter, MagicMock, MagicMock]:
    exaone = _make_mock_client("ExaoneClient")
    llama = _make_mock_client("LlamaKoreanClient")
    config = ABTestConfig(group_ratios={"exaone": 0.5, "llama": 0.5})
    router = LLMRouter(clients={"exaone": exaone, "llama": llama}, config=config)
    return router, exaone, llama


# ---------------------------------------------------------------------------
# Property 1: 결정론적 일관성
# 동일 user_id → 항상 동일한 LLMClient 타입 반환
# **Validates: Requirements 5.1, 5.2**
# ---------------------------------------------------------------------------


@given(user_id=st.text(min_size=1))
@settings(max_examples=20)
def test_property_deterministic_consistency(user_id: str) -> None:
    """**Validates: Requirements 5.1, 5.2**

    동일 user_id로 get_client_for_user를 두 번 호출하면
    항상 동일한 LLMClient 타입(객체)이 반환된다.
    """
    router, _, _ = _make_50_50_router()

    first = router.get_client_for_user(user_id)
    second = router.get_client_for_user(user_id)

    assert type(first) is type(second), (
        f"user_id={user_id!r}: 첫 번째 호출={type(first).__name__}, "
        f"두 번째 호출={type(second).__name__} — 동일해야 합니다."
    )
    assert first is second, (
        f"user_id={user_id!r}: 동일 user_id에 대해 동일한 클라이언트 객체가 반환되어야 합니다."
    )


# ---------------------------------------------------------------------------
# Property 2: 분포 수렴
# N ≥ 1,000 user_id 집합에서 실제 배정 분포가 설정 비율 50:50에 ±5%p 이내
# **Validates: Requirements 5.1, 5.3**
# ---------------------------------------------------------------------------

# 1,000개의 고유 정수 기반 user_id를 생성하는 전략.
# st.text() unique 리스트 대신 st.integers()를 사용하여 생성 속도를 높인다.
_user_id_list_strategy = st.lists(
    st.integers(min_value=0, max_value=999_999),
    min_size=1000,
    max_size=1000,
    unique=True,
).map(lambda ids: [f"user-{i:06d}" for i in ids])


@given(user_ids=_user_id_list_strategy)
@settings(
    max_examples=20,
    suppress_health_check=[HealthCheck.too_slow],
)
def test_property_distribution_convergence(user_ids: list[str]) -> None:
    """**Validates: Requirements 5.1, 5.3**

    1,000개의 고유 user_id 집합에서 50:50 설정 기준
    실제 배정 분포가 ±5%p 이내로 수렴한다.
    """
    router, exaone_mock, llama_mock = _make_50_50_router()

    exaone_count = sum(
        1 for uid in user_ids if router.get_client_for_user(uid) is exaone_mock
    )
    llama_count = len(user_ids) - exaone_count

    n = len(user_ids)
    exaone_ratio = exaone_count / n
    llama_ratio = llama_count / n

    tolerance = 0.05

    assert abs(exaone_ratio - 0.5) <= tolerance, (
        f"ExaoneClient 배정 비율 {exaone_ratio:.3f}이 50% ±{tolerance * 100:.0f}%p "
        f"범위를 벗어납니다. (exaone={exaone_count}, llama={llama_count}, n={n})"
    )
    assert abs(llama_ratio - 0.5) <= tolerance, (
        f"LlamaKoreanClient 배정 비율 {llama_ratio:.3f}이 50% ±{tolerance * 100:.0f}%p "
        f"범위를 벗어납니다. (exaone={exaone_count}, llama={llama_count}, n={n})"
    )
