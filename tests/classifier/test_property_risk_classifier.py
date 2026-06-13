"""RiskClassifier Property-Based 테스트.

**Validates: Requirements 1.1, 1.2, 1.4**
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings, strategies as st

from src.classifier.risk_classifier import RiskClassifier, UserRiskData
from src.errors import RiskClassificationError
from src.models import RiskAssessment, RiskLevel


# ---------------------------------------------------------------------------
# 헬퍼: DB 호출을 직접 주어진 값으로 대체하는 fetcher 팩토리
# ---------------------------------------------------------------------------


def make_direct_fetcher(subscription_months: int, completed_books_last_30d: int):
    """DB 호출 없이 주어진 값을 그대로 반환하는 fetcher.

    classify()에 DB/네트워크 의존 없이 순수한 분류 로직만 검증하도록
    data_fetcher를 mock한다.
    """

    def fetcher(user_id: str) -> UserRiskData:
        return {
            "subscription_months": subscription_months,
            "completed_books_last_30d": completed_books_last_30d,
        }

    return fetcher


# ---------------------------------------------------------------------------
# 기대 등급 계산: 요구사항 기준 참조 구현 (oracle)
# ---------------------------------------------------------------------------


def expected_risk_level(
    subscription_months: int, completed_books_last_30d: int
) -> RiskLevel:
    """요구사항 1.2에서 직접 도출한 참조 구현(oracle).

    HIGH 조건: 3 <= subscription_months <= 6 AND completed_books_last_30d == 0
    그 외: LOW
    """
    if 3 <= subscription_months <= 6 and completed_books_last_30d == 0:
        return RiskLevel.HIGH
    return RiskLevel.LOW


# ---------------------------------------------------------------------------
# Property 1: 이탈 위험 등급 판정의 결정론적 정확성
# ---------------------------------------------------------------------------


@pytest.mark.pbt
@given(
    subscription_months=st.integers(min_value=0, max_value=120),
    completed_books_last_30d=st.integers(min_value=0, max_value=100),
)
@settings(max_examples=50)
def test_property_risk_classification_correctness(
    subscription_months: int,
    completed_books_last_30d: int,
) -> None:
    """Property 1a: 판정 결과가 요구사항 기준과 정확히 일치한다.

    **Validates: Requirements 1.1, 1.2**

    모든 (subscription_months, completed_books_last_30d) 조합에 대해:
    - classify()가 반환하는 RiskLevel이 oracle 함수와 동일해야 한다.
    - HIGH 조건: 3 ≤ subscription_months ≤ 6 AND completed_books_last_30d == 0
    - 그 외 모든 조합은 LOW여야 한다.
    """
    classifier = RiskClassifier(
        data_fetcher=make_direct_fetcher(subscription_months, completed_books_last_30d)
    )

    result = classifier.classify("test-user")

    assert isinstance(result, RiskAssessment), (
        "classify()는 항상 RiskAssessment를 반환해야 한다"
    )

    expected = expected_risk_level(subscription_months, completed_books_last_30d)
    assert result.risk_level == expected, (
        f"subscription_months={subscription_months}, "
        f"completed_books_last_30d={completed_books_last_30d} 일 때 "
        f"예상={expected.value}, 실제={result.risk_level.value}"
    )


@pytest.mark.pbt
@given(
    subscription_months=st.integers(min_value=0, max_value=120),
    completed_books_last_30d=st.integers(min_value=0, max_value=100),
    user_id=st.text(
        min_size=1,
        max_size=50,
        alphabet=st.characters(whitelist_categories=("L", "N")),
    ),
)
@settings(max_examples=50)
def test_property_risk_classification_deterministic(
    subscription_months: int,
    completed_books_last_30d: int,
    user_id: str,
) -> None:
    """Property 1b: 동일 입력에 항상 동일한 등급이 반환된다 (결정론적).

    **Validates: Requirements 1.1, 1.2**

    동일한 (subscription_months, completed_books_last_30d) 조합에 대해
    classify()를 두 번 호출하면 항상 동일한 RiskLevel이 반환되어야 한다.
    """
    fetcher = make_direct_fetcher(subscription_months, completed_books_last_30d)
    classifier = RiskClassifier(data_fetcher=fetcher)

    result_first = classifier.classify(user_id)
    result_second = classifier.classify(user_id)

    assert result_first.risk_level == result_second.risk_level, (
        f"동일 입력 subscription_months={subscription_months}, "
        f"completed_books_last_30d={completed_books_last_30d}, "
        f"user_id={user_id!r} 에 대해 두 번의 호출 결과가 달라서는 안 된다: "
        f"1차={result_first.risk_level.value}, 2차={result_second.risk_level.value}"
    )


# ---------------------------------------------------------------------------
# 전략(Strategy) 정의
# ---------------------------------------------------------------------------

# DB 레이어에서 발생할 수 있는 다양한 예외 타입 생성기
_exception_strategy = st.one_of(
    # 기본 내장 예외
    st.just(TimeoutError("DB 타임아웃")),
    st.just(ConnectionError("DB 연결 실패")),
    st.just(ConnectionResetError("연결 재설정")),
    st.just(ConnectionRefusedError("연결 거부")),
    st.just(ValueError("잘못된 데이터 형식")),
    st.just(KeyError("필수 키 누락")),
    st.just(TypeError("타입 불일치")),
    st.just(AttributeError("속성 없음")),
    st.just(RuntimeError("런타임 오류")),
    st.just(OSError("IO 오류")),
    st.just(MemoryError("메모리 부족")),
    st.just(OverflowError("오버플로우")),
    st.just(RiskClassificationError("위험 등급 분류 오류")),
    st.just(Exception("알 수 없는 일반 예외")),
    # 오류 메시지를 다양하게 생성
    st.text(min_size=0, max_size=200).map(lambda msg: Exception(msg)),
    st.text(min_size=1, max_size=100).map(lambda msg: TimeoutError(msg)),
    st.text(min_size=1, max_size=100).map(lambda msg: ConnectionError(msg)),
    st.text(min_size=1, max_size=100).map(lambda msg: ValueError(msg)),
    st.text(min_size=1, max_size=100).map(lambda msg: RiskClassificationError(msg)),
)

# 빈 응답 / None 반환 / 불완전한 dict 등 "나쁜 데이터" 생성기
_bad_data_strategy = st.one_of(
    # None 반환
    st.just(None),
    # 빈 dict
    st.just({}),
    # 필요한 키 중 하나만 있는 경우
    st.just({"subscription_months": 4}),
    st.just({"completed_books_last_30d": 0}),
    # 값이 None인 경우
    st.just({"subscription_months": None, "completed_books_last_30d": None}),
    # 값 타입이 잘못된 경우
    st.just({"subscription_months": "invalid", "completed_books_last_30d": "bad"}),
    # 완전히 다른 키 구조
    st.just({"wrong_key": 123}),
    st.just({"error": "not found"}),
)

# user_id 전략: 다양한 형식의 유저 ID
_user_id_strategy = st.one_of(
    st.uuids().map(str),
    st.text(
        min_size=1,
        max_size=50,
        alphabet=st.characters(
            whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_"
        ),
    ),
    st.just("user-001"),
    st.just(""),
    st.just("0"),
)


# ---------------------------------------------------------------------------
# Property 2: 데이터 조회 불가 시 안전 기본값 보장
# ---------------------------------------------------------------------------


@pytest.mark.pbt
class TestProperty2SafeFallbackOnDataRetrievalFailure:
    """Property 2: 데이터 조회 불가 시 안전 기본값 보장

    **Validates: Requirements 1.4**

    DB 타임아웃, 빈 응답, 예외 등 모든 실패 조건에서:
    - RiskLevel.LOW 가 반환된다
    - fallback_reason 이 None이 아니고 비어 있지 않다
    - HIGH 판정이나 예외 전파가 절대 발생하지 않는다
    """

    @given(
        exc=_exception_strategy,
        user_id=_user_id_strategy,
    )
    @settings(max_examples=30)
    def test_always_returns_low_on_any_exception(
        self, exc: Exception, user_id: str
    ) -> None:
        """임의의 예외 타입 발생 시 항상 LOW 반환, fallback_reason 비어 있지 않음.

        **Validates: Requirements 1.4**
        """

        def raising_fetcher(uid: str) -> UserRiskData:
            raise exc

        classifier = RiskClassifier(data_fetcher=raising_fetcher)
        result = classifier.classify(user_id)

        # 결과는 항상 반환되어야 한다 (예외 전파 없음)
        assert result is not None, "예외 발생 시에도 결과가 반환되어야 한다"

        # 항상 LOW여야 한다
        assert result.risk_level == RiskLevel.LOW, (
            f"예외 발생 시 항상 LOW여야 하지만 {result.risk_level}가 반환됨 "
            f"(예외: {type(exc).__name__}: {exc})"
        )

        # HIGH가 절대 반환되지 않아야 한다
        assert result.risk_level != RiskLevel.HIGH, (
            f"예외 발생 시 HIGH가 반환되어선 안 됨 (예외: {type(exc).__name__})"
        )

        # fallback_reason이 채워져 있어야 한다
        assert result.fallback_reason is not None, (
            f"예외 발생 시 fallback_reason이 None이면 안 됨 (예외: {type(exc).__name__})"
        )
        assert len(result.fallback_reason) > 0, (
            f"예외 발생 시 fallback_reason이 빈 문자열이면 안 됨 (예외: {type(exc).__name__})"
        )

    @given(
        bad_data=_bad_data_strategy,
        user_id=_user_id_strategy,
    )
    @settings(max_examples=20)
    def test_always_returns_low_on_bad_data(self, bad_data, user_id: str) -> None:
        """빈 응답, None, 불완전한 dict 반환 시 항상 LOW, fallback_reason 비어 있지 않음.

        **Validates: Requirements 1.4**
        """

        def bad_data_fetcher(uid: str) -> UserRiskData:
            return bad_data  # type: ignore[return-value]

        classifier = RiskClassifier(data_fetcher=bad_data_fetcher)
        result = classifier.classify(user_id)

        # 결과는 항상 반환되어야 한다
        assert result is not None, "비정상 데이터 반환 시에도 결과가 반환되어야 한다"

        # 항상 LOW여야 한다
        assert result.risk_level == RiskLevel.LOW, (
            f"비정상 데이터 반환 시 항상 LOW여야 하지만 {result.risk_level}가 반환됨 "
            f"(입력 데이터: {bad_data!r})"
        )

        # HIGH가 절대 반환되지 않아야 한다
        assert result.risk_level != RiskLevel.HIGH, (
            f"비정상 데이터 반환 시 HIGH가 반환되어선 안 됨 (데이터: {bad_data!r})"
        )

        # fallback_reason이 채워져 있어야 한다
        assert result.fallback_reason is not None, (
            f"비정상 데이터 반환 시 fallback_reason이 None이면 안 됨 (데이터: {bad_data!r})"
        )
        assert len(result.fallback_reason) > 0, (
            f"비정상 데이터 반환 시 fallback_reason이 빈 문자열이면 안 됨 (데이터: {bad_data!r})"
        )

    @given(
        exc=st.one_of(
            st.just(TimeoutError("쿼리 타임아웃")),
            st.just(ConnectionError("연결 끊김")),
            st.text(min_size=0, max_size=100).map(lambda msg: TimeoutError(msg)),
            st.text(min_size=0, max_size=100).map(lambda msg: ConnectionError(msg)),
        ),
        user_id=_user_id_strategy,
    )
    @settings(max_examples=20)
    def test_db_timeout_and_connection_errors_never_propagate(
        self, exc: Exception, user_id: str
    ) -> None:
        """DB 타임아웃 및 연결 오류는 절대 예외가 전파되지 않고 LOW를 반환한다.

        **Validates: Requirements 1.4**
        """

        def timeout_fetcher(uid: str) -> UserRiskData:
            raise exc

        classifier = RiskClassifier(data_fetcher=timeout_fetcher)

        # 어떠한 예외도 전파되지 않아야 한다
        try:
            result = classifier.classify(user_id)
        except Exception as propagated:  # noqa: BLE001
            pytest.fail(
                f"예외가 외부로 전파되어선 안 됨: {type(propagated).__name__}: {propagated} "
                f"(원래 예외: {type(exc).__name__}: {exc})"
            )

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is not None
        assert len(result.fallback_reason) > 0

    @given(user_id=_user_id_strategy)
    @settings(max_examples=10)
    def test_empty_dict_response_triggers_safe_fallback(self, user_id: str) -> None:
        """DB가 빈 dict를 반환하면 안전 기본값(LOW + fallback_reason)이 보장된다.

        **Validates: Requirements 1.4**
        """
        classifier = RiskClassifier(data_fetcher=lambda uid: {})  # type: ignore[arg-type]
        result = classifier.classify(user_id)

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is not None
        assert len(result.fallback_reason) > 0

    @given(user_id=_user_id_strategy)
    @settings(max_examples=10)
    def test_none_response_triggers_safe_fallback(self, user_id: str) -> None:
        """DB가 None을 반환하면 안전 기본값(LOW + fallback_reason)이 보장된다.

        **Validates: Requirements 1.4**
        """
        classifier = RiskClassifier(data_fetcher=lambda uid: None)  # type: ignore[return-value]
        result = classifier.classify(user_id)

        assert result.risk_level == RiskLevel.LOW
        assert result.fallback_reason is not None
        assert len(result.fallback_reason) > 0
