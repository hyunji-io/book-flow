"""LLMRouter 단위 테스트 및 Property-Based 테스트.

검증 대상:
- ABTestConfig 유효성 검사 및 YAML 로드
- LLMRouter.get_client_for_user() 결정론적 일관성
- 분포 수렴 (N≥1000 user_id → ±5%p 이내)
- register_client() 런타임 등록
- YAML 설정 파일 로드 → 라우터 생성

**Validates: Requirements 5.1, 5.2, 5.3, 5.4**
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from src.llm.client import ExaoneClient, LLMClient, LlamaKoreanClient
from src.llm.router import ABTestConfig, LLMRouter


# ---------------------------------------------------------------------------
# 테스트 헬퍼
# ---------------------------------------------------------------------------

FAKE_EXAONE_ENDPOINT = "http://exaone-test.local:8000"
FAKE_LLAMA_ENDPOINT = "http://llama-test.local:8000"


def _make_mock_client(name: str = "mock") -> MagicMock:
    """테스트용 LLMClient MagicMock을 생성한다."""
    mock = MagicMock(spec=LLMClient)
    mock.__class__.__name__ = name
    return mock


def _make_router(
    exaone_weight: float = 0.5,
    llama_weight: float = 0.5,
) -> tuple[LLMRouter, MagicMock, MagicMock]:
    """표준 exaone/llama 50:50 라우터와 mock 클라이언트를 반환한다."""
    exaone_mock = _make_mock_client("ExaoneClient")
    llama_mock = _make_mock_client("LlamaKoreanClient")
    config = ABTestConfig(group_ratios={"exaone": exaone_weight, "llama": llama_weight})
    router = LLMRouter(
        clients={"exaone": exaone_mock, "llama": llama_mock},
        config=config,
    )
    return router, exaone_mock, llama_mock


def _write_yaml_config(
    tmp_path: Path,
    clients: dict[str, dict[str, Any]],
    strategy: str = "hash_mod",
) -> Path:
    """임시 YAML 설정 파일을 생성하고 경로를 반환한다."""
    config = {
        "llm_router": {
            "strategy": strategy,
            "clients": clients,
        }
    }
    config_file = tmp_path / "llm_router.yaml"
    with config_file.open("w", encoding="utf-8") as f:
        yaml.dump(config, f)
    return config_file


# ---------------------------------------------------------------------------
# ABTestConfig 테스트
# ---------------------------------------------------------------------------


class TestABTestConfig:
    def test_valid_50_50_config(self):
        """50:50 비율 설정이 유효하게 생성된다."""
        config = ABTestConfig(group_ratios={"exaone": 0.5, "llama": 0.5})
        assert config.group_ratios == {"exaone": 0.5, "llama": 0.5}

    def test_valid_70_30_config(self):
        """70:30 비율도 유효하게 생성된다."""
        config = ABTestConfig(group_ratios={"exaone": 0.7, "llama": 0.3})
        assert abs(sum(config.group_ratios.values()) - 1.0) < 1e-4

    def test_raises_if_ratios_do_not_sum_to_one(self):
        """가중치 합이 1.0이 아니면 ValueError가 발생한다."""
        with pytest.raises(ValueError, match="합계"):
            ABTestConfig(group_ratios={"exaone": 0.4, "llama": 0.4})

    def test_raises_if_negative_ratio(self):
        """음수 가중치가 있으면 ValueError가 발생한다."""
        with pytest.raises(ValueError):
            ABTestConfig(group_ratios={"exaone": -0.1, "llama": 1.1})

    def test_empty_group_ratios_allowed(self):
        """빈 group_ratios는 검증 없이 허용된다."""
        config = ABTestConfig(group_ratios={})
        assert config.group_ratios == {}

    def test_single_client_full_weight(self):
        """단일 클라이언트에 1.0 가중치도 유효하다."""
        config = ABTestConfig(group_ratios={"exaone": 1.0})
        assert config.group_ratios["exaone"] == 1.0

    def test_three_clients_equal_weight(self):
        """3개 클라이언트 균등 분배도 유효하다."""
        config = ABTestConfig(group_ratios={"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})
        assert abs(sum(config.group_ratios.values()) - 1.0) < 1e-4


class TestABTestConfigFromYaml:
    def test_loads_50_50_from_yaml(self, tmp_path):
        """YAML 파일에서 50:50 설정을 올바르게 로드한다."""
        cfg_file = _write_yaml_config(
            tmp_path,
            clients={
                "exaone": {"endpoint": "http://exaone:8000", "weight": 0.5},
                "llama": {"endpoint": "http://llama:8000", "weight": 0.5},
            },
        )
        config = ABTestConfig.from_yaml(cfg_file)
        assert config.group_ratios == {"exaone": 0.5, "llama": 0.5}

    def test_loads_70_30_from_yaml(self, tmp_path):
        """70:30 비율 설정을 YAML에서 로드한다."""
        cfg_file = _write_yaml_config(
            tmp_path,
            clients={
                "exaone": {"endpoint": "http://exaone:8000", "weight": 0.7},
                "llama": {"endpoint": "http://llama:8000", "weight": 0.3},
            },
        )
        config = ABTestConfig.from_yaml(cfg_file)
        assert abs(config.group_ratios["exaone"] - 0.7) < 1e-6
        assert abs(config.group_ratios["llama"] - 0.3) < 1e-6

    def test_raises_file_not_found(self):
        """존재하지 않는 파일 경로는 FileNotFoundError를 발생시킨다."""
        with pytest.raises(FileNotFoundError):
            ABTestConfig.from_yaml("/nonexistent/path/config.yaml")

    def test_raises_on_missing_llm_router_key(self, tmp_path):
        """llm_router 키가 없는 YAML 파일은 ValueError를 발생시킨다."""
        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text("wrong_key:\n  clients: {}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            ABTestConfig.from_yaml(cfg_file)

    def test_raises_on_missing_weight(self, tmp_path):
        """weight 키가 없는 클라이언트 설정은 ValueError를 발생시킨다."""
        bad_config = {
            "llm_router": {
                "strategy": "hash_mod",
                "clients": {
                    "exaone": {"endpoint": "http://exaone:8000"},  # weight 없음
                },
            }
        }
        cfg_file = tmp_path / "bad.yaml"
        with cfg_file.open("w") as f:
            yaml.dump(bad_config, f)
        with pytest.raises(ValueError):
            ABTestConfig.from_yaml(cfg_file)

    def test_default_config_file_is_loadable(self):
        """프로젝트 기본 config/llm_router.yaml이 존재하고 로드 가능하다."""
        default_path = (
            Path(__file__).resolve().parents[2] / "config" / "llm_router.yaml"
        )
        config = ABTestConfig.from_yaml(default_path)
        assert "exaone" in config.group_ratios
        assert "llama" in config.group_ratios
        assert abs(sum(config.group_ratios.values()) - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# LLMRouter 초기화 테스트
# ---------------------------------------------------------------------------


class TestLLMRouterInit:
    def test_basic_initialization(self):
        """기본 초기화가 오류 없이 완료된다."""
        router, _, _ = _make_router()
        assert router is not None

    def test_raises_if_client_missing_for_config_group(self):
        """설정에 정의된 그룹에 대응하는 클라이언트가 없으면 KeyError가 발생한다."""
        config = ABTestConfig(group_ratios={"exaone": 0.5, "llama": 0.5})
        with pytest.raises(KeyError, match="exaone|llama"):
            LLMRouter(clients={"exaone": _make_mock_client()}, config=config)

    def test_from_yaml_creates_router(self, tmp_path):
        """YAML 파일에서 LLMRouter를 생성할 수 있다."""
        cfg_file = _write_yaml_config(
            tmp_path,
            clients={
                "exaone": {"endpoint": "http://exaone:8000", "weight": 0.5},
                "llama": {"endpoint": "http://llama:8000", "weight": 0.5},
            },
        )
        clients = {
            "exaone": _make_mock_client("exaone"),
            "llama": _make_mock_client("llama"),
        }
        router = LLMRouter.from_yaml(cfg_file, clients=clients)
        assert router is not None


# ---------------------------------------------------------------------------
# 결정론적 일관성 테스트
# ---------------------------------------------------------------------------


class TestLLMRouterDeterminism:
    """동일 user_id → 항상 동일한 LLMClient (Requirements 5.1, 5.2)"""

    def test_same_user_id_returns_same_client_type(self):
        """동일 user_id로 반복 호출하면 항상 동일한 클라이언트 객체를 반환한다."""
        router, exaone_mock, llama_mock = _make_router()
        user_id = "user-determinism-test-42"

        results = [router.get_client_for_user(user_id) for _ in range(10)]
        assert all(r is results[0] for r in results)

    def test_different_user_ids_can_get_different_clients(self):
        """서로 다른 user_id는 서로 다른 클라이언트에 배정될 수 있다."""
        router, exaone_mock, llama_mock = _make_router()

        # 1000명 중 두 그룹이 모두 등장하는지 확인
        groups = {router.get_client_for_user(f"user-{i}") for i in range(1000)}
        assert len(groups) == 2

    def test_hash_is_md5_based_not_python_hash(self):
        """_hash_user_id()가 MD5 기반으로 계산되는지 직접 검증한다."""
        user_id = "test-user-123"
        expected_bucket = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100
        assert LLMRouter._hash_user_id(user_id) == expected_bucket

    def test_known_user_id_bucket(self):
        """알려진 user_id의 버킷 값이 MD5 계산 결과와 일치한다."""
        user_id = "alice"
        bucket = LLMRouter._hash_user_id(user_id)
        expected = int(hashlib.md5(b"alice").hexdigest(), 16) % 100
        assert bucket == expected

    def test_all_weight_to_one_group(self):
        """100% 가중치를 가진 단일 그룹은 모든 user_id를 해당 클라이언트로 라우팅한다."""
        exaone_mock = _make_mock_client("ExaoneClient")
        config = ABTestConfig(group_ratios={"exaone": 1.0})
        router = LLMRouter(clients={"exaone": exaone_mock}, config=config)

        for i in range(100):
            assert router.get_client_for_user(f"user-{i}") is exaone_mock


# ---------------------------------------------------------------------------
# 분포 수렴 테스트
# ---------------------------------------------------------------------------


class TestLLMRouterDistribution:
    """N≥1000 user_id 집합에서 배정 분포가 설정 비율에 ±5%p 이내로 수렴 (Requirements 5.3)"""

    def _count_distribution(self, router: LLMRouter, n: int = 1000) -> dict[int, int]:
        """n명의 user_id에 대해 클라이언트 객체별 배정 횟수를 반환한다."""
        counts: dict[int, int] = {}
        for i in range(n):
            client = router.get_client_for_user(f"user-{i:05d}")
            key = id(client)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def test_50_50_distribution_converges_1000_users(self):
        """50:50 설정에서 1000명 배정 분포가 ±5%p 이내로 수렴한다."""
        router, exaone_mock, llama_mock = _make_router(0.5, 0.5)
        counts = self._count_distribution(router, n=1000)

        total = sum(counts.values())
        for count in counts.values():
            actual_ratio = count / total
            assert abs(actual_ratio - 0.5) <= 0.05, (
                f"배정 비율 {actual_ratio:.3f}이 50% ±5%p 범위를 벗어납니다."
            )

    def test_70_30_distribution_converges_1000_users(self):
        """70:30 설정에서 1000명 배정 분포가 ±5%p 이내로 수렴한다."""
        exaone_mock = _make_mock_client("ExaoneClient")
        llama_mock = _make_mock_client("LlamaKoreanClient")
        config = ABTestConfig(group_ratios={"exaone": 0.7, "llama": 0.3})
        router = LLMRouter(
            clients={"exaone": exaone_mock, "llama": llama_mock}, config=config
        )

        exaone_count = sum(
            1
            for i in range(1000)
            if router.get_client_for_user(f"user-{i:05d}") is exaone_mock
        )
        llama_count = 1000 - exaone_count

        assert abs(exaone_count / 1000 - 0.7) <= 0.05
        assert abs(llama_count / 1000 - 0.3) <= 0.05

    def test_distribution_is_stable_across_runs(self):
        """동일 user_id 집합으로 두 번 라우팅해도 같은 분포가 나온다."""
        router, exaone_mock, _ = _make_router()

        run1 = [router.get_client_for_user(f"user-{i}") for i in range(500)]
        run2 = [router.get_client_for_user(f"user-{i}") for i in range(500)]

        assert run1 == run2


# ---------------------------------------------------------------------------
# register_client() 런타임 등록 테스트
# ---------------------------------------------------------------------------


class TestLLMRouterRegisterClient:
    def test_register_new_client_with_weight(self):
        """weight를 지정하여 새 클라이언트를 등록한다."""
        router, exaone_mock, llama_mock = _make_router(0.5, 0.5)
        new_client = _make_mock_client("NewClient")

        router.register_client("new_model", new_client, weight=0.2)

        # 새 클라이언트가 등록되었는지 확인
        assert "new_model" in router._config.group_ratios
        assert router._clients["new_model"] is new_client

    def test_register_preserves_weight_sum_to_one(self):
        """register_client() 후 가중치 합이 여전히 1.0이다."""
        router, _, _ = _make_router(0.5, 0.5)
        new_client = _make_mock_client("NewClient")
        router.register_client("new_model", new_client, weight=0.2)

        total = sum(router._config.group_ratios.values())
        assert abs(total - 1.0) < 1e-4

    def test_register_without_weight_uses_equal_distribution(self):
        """weight 미지정 시 모든 클라이언트가 균등 배분된다."""
        router, _, _ = _make_router(0.5, 0.5)
        new_client = _make_mock_client("NewClient")
        router.register_client("new_model", new_client)

        expected = 1 / 3
        for ratio in router._config.group_ratios.values():
            assert abs(ratio - expected) < 1e-4

    def test_registered_client_is_returned_by_router(self):
        """등록된 새 클라이언트가 라우팅 결과에 나타난다."""
        # 단일 그룹 100% → 새 모델 등록 후 일부 유저는 새 모델로 라우팅
        exaone_mock = _make_mock_client("ExaoneClient")
        config = ABTestConfig(group_ratios={"exaone": 1.0})
        router = LLMRouter(clients={"exaone": exaone_mock}, config=config)

        new_client = _make_mock_client("NewClient")
        router.register_client("new_model", new_client, weight=0.5)

        # 50%는 새 클라이언트로 라우팅되어야 한다
        new_count = sum(
            1
            for i in range(1000)
            if router.get_client_for_user(f"user-{i}") is new_client
        )
        assert 400 <= new_count <= 600  # 50% ±10%p (넉넉한 범위)

    def test_register_existing_name_overwrites_client(self):
        """기존 이름으로 등록하면 클라이언트가 교체된다."""
        router, exaone_mock, _ = _make_router()
        new_exaone = _make_mock_client("NewExaone")
        router.register_client("exaone", new_exaone, weight=0.5)
        assert router._clients["exaone"] is new_exaone


# ---------------------------------------------------------------------------
# YAML 설정 기반 라우터 생성 테스트
# ---------------------------------------------------------------------------


class TestLLMRouterFromYaml:
    def test_from_yaml_routes_correctly(self, tmp_path):
        """YAML에서 생성된 라우터가 올바르게 분기한다."""
        cfg_file = _write_yaml_config(
            tmp_path,
            clients={
                "exaone": {"endpoint": "http://exaone:8000", "weight": 1.0},
            },
        )
        exaone_mock = _make_mock_client("ExaoneClient")
        router = LLMRouter.from_yaml(cfg_file, clients={"exaone": exaone_mock})

        for i in range(20):
            assert router.get_client_for_user(f"user-{i}") is exaone_mock

    def test_from_yaml_reflects_yaml_weights(self, tmp_path):
        """YAML 가중치가 라우터 설정에 반영된다."""
        cfg_file = _write_yaml_config(
            tmp_path,
            clients={
                "exaone": {"endpoint": "http://exaone:8000", "weight": 0.8},
                "llama": {"endpoint": "http://llama:8000", "weight": 0.2},
            },
        )
        clients = {
            "exaone": _make_mock_client("exaone"),
            "llama": _make_mock_client("llama"),
        }
        router = LLMRouter.from_yaml(cfg_file, clients=clients)
        assert abs(router._config.group_ratios["exaone"] - 0.8) < 1e-6
        assert abs(router._config.group_ratios["llama"] - 0.2) < 1e-6


# ---------------------------------------------------------------------------
# Property-Based 테스트 (Hypothesis)
# **Validates: Requirements 5.1, 5.2, 5.3**
# ---------------------------------------------------------------------------


@pytest.mark.pbt
class TestLLMRouterProperties:
    """Property 10: 유저 그룹 배정의 결정론적 일관성 및 비율 수렴."""

    @given(
        user_id=st.text(
            alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")),
            min_size=1,
            max_size=64,
        )
    )
    @settings(max_examples=200)
    def test_property_same_user_always_same_client_type(self, user_id: str):
        """**Validates: Requirements 5.1, 5.2**

        동일 user_id로 반복 호출 시 항상 동일한 LLMClient가 반환된다.
        """
        router, _, _ = _make_router()

        first_call = router.get_client_for_user(user_id)
        for _ in range(4):  # 5회 반복 호출
            assert router.get_client_for_user(user_id) is first_call

    @given(
        weight=st.floats(
            min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False
        )
    )
    @settings(max_examples=50)
    def test_property_distribution_converges_within_5pct(self, weight: float):
        """**Validates: Requirements 5.1, 5.3**

        임의의 가중치 설정에서 N=1000 user_id 집합의 실제 배정 분포가
        설정 비율에 ±5%p 이내로 수렴한다.
        """
        exaone_mock = _make_mock_client("ExaoneClient")
        llama_mock = _make_mock_client("LlamaKoreanClient")

        # weight를 정확히 1.0이 되도록 보정
        rounded_weight = round(weight, 6)
        complement = round(1.0 - rounded_weight, 6)
        if abs(rounded_weight + complement - 1.0) > 1e-5:
            complement = 1.0 - rounded_weight

        config = ABTestConfig(
            group_ratios={"exaone": rounded_weight, "llama": complement}
        )
        router = LLMRouter(
            clients={"exaone": exaone_mock, "llama": llama_mock},
            config=config,
        )

        n = 1000
        exaone_count = sum(
            1
            for i in range(n)
            if router.get_client_for_user(f"pbt-user-{i:04d}") is exaone_mock
        )

        actual_ratio = exaone_count / n
        tolerance = 0.05
        assert abs(actual_ratio - rounded_weight) <= tolerance, (
            f"분포 수렴 실패: 설정={rounded_weight:.3f}, "
            f"실제={actual_ratio:.3f}, 허용오차=±{tolerance}"
        )

    @given(
        user_ids=st.lists(
            st.text(
                alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")),
                min_size=1,
                max_size=32,
            ),
            min_size=1,
            max_size=50,
            unique=True,
        )
    )
    @settings(max_examples=100)
    def test_property_routing_result_is_always_registered_client(
        self, user_ids: list[str]
    ):
        """**Validates: Requirements 5.1**

        모든 user_id에 대해 get_client_for_user()가 반환하는 클라이언트는
        항상 등록된 클라이언트 중 하나다.
        """
        router, exaone_mock, llama_mock = _make_router()
        registered = {id(exaone_mock), id(llama_mock)}

        for uid in user_ids:
            client = router.get_client_for_user(uid)
            assert id(client) in registered, (
                f"user_id={uid!r}에 대해 등록되지 않은 클라이언트가 반환되었습니다."
            )
