"""LLM_Router — hash 기반 A/B 테스트 분기.

user_id의 MD5 해시 값을 기반으로 결정론적으로 LLMClient를 선택한다.
설정 파일(config/llm_router.yaml)에서 가중치를 읽어 코드 재배포 없이
비율을 조정할 수 있다.

클래스:
- ABTestConfig: 실험 그룹 이름별 비율(가중치) 설정
- LLMRouter: user_id → LLMClient 결정론적 분기 라우터
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from src.llm.client import LLMClient

logger = logging.getLogger(__name__)

# YAML 설정 파일 기본 경로 (프로젝트 루트 기준)
_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "llm_router.yaml"
)


# ---------------------------------------------------------------------------
# 설정 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class ABTestConfig:
    """A/B 테스트 그룹 비율 설정.

    Attributes:
        group_ratios: 모델 이름 → 가중치(0.0 ~ 1.0) 딕셔너리.
            가중치 합이 1.0이어야 한다 (±0.0001 허용 오차).
            예: {"exaone": 0.5, "llama": 0.5}
    """

    group_ratios: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.group_ratios:
            self._validate()

    def _validate(self) -> None:
        total = sum(self.group_ratios.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"ABTestConfig.group_ratios 합계가 1.0이어야 합니다. "
                f"현재 합계: {total:.6f}"
            )
        for name, ratio in self.group_ratios.items():
            if ratio < 0.0:
                raise ValueError(
                    f"ABTestConfig.group_ratios['{name}']이 음수입니다: {ratio}"
                )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ABTestConfig":
        """YAML 파일에서 ABTestConfig를 로드한다.

        YAML 구조:
            llm_router:
              strategy: hash_mod
              clients:
                exaone:
                  endpoint: "http://..."
                  weight: 0.5
                llama:
                  endpoint: "http://..."
                  weight: 0.5

        Args:
            path: YAML 파일 경로

        Returns:
            ABTestConfig 인스턴스

        Raises:
            FileNotFoundError: 파일이 존재하지 않을 때
            ValueError: YAML 구조가 올바르지 않거나 가중치 합이 1.0이 아닐 때
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(
                f"LLM 라우터 설정 파일을 찾을 수 없습니다: {config_path}"
            )

        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        try:
            clients_conf = raw["llm_router"]["clients"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"YAML 파일 구조가 올바르지 않습니다 ({config_path}): {exc}"
            ) from exc

        group_ratios: dict[str, float] = {}
        for name, cfg in clients_conf.items():
            try:
                group_ratios[name] = float(cfg["weight"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"클라이언트 '{name}'의 weight 설정이 올바르지 않습니다: {exc}"
                ) from exc

        return cls(group_ratios=group_ratios)


# ---------------------------------------------------------------------------
# LLM 라우터
# ---------------------------------------------------------------------------


class LLMRouter:
    """hash 기반 결정론적 A/B 테스트 LLM 라우터.

    user_id → MD5 해시 → mod 100 버킷 → 누적 가중치 범위 → LLMClient 매핑

    동일 user_id는 항상 동일한 LLMClient를 반환한다.
    register_client()로 런타임에 새 모델을 추가할 수 있다.

    Args:
        clients: 모델 이름 → LLMClient 딕셔너리
        config: A/B 테스트 비율 설정
    """

    def __init__(
        self,
        clients: dict[str, "LLMClient"],
        config: ABTestConfig,
    ) -> None:
        self._clients: dict[str, "LLMClient"] = dict(clients)
        self._config = config
        self._validate_clients()

    def _validate_clients(self) -> None:
        """설정에 정의된 모든 그룹에 대응하는 클라이언트가 있는지 확인한다."""
        for name in self._config.group_ratios:
            if name not in self._clients:
                raise KeyError(
                    f"ABTestConfig에 '{name}' 그룹이 정의되어 있지만 "
                    f"clients 딕셔너리에 해당 키가 없습니다."
                )

    @staticmethod
    def _hash_user_id(user_id: str) -> int:
        """user_id를 0~99 범위의 정수 버킷으로 변환한다.

        MD5 해시를 사용하여 Python 실행 간에도 일관된 결과를 보장한다.
        (Python 내장 hash()는 실행마다 seed가 달라 비결정론적이다.)
        """
        return int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100

    def get_client_for_user(self, user_id: str) -> "LLMClient":
        """user_id에 대응하는 LLMClient를 결정론적으로 반환한다.

        알고리즘:
            1. user_id → MD5 해시 → mod 100 버킷 (0~99)
            2. group_ratios를 0~100 범위의 누적 경계값으로 변환
            3. 버킷이 어느 구간에 속하는지 판단하여 클라이언트 반환

        Args:
            user_id: 유저 식별자 (비어 있지 않은 문자열)

        Returns:
            해당 유저에 배정된 LLMClient

        Raises:
            ValueError: group_ratios가 비어 있을 때
        """
        if not self._config.group_ratios:
            raise ValueError("ABTestConfig.group_ratios가 비어 있습니다.")

        bucket = self._hash_user_id(user_id)  # 0 ~ 99

        cumulative = 0.0
        for name, ratio in self._config.group_ratios.items():
            cumulative += ratio * 100  # 백분율 경계값
            if bucket < cumulative:
                client = self._clients[name]
                logger.debug(
                    "LLMRouter: user_id=%r → bucket=%d → group=%s",
                    user_id,
                    bucket,
                    name,
                )
                return client

        # 부동소수점 오차로 마지막 그룹에 걸리지 못한 경우 마지막 클라이언트 반환
        last_name = list(self._config.group_ratios.keys())[-1]
        return self._clients[last_name]

    def register_client(
        self,
        name: str,
        client: "LLMClient",
        weight: float | None = None,
    ) -> None:
        """런타임에 새 LLMClient를 등록한다.

        기존 서비스를 중단하지 않고 새 모델을 A/B 테스트 대상에 추가할 수 있다.

        Args:
            name: 새 클라이언트 이름 (group_ratios 키)
            client: LLMClient 구현체
            weight: 새 클라이언트 가중치. None이면 기존 비율을 유지한 채
                    균등 분배로 재조정한다.

        Raises:
            ValueError: 등록 후 가중치 합이 1.0을 벗어날 때
        """
        self._clients[name] = client

        if weight is not None:
            # name이 이미 존재하면 제외한 나머지 그룹만 축소
            others = {k: v for k, v in self._config.group_ratios.items() if k != name}
            others_total = sum(others.values())
            if others_total > 0:
                scale = (1.0 - weight) / others_total
                new_ratios = {k: v * scale for k, v in others.items()}
            else:
                new_ratios = {}
            new_ratios[name] = weight
        else:
            # weight 미지정: 모든 클라이언트를 균등 분배
            existing_names = list(self._config.group_ratios.keys())
            all_names = (
                existing_names if name in existing_names else existing_names + [name]
            )
            equal_weight = 1.0 / len(all_names)
            new_ratios = {n: equal_weight for n in all_names}

        self._config = ABTestConfig(group_ratios=new_ratios)
        logger.info("LLMRouter: 새 클라이언트 '%s' 등록됨. 비율: %s", name, new_ratios)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        clients: dict[str, "LLMClient"],
    ) -> "LLMRouter":
        """YAML 설정 파일에서 LLMRouter를 생성한다.

        Args:
            path: YAML 설정 파일 경로
            clients: 모델 이름 → LLMClient 딕셔너리

        Returns:
            설정이 적용된 LLMRouter 인스턴스
        """
        config = ABTestConfig.from_yaml(path)
        return cls(clients=clients, config=config)

    @classmethod
    def from_default_config(
        cls,
        clients: dict[str, "LLMClient"],
        config_path: str | Path | None = None,
    ) -> "LLMRouter":
        """기본 경로의 YAML 설정을 사용하여 LLMRouter를 생성한다.

        Args:
            clients: 모델 이름 → LLMClient 딕셔너리
            config_path: 설정 파일 경로. None이면 config/llm_router.yaml을 사용한다.

        Returns:
            LLMRouter 인스턴스
        """
        path = Path(config_path) if config_path is not None else _DEFAULT_CONFIG_PATH
        return cls.from_yaml(path=path, clients=clients)
