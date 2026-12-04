"""학습 코드와 분석 코드가 같은 설정을 사용하도록 로드·검증하는 기능."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# 기본 설정 파일을 이 모듈과 같은 폴더에서 찾아 실행 위치에 따른 경로 오류를 막는다.
DEFAULT_CONFIG = Path(__file__).resolve().with_name("config.toml")
# 모델 이름을 한곳에서 관리해 설정 파일의 탐색 격자 검증에 재사용한다.
MODEL_NAMES = ("LinearRegression", "Ridge", "RandomForest", "GradientBoosting")


class ConfigError(ValueError):
    """설정 파일이 없거나 올바르지 않을 때 발생하는 예외."""


@dataclass(frozen=True)
class Config:
    """실행 중 설정값이 실수로 교체되지 않도록 모아 둔 자료 구조."""

    seed: int
    test_size: float
    cv_folds: int
    drop_duplicates: bool
    target: str
    categorical: list[str]
    categories: list[str]
    numeric: list[str]
    ranges: dict[str, tuple[float, float]]
    grids: dict[str, dict[str, list[Any]]]

    @property
    def features(self) -> list[str]:
        """전처리,학습에서 공통 사용할 입력 컬럼 순서 반환"""
        return self.categorical + self.numeric

    def to_toml_dict(self) -> dict[str, Any]:
        """기존 중첩 설정 접근 방식을 유지할 수 있게 변환"""
        return {
            "run": {
                "seed": self.seed,
                "test_size": self.test_size,
                "cv_folds": self.cv_folds,
                "drop_duplicates": self.drop_duplicates,
            },
            "data": {
                "target": self.target,
                "categorical": self.categorical,
                "categories": self.categories,
                "numeric": self.numeric,
                "ranges": {name: list(bounds) for name, bounds in self.ranges.items()},
            },
            "grids": self.grids,
        }


def validate_config(config: Config) -> Config:
    """학습 전에 설정 오류를 찾아 잘못된 실행이나 해석하기 어려운 결과를 막는다."""
    if config.seed < 0:
        raise ConfigError("seed는 0 이상이어야 합니다.")
    if not 0 < config.test_size < 1:
        raise ConfigError("test_size는 0과 1 사이여야 합니다.")
    if config.cv_folds < 2:
        raise ConfigError("cv_folds는 2 이상이어야 합니다.")
    if not config.target:
        raise ConfigError("target은 비어 있을 수 없습니다.")
    if not config.categorical and not config.numeric:
        raise ConfigError("features는 하나 이상 지정해야 합니다.")
    if len(set(config.features)) != len(config.features):
        raise ConfigError("feature 컬럼에 중복이 있습니다.")
    if config.target in config.features:
        raise ConfigError("target을 feature에 포함할 수 없습니다.")
    if config.categorical and not config.categories:
        raise ConfigError("categories는 범주형 feature에 필요합니다.")

    # 범위 검증 대상은 수치형 입력과 타깃이고, 범주형에는 숫자 범위가 없음!
    required_ranges = [*config.numeric, config.target]
    missing_ranges = [column for column in required_ranges if column not in config.ranges]
    if missing_ranges:
        raise ConfigError(f"값 범위 누락: {', '.join(missing_ranges)}")

    for column, bounds in config.ranges.items():
        if len(bounds) != 2 or bounds[0] > bounds[1]:
            raise ConfigError(f"{column}의 값 범위는 [최소, 최대] 순서여야 합니다.")

    # Pipeline의 모델 단계 이름이 model이므로 탐색 키에도 model__ 접두사가 필요!
    for model_name, grid in config.grids.items():
        if model_name not in MODEL_NAMES:
            raise ConfigError(f"알 수 없는 모델: {model_name}")
        for key, values in grid.items():
            if not key.startswith("model__"):
                raise ConfigError(f"GridSearchCV 파라미터 키는 model__로 시작해야 합니다: {key}")
            if not isinstance(values, list) or not values:
                raise ConfigError(f"{key}의 탐색 값은 비어 있지 않은 목록이어야 합니다.")

    return config


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """TOML의 원시 값을 형식이 명확한 Config로 바꾸고 실행 전에 검증한다."""
    config_path = Path(path)
    # 파일·문법 오류를 설정 오류 하나로 모아 호출자가 일관되게 처리!
    try:
        with config_path.open("rb") as file:
            raw = tomllib.load(file)
    except FileNotFoundError as error:
        raise ConfigError(f"설정 파일이 없습니다: {config_path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"설정 파일 문법 오류: {error}") from error
    except OSError as error:
        raise ConfigError(f"설정 파일을 읽을 수 없습니다: {config_path}") from error

    try:
        run = raw["run"]
        data = raw["data"]
        ranges = {
            name: (float(bounds[0]), float(bounds[1])) for name, bounds in data["ranges"].items()
        }
        config = Config(
            seed=int(run["seed"]),
            test_size=float(run["test_size"]),
            cv_folds=int(run["cv_folds"]),
            drop_duplicates=bool(run.get("drop_duplicates", False)),
            target=str(data["target"]),
            categorical=list(data["categorical"]),
            categories=list(data["categories"]),
            numeric=list(data["numeric"]),
            ranges=ranges,
            grids={
                model_name: {key: list(values) for key, values in grid.items()}
                for model_name, grid in raw.get("grids", {}).items()
            },
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError(f"설정 항목이 없거나 형식이 올바르지 않습니다: {error}") from error

    return validate_config(config)


def apply_overrides(config: Config, args: Any) -> Config:
    """명령줄에서 지정한 값만 덮어쓰고 변경 후에도 설정 규칙을 지키는지 확인"""
    override_names = ("seed", "test_size", "cv_folds", "drop_duplicates")
    overrides = {
        name: getattr(args, name)
        for name in override_names
        if getattr(args, name, None) is not None
    }
    return validate_config(replace(config, **overrides))
