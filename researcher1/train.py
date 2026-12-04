"""연구자 1의 학습 실행 흐름을 연결하는 진입점.

설정과 재사용 가능한 모델 기능은 별도 모듈에서 가져와, 이 파일은
데이터 준비부터 모델 비교와 결과 저장까지의 순서를 관리한다.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from loguru import logger
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from config import (
    DEFAULT_CONFIG,
    MODEL_NAMES,
    Config,
    ConfigError,
    apply_overrides,
    load_config,
    validate_config,
)
from modeling import (
    DataValidationError,
    build_pipeline,
    regression_metrics,
    rmse,
    save_artifacts,
    validate_data,
)

# 테스트와 다른 모듈이 train에서 사용할 공개 이름을 __all__에 명시
__all__ = [
    "DEFAULT_CONFIG",
    "MODEL_NAMES",
    "Config",
    "ConfigError",
    "DataValidationError",
    "apply_overrides",
    "build_pipeline",
    "load_config",
    "load_data",
    "log_duplicate_impact",
    "main",
    "parse_args",
    "regression_metrics",
    "residual_summary",
    "rmse",
    "run",
    "save_artifacts",
    "search_spaces",
    "setup_logger",
    "sha256_of",
    "validate_config",
    "validate_data",
]


def setup_logger(output_dir: Path, verbose: bool = False) -> None:
    """실행 중 진행 상황은 콘솔에, 나중에 확인할 기록은 train.log에 남김"""
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG" if verbose else "INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        output_dir / "train.log",
        level="DEBUG",
        rotation="1 MB",
        retention=3,
        encoding="utf-8",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
    )


def sha256_of(path: Path) -> str:
    """같은 학습 파일을 다시 식별할 수 있도록 파일의 SHA-256 지문을 계산"""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        # 파일 전체를 메모리에 올리지 않도록 1MiB씩 나누어 읽음
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path: Path) -> pd.DataFrame:
    """학습 CSV를 읽고, 파일 누락을 학습 전에 명확히 알림"""
    if not path.is_file():
        raise FileNotFoundError(f"학습 데이터가 없습니다: {path}")
    data = pd.read_csv(path)
    logger.info(f"데이터 로드: {path} shape={data.shape}")
    return data


def log_duplicate_impact(data: pd.DataFrame, config: Config) -> int:
    """중복 제거 여부를 결정할 근거로 유지·제거 시 교차검증 RMSE를 비교"""
    duplicate_count = int(data.duplicated().sum())
    if duplicate_count == 0:
        # 중복이 없으면 두 번의 교차검증을 실행할 필요가 없음!
        return 0

    cross_validator = KFold(
        config.cv_folds,
        shuffle=True,
        random_state=config.seed,
    )

    def calculate_cv_rmse(frame: pd.DataFrame) -> float:
        scores = cross_val_score(
            build_pipeline(LinearRegression(), config),
            frame[config.features],
            frame[config.target],
            cv=cross_validator,
            scoring="neg_root_mean_squared_error",
        )
        return float(-scores.mean())

    keep_score = calculate_cv_rmse(data)
    drop_score = calculate_cv_rmse(data.drop_duplicates())
    logger.info(
        f"중복 {duplicate_count}행 | CV RMSE 유지={keep_score:.4f} "
        f"제거={drop_score:.4f} (차이 {abs(keep_score - drop_score):.4f})"
    )
    return duplicate_count


def search_spaces(
    config: Config,
) -> dict[str, tuple[BaseEstimator, dict[str, list[Any]]]]:
    """모델 후보와 TOML의 GridSearch 파라미터 후보를 연결해 설정만으로 실험값을 조정"""
    estimators: dict[str, BaseEstimator] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "RandomForest": RandomForestRegressor(random_state=config.seed, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=config.seed),
    }
    return {name: (estimator, config.grids.get(name, {})) for name, estimator in estimators.items()}


def residual_summary(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """오차의 편향·퍼짐·비대칭과 큰 오차를 살펴 모델의 실패 양상을 확인"""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    absolute_residuals = np.abs(residuals)
    return {
        "mean": float(residuals.mean()),
        "std": float(residuals.std()),
        "skew": float(pd.Series(residuals).skew()),
        "max_abs": float(absolute_residuals.max()),
        "p95_abs": float(np.percentile(absolute_residuals, 95)),
    }


def run(train_path: Path, output_dir: Path, config: Config) -> dict[str, Any]:
    """데이터 검증부터 모델 선택, 전체 데이터 재학습과 결과 저장까지 수행"""
    started_at = datetime.now(UTC)
    train_path = Path(train_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"설정: seed={config.seed} test_size={config.test_size} "
        f"cv_folds={config.cv_folds} drop_duplicates={config.drop_duplicates}"
    )

    raw_data = load_data(train_path)
    required_columns = {*config.features, config.target}
    extra_columns = set(raw_data.columns) - required_columns
    if extra_columns:
        # 추가 컬럼은 모델 입력으로 쓰지 않지만, 발견 사실은 로그에 남김
        logger.warning(f"예상하지 못한 컬럼은 무시합니다: {sorted(extra_columns)}")

    # 허용되지 않은 값은 중단하고 필수 값이 빠진 행은 공통 검증 규칙에 따라 제외.
    data = validate_data(raw_data, config)
    if len(data) < len(raw_data):
        logger.warning(f"필수 값이 누락된 행 {len(raw_data) - len(data)}개를 제거했습니다.")
    data = data[[*config.features, config.target]].reset_index(drop=True)

    # 중복 유지·제거 효과를 먼저 기록한 뒤 설정에 따라 실제 제거 여부를 결정.
    duplicate_count = log_duplicate_impact(data, config)
    if config.drop_duplicates and duplicate_count:
        data = data.drop_duplicates().reset_index(drop=True)
        logger.info(f"중복 제거 적용 -> {len(data)}행")

    features = data[config.features]
    target = data[config.target]

    # 홀드아웃은 최종 평가에만 남겨 두어 모델 선택 과정의 데이터 누수를 막음.
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.seed,
    )
    logger.info(f"분할: train={len(x_train)} hold-out={len(x_holdout)}")

    # 평균 예측 기준선을 두어 복잡한 모델이 실제로 성능을 개선하는지 비교.
    baseline_model = DummyRegressor(strategy="mean").fit(x_train, y_train)
    baseline_metrics = regression_metrics(
        y_holdout,
        baseline_model.predict(x_holdout),
    )
    logger.info(f"기준선(평균 예측) hold-out RMSE={baseline_metrics['rmse']:.4f}")

    cross_validator = KFold(
        config.cv_folds,
        shuffle=True,
        random_state=config.seed,
    )
    results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}
    for model_name, (estimator, parameter_grid) in search_spaces(config).items():
        # 전처리가 Pipeline 안에 있으므로 각 fold의 학습 데이터만으로 전처리기를 맞춤!
        search = GridSearchCV(
            build_pipeline(estimator, config),
            parameter_grid,
            cv=cross_validator,
            n_jobs=-1,
            scoring="neg_root_mean_squared_error",
            refit=True,
        )
        search.fit(x_train, y_train)
        holdout_metrics = regression_metrics(y_holdout, search.predict(x_holdout))
        results[model_name] = {
            "cv_rmse": float(-search.best_score_),
            "best_params": search.best_params_,
            "holdout": holdout_metrics,
        }
        fitted_models[model_name] = search.best_estimator_
        logger.info(
            f"{model_name:17s} CV RMSE={-search.best_score_:.4f} | "
            f"hold-out RMSE={holdout_metrics['rmse']:.4f} | "
            f"params={search.best_params_}"
        )

    # 홀드아웃 점수로 고르지 않고 교차검증 점수로만 최종 모델을 선택
    best_model_name = min(results, key=lambda name: results[name]["cv_rmse"])
    best_model = fitted_models[best_model_name]
    holdout_predictions = best_model.predict(x_holdout)
    residuals = residual_summary(y_holdout, holdout_predictions)
    logger.success(
        f"선택 모델: {best_model_name} | "
        f"hold-out RMSE={results[best_model_name]['holdout']['rmse']:.4f} "
        f"(기준선 {baseline_metrics['rmse']:.4f})"
    )
    logger.info(f"잔차 요약: {residuals}")

    # 성능 평가가 끝난 뒤 선택된 Pipeline을 전체 학습 데이터로 다시 맞춰 저장
    final_model = clone(best_model).fit(features, target)
    sample_predictions = final_model.predict(features.head(5))
    if not np.isfinite(sample_predictions).all():
        raise RuntimeError("최종 모델이 유한하지 않은 예측값을 냈습니다.")

    metadata = {
        "created_at_utc": started_at.isoformat(timespec="seconds"),
        "best_model": best_model_name,
        "best_params": results[best_model_name]["best_params"],
        "holdout": results[best_model_name]["holdout"],
        "baseline_holdout": baseline_metrics,
        "residuals": residuals,
        "all_models": results,
        "data": {
            "train_file": train_path.name,
            "sha256": sha256_of(train_path),
            "rows_used": int(len(data)),
            "duplicates_found": duplicate_count,
            "duplicates_dropped": bool(config.drop_duplicates and duplicate_count),
        },
        "config": asdict(config),
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    save_artifacts(final_model, metadata, output_dir)
    model_path = output_dir / "model.pkl"
    logger.info(f"저장 완료: {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """설정 파일을 유지하면서 사용자가 지정한 실행 옵션을 받을 인자를 읽음"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", default="data/train.csv", type=Path)
    parser.add_argument("--output", default="output", type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path, help="설정 파일(TOML)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--test-size", type=float)
    parser.add_argument("--cv-folds", type=int)
    parser.add_argument("--drop-duplicates", action=argparse.BooleanOptionalAction)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """학습 실행을 시작하고 성공·입력 오류·예기치 않은 오류를 서로 다른 코드로 알림"""
    args = parse_args(argv)
    setup_logger(args.output, args.verbose)
    try:
        config = apply_overrides(load_config(args.config), args)
        run(args.train, args.output, config)
    except (ConfigError, DataValidationError, FileNotFoundError) as error:
        # 설정·입력 문제는 사용자가 바로잡을 수 있도록 입력 오류 코드로 끝냄.
        logger.error(f"입력 오류: {error}")
        return 1
    except Exception:
        # 예상하지 못한 오류는 상세 traceback을 로그에 남기고 별도 코드로 알림
        logger.exception("예기치 않은 오류")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
