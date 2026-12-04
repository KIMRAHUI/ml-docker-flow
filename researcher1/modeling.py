"""학습 코드와 분석 코드에서 함께 사용하는 데이터·모델 공통 기능."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from config import Config


class DataValidationError(ValueError):
    """입력 데이터가 설정과 다를 때 원인을 구분해 알리는 예외."""


def validate_data(data: pd.DataFrame, config: Config) -> pd.DataFrame:
    """모델 입력을 검증해 잘못된 값은 막고 필수 정보가 없는 행은 제외"""
    required = [*config.features, config.target]
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise DataValidationError(f"필수 컬럼 누락: {', '.join(missing_columns)}")

    result = data.copy()
    for column in config.categorical:
        original = result[column]
        # 대소문자와 양끝 공백 차이만 정리 -> 허용 범주를 일관되게 판별!
        category_lookup = {str(value).casefold(): value for value in config.categories}
        normalized = original.astype("string").str.strip().str.casefold().map(category_lookup)
        invalid = original.notna() & normalized.isna()
        if invalid.any():
            values = original.loc[invalid].drop_duplicates().tolist()
            raise DataValidationError(f"{column}에 허용되지 않은 범주가 있습니다: {values}")
        result[column] = normalized

    for column in [*config.numeric, config.target]:
        original = result[column]
        # 숫자형 문자열은 숫자로 바꾸고, 변환할 수 없는 실제 값은 결측으로 숨기지 않음!
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        if invalid.any():
            values = original.loc[invalid].drop_duplicates().tolist()
            raise DataValidationError(f"{column}에 숫자가 아닌 값이 있습니다: {values}")
        result[column] = converted

    # 필수 입력이나 타깃이 없으면 학습할 수 없으므로 해당 행만 제거!
    result = result.dropna(subset=required)
    if result.empty:
        raise DataValidationError("필수 데이터가 남아 있지 않습니다.")

    for column in [*config.numeric, config.target]:
        # 범위를 벗어난 값은 조용히 보정하지 않고 데이터 오류로 알려준다.
        low, high = config.ranges[column]
        outside = ~result[column].between(low, high)
        if outside.any():
            values = result.loc[outside, column].drop_duplicates().tolist()
            raise DataValidationError(
                f"{column} 값이 허용 범위 [{low}, {high}]를 벗어났습니다: {values}"
            )

    return result


def build_pipeline(model: BaseEstimator, config: Config) -> Pipeline:
    """전처리기를 모델과 묶어 교차검증 fold마다 학습 데이터에만 맞춤"""
    transformers: list[tuple[str, Any, list[str]]] = []
    if config.categorical:
        transformers.append(
            (
                "cat",
                OrdinalEncoder(categories=[config.categories] * len(config.categorical)),
                config.categorical,
            )
        )
    if config.numeric:
        transformers.append(("num", StandardScaler(), config.numeric))

    # 전처리기를 Pipeline 안에 두어 검증 데이터 통계가 학습 단계에 섞이지 않게 한다.
    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline([("pre", preprocessor), ("model", model)])


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """큰 예측 오차에 더 큰 페널티를 주는 평균 제곱근 오차를 계산"""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """오차 크기와 설명력을 함께 비교할 수 있도록 회귀 평가 지표를 계산"""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_artifacts(model: Pipeline, metadata: dict[str, Any], output_dir: Path) -> None:
    """전처리가 포함된 모델과 평가 정보를 저장해 추론·결과 추적에 재사용"""
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.pkl")
    (output_dir / "metrics.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
