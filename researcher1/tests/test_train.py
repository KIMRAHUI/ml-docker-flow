import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import train as T


@pytest.fixture
def cfg() -> T.Config:
    # 프로젝트 기본 설정을 불러와 테스트들에 제공
    return T.load_config()  # researcher1/config.toml


@pytest.fixture
def df(cfg: T.Config) -> pd.DataFrame:
    # 테스트마다 같은 결과가 나오도록 seed를 고정한 샘플 데이터를 만듦
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame(
        {
            "Hours Studied": rng.integers(1, 10, n),
            "Previous Scores": rng.integers(40, 100, n),
            "Extracurricular Activities": rng.choice(["Yes", "No"], n),
            "Sleep Hours": rng.integers(4, 10, n),
            "Sample Question Papers Practiced": rng.integers(0, 10, n),
        }
    )
    d[cfg.target] = (0.9 * d["Previous Scores"] + 2 * d["Hours Studied"] - 20).clip(10, 100).round()
    return d


# 설정 파일 로드·검증과 CLI 옵션 테스트
def test_default_config_loads(cfg: T.Config) -> None:
    assert cfg.seed == 42
    assert cfg.features == cfg.categorical + cfg.numeric
    assert cfg.ranges[cfg.target] == (10, 100)
    assert set(cfg.grids) <= set(T.MODEL_NAMES)


def test_config_file_missing(tmp_path: Path) -> None:
    with pytest.raises(T.ConfigError, match="없습니다"):
        T.load_config(tmp_path / "nope.toml")


def test_config_syntax_error(tmp_path: Path) -> None:
    p = tmp_path / "bad.toml"
    p.write_text("[run\nseed = 1", encoding="utf-8")
    with pytest.raises(T.ConfigError, match="문법"):
        T.load_config(p)


def _write_modified(tmp_path: Path, old: str, new: str) -> Path:
    # 임시 설정 파일을 만들어 잘못된 설정값을 검증
    text = T.DEFAULT_CONFIG.read_text(encoding="utf-8")
    assert old in text
    p = tmp_path / "config.toml"
    p.write_text(text.replace(old, new), encoding="utf-8")
    return p


def test_config_bad_test_size(tmp_path: Path) -> None:
    with pytest.raises(T.ConfigError, match="test_size"):
        T.load_config(_write_modified(tmp_path, "test_size = 0.2", "test_size = 1.5"))


def test_config_bad_cv_folds(tmp_path: Path) -> None:
    with pytest.raises(T.ConfigError, match="cv_folds"):
        T.load_config(_write_modified(tmp_path, "cv_folds = 5", "cv_folds = 1"))


def test_config_missing_range(tmp_path: Path) -> None:
    p = _write_modified(tmp_path, '"Sleep Hours" = [0, 24]\n', "")
    with pytest.raises(T.ConfigError, match="값 범위 누락"):
        T.load_config(p)


def test_config_unknown_model_grid(tmp_path: Path) -> None:
    p = _write_modified(tmp_path, "[grids.Ridge]", "[grids.SVM]")
    with pytest.raises(T.ConfigError, match="알 수 없는 모델"):
        T.load_config(p)


def test_config_grid_key_prefix(tmp_path: Path) -> None:
    p = _write_modified(tmp_path, "model__alpha", "alpha")
    with pytest.raises(T.ConfigError, match="model__"):
        T.load_config(p)


def test_cli_overrides(cfg: T.Config) -> None:
    args = T.parse_args(["--seed", "7", "--cv-folds", "3", "--drop-duplicates"])
    new = T.apply_overrides(cfg, args)
    assert (new.seed, new.cv_folds, new.drop_duplicates) == (7, 3, True)
    assert new.test_size == cfg.test_size  # 지정하지 않은 값은 그대로


def test_cli_override_is_validated(cfg: T.Config) -> None:
    with pytest.raises(T.ConfigError, match="test_size"):
        T.apply_overrides(cfg, T.parse_args(["--test-size", "2"]))


# 데이터 스키마, 범주, 값 범위와 결측치 검증 테스트
def test_validate_ok(df: pd.DataFrame, cfg: T.Config) -> None:
    assert len(T.validate_data(df, cfg)) == len(df)


def test_validate_missing_column(df: pd.DataFrame, cfg: T.Config) -> None:
    with pytest.raises(T.DataValidationError, match="누락"):
        T.validate_data(df.drop(columns=["Sleep Hours"]), cfg)


def test_validate_bad_category(df: pd.DataFrame, cfg: T.Config) -> None:
    df.loc[0, "Extracurricular Activities"] = "Maybe"
    with pytest.raises(T.DataValidationError, match="허용되지 않은"):
        T.validate_data(df, cfg)


def test_validate_out_of_range_target(df: pd.DataFrame, cfg: T.Config) -> None:
    df.loc[0, cfg.target] = 500
    with pytest.raises(T.DataValidationError, match="범위"):
        T.validate_data(df, cfg)


def test_validate_normalizes_category_case(df: pd.DataFrame, cfg: T.Config) -> None:
    df.loc[0, "Extracurricular Activities"] = " yes "
    assert T.validate_data(df, cfg).loc[0, "Extracurricular Activities"] == "Yes"


def test_validate_drops_missing_rows(df: pd.DataFrame, cfg: T.Config) -> None:
    df.loc[3, "Hours Studied"] = np.nan
    assert len(T.validate_data(df, cfg)) == len(df) - 1


# 파이프라인 예측과 전체 학습·저장 흐름 테스트
def test_pipeline_fit_predict(df: pd.DataFrame, cfg: T.Config) -> None:
    pipe = T.build_pipeline(T.LinearRegression(), cfg).fit(df[cfg.features], df[cfg.target])
    assert pipe.predict(df[cfg.features]).shape == (len(df),)


def test_end_to_end(tmp_path: Path, df: pd.DataFrame, cfg: T.Config) -> None:
    # 임시 CSV로 실행해 평가 지표, 모델 파일, 로그가 생성확인.
    csv = tmp_path / "train.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "out"
    argv = ["--train", str(csv), "--output", str(out), "--cv-folds", "3", "--seed", "7"]
    assert T.main(argv) == 0
    meta = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert meta["holdout"]["rmse"] < meta["baseline_holdout"]["rmse"]
    assert meta["config"]["seed"] == 7  # CLI 덮어쓰기가 기록에 반영
    assert meta["config"]["cv_folds"] == 3
    model = joblib.load(out / "model.pkl")
    assert np.isfinite(model.predict(df[cfg.features].head())).all()
    assert (out / "train.log").exists()


def test_main_returns_1_on_missing_data(tmp_path: Path) -> None:
    # 입력 파일이나 설정이 잘못된 경우 main이 오류 코드 1을 반환확인.
    assert T.main(["--train", str(tmp_path / "nope.csv"), "--output", str(tmp_path / "o")]) == 1


def test_main_returns_1_on_bad_config(tmp_path: Path) -> None:
    argv = ["--config", str(tmp_path / "nope.toml"), "--output", str(tmp_path / "o")]
    assert T.main(argv) == 1
