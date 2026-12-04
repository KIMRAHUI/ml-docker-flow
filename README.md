# ml-docker-flow

학생 성취도(`Performance Index`) 회귀 모델을 **연구자 1**이 학습해 Docker 이미지로 Docker Hub에 올리면, **연구자 2**가 그 이미지만으로 같은 환경에서 추론을 재현하는 워크플로우입니다.

- Docker Hub: https://hub.docker.com/r/kimrahui/mission15-researcher1 (`1.0.0`, `latest`)
- 최종 모델: `Ridge(alpha=0.1)`, hold-out RMSE `2.0103` (평균 예측 기준선 `19.4182`), R² `0.989`
- 추론 결과: `shared/result.csv` (3,000행, 컬럼 `Performance Index`)
- 상세 보고서: [docs/report.pdf](docs/report.pdf)

## 신경 쓴 부분

- 두 이미지 모두 `python:3.13-slim` + `uv:0.13.1` + 동일한 `pyproject.toml`·`uv.lock` (`uv sync --frozen`)으로 하위 의존성까지 맞췄습니다.
- `notebook`, `jupyter` 의존성 그룹을 분리해 학습 이미지(`researcher1`)에는 노트북 패키지를 넣지 않았습니다.
- 비루트 유저(`appuser`, uid 1000), `127.0.0.1` 로컬 바인딩, `HEALTHCHECK`, `depends_on: service_completed_successfully`, `.dockerignore`를 적용했습니다.
- 학습 시점의 패키지 버전을 `metrics.json`에 남기고, 추론 노트북에서 버전이 다르면 `EnvironmentMismatchError`로 멈추도록 했습니다.

## 전체 흐름

![전체 워크플로우](docs/architecture.png)

## 데이터 점검 및 모델링 요약

![모델별 RMSE 및 상관계수](docs/model_comparison.png)

- **중복 데이터 판단**: 학습 데이터(7,000행) 중 중복 64건(0.91%)이 있었으나, 유지/제거 시 선형회귀 CV RMSE가 `2.0428` vs `2.0459`로 차이가 미미하고 입력값이 좁은 범위의 정수라 우연한 일치로 판단해 유지했습니다. 학습·테스트 간 평균과 KS 검정에서도 분포 차이는 없었습니다.
- **전처리·누수 방지**: `Extracurricular Activities`는 0/1 인코딩, 수치형 4개는 표준화하고 모델과 하나의 `Pipeline`으로 묶어 5-fold CV 각 fold의 학습 구간에서만 fit되도록 했습니다.
- **모델 선택**: 입력 변수 간 최대 상관이 `0.018`로 다중공선성이 없었고, 4개 모델(LinearRegression, Ridge, GradientBoosting, RandomForest)을 5-fold CV와 GridSearch로 비교해 `Ridge(alpha=0.1)`를 선택했습니다. hold-out 기준 RMSE `2.0103`, MAE `1.59`, R² `0.989`, 잔차 평균 `-0.008`이며 Windows 로컬과 Linux 컨테이너에서 같은 seed(`42`)로 동일 결과가 재현됩니다.

## 폴더 구조

```text
ml-docker-flow/
├─ docker-compose.yml            # 연구자 1 이미지(Hub) + 연구자 2 JupyterLab 구성
├─ .env.example                  # DOCKERHUB_USER, TAG (복사해서 .env 로 사용)
├─ .gitignore                    # .env, .venv, 런타임 아티팩트 제외
├─ .dockerignore                 # 빌드 컨텍스트 최적화 (.git, .venv, notebooks 등 제외)
├─ pyproject.toml                # 의존성(== 고정) + ruff / mypy 설정 ← 환경 일치의 기준
├─ uv.lock                       # 하위 의존성까지 고정한 잠금 파일 (두 이미지가 이 파일로 설치)
├─ requirements.txt              # 같은 핵심 버전을 적은 참고용 (도커는 사용하지 않음)
├─ requirements-extra.txt        # 노트북 전용 패키지 버전 참고용 (도커는 사용하지 않음)
├─ researcher1/
│  ├─ Dockerfile                 # train.py 를 실행하는 학습 이미지
│  ├─ train.py                   # 진입점: 데이터 검증 → 모델 비교 → model.pkl 저장
│  ├─ config.py, config.toml     # 설정 로드·검증 / 설정값(seed, 값 범위, 탐색 후보)
│  ├─ modeling.py                # 데이터 검증, Pipeline, 지표, 저장
│  ├─ data/train.csv, test.csv
│  ├─ notebooks/research_1.ipynb # EDA, 전처리, 모델링 과정
│  └─ tests/                     # pytest 단위 테스트 (설정·검증·학습 파이프라인)
├─ researcher2/
│  ├─ Dockerfile                 # 추론용 JupyterLab 이미지
│  └─ notebooks/inference.ipynb  # 환경 검증 + 추론 → shared/result.csv
├─ scripts/
│  └─ transfer.ps1, transfer.sh  # docker cp: 종료된 컨테이너 → 호스트 ./shared (SHA-256 해시 출력)
├─ docs/
│  ├─ report.pdf                 # 분석·설계 상세 보고서
│  ├─ architecture.png           # 전체 워크플로우 다이어그램
│  └─ model_comparison.png       # 모델별 RMSE 및 상관계수 차트
└─ shared/                       # 호스트 공유 폴더 (model.pkl, metrics.json, test.csv, result.csv)
```

## 준비물

- Docker Desktop (실행 중이어야 합니다)
- PowerShell (Windows) 또는 Bash (macOS/Linux)
- 개발 도구(`uv`)는 코드를 수정할 때만 필요하며, 이미지를 받아 실행하는 데는 필요하지 않습니다.

## 설계 1 — Python·패키지 버전 일치

| 장치 | 내용 |
|---|---|
| 같은 베이스 이미지 | 두 Dockerfile 모두 `python:3.13-slim` |
| 같은 잠금 파일 | 두 이미지가 같은 `pyproject.toml`과 `uv.lock`으로 `uv sync --frozen`을 실행해 설치합니다. 핵심 패키지는 `==`로 고정하고, 하위 의존성은 `uv.lock`이 고정합니다. |
| 그룹 분리 | 노트북 전용 패키지(`matplotlib`, `ipykernel`, `jupyterlab`)는 별도 그룹으로 두어 연구자 2 이미지에만 설치합니다. |
| 기록 | 연구자 1이 학습 시점의 패키지 버전을 `metrics.json`에 저장합니다. |
| 검증 | `inference.ipynb`가 기록된 버전과 현재 컨테이너 버전을 비교해, 다르면 추론하지 않고 멈춥니다. (`scikit-learn` 버전 경고도 오류로 처리합니다.) |

처음에는 `requirements.txt` + `pip`로 전체 흐름을 검증했고, 이후 `uv.lock`으로 하위 의존성까지 고정하는 방식으로 전환했습니다. 두 방식 모두 hold-out RMSE `2.0103`과 3,000행 추론 결과가 동일했으며, `requirements*.txt`는 비교 참고용으로 남겨 두었습니다.

## 설계 2 — 컨테이너 간 파일 전달

```text
researcher1 컨테이너 ──docker cp──▶ 호스트 ./shared ◀──볼륨──▶ researcher2 컨테이너
 (/app/output/model.pkl,          (두 컨테이너가 같은 폴더를       (/workspace/shared)
  /app/output/metrics.json,        /workspace/shared 로 마운트)
  /app/data/test.csv)
```

- `researcher1`은 학습이 끝나면 종료 상태로 남도록 `restart: "no"`로 두었고, `researcher2`는 `condition: service_completed_successfully`로 학습이 정상 종료(종료 코드 0)된 뒤에만 시작합니다.
- `scripts/transfer.ps1`(또는 `transfer.sh`)가 종료된 컨테이너의 종료 코드를 확인한 뒤 `docker cp`로 `model.pkl`, `metrics.json`, `test.csv`를 `./shared`에 복사하고 SHA-256 해시를 출력합니다.
- `model.pkl`은 전처리가 포함된 `scikit-learn Pipeline`이라 원본 `test.csv`를 그대로 넣으면 됩니다.

> **참고**: 여기서는 종료된 컨테이너에서 파일을 꺼내는 `docker cp` 흐름을 확인하기 위해 `transfer` 스크립트 단계를 두었습니다. 실제 운영 환경이라면 `train.py --output /workspace/shared`로 볼륨에 바로 저장하거나 S3·MLflow 같은 외부 저장소로 넘기는 편이 더 단순합니다.

## 실행 방법

### 연구자 1 — 이미지 빌드와 업로드

```powershell
$u = "kimrahui"
docker build -f researcher1/Dockerfile -t $u/mission15-researcher1:1.0.0 -t $u/mission15-researcher1:latest .
docker run --rm $u/mission15-researcher1:1.0.0    # 이미지 안에서 학습이 되는지 확인 (종료 코드 0)
docker login
docker push $u/mission15-researcher1:1.0.0
docker push $u/mission15-researcher1:latest
```

### 연구자 2 — 추론 재현

```powershell
Copy-Item .env.example .env                 # 최초 1회 (macOS/Linux: cp .env.example .env)
docker compose up -d --build                # Hub 에서 연구자 1 이미지를 받아 학습 → 종료 → researcher2 시작
docker compose ps -a                        # researcher1 = Exited (0), researcher2 = Up (healthy)
.\scripts\transfer.ps1                      # macOS/Linux: bash scripts/transfer.sh
# 브라우저: http://localhost:8888 → notebooks/inference.ipynb 를 위에서부터 실행
Get-ChildItem shared                        # model.pkl, metrics.json, test.csv, result.csv
docker compose down                         # 컨테이너 정리 (shared\ 의 파일은 남습니다)
```

정상 실행 시 노트북 마지막에 `shape (3000, 1)`이 출력되고 `shared/result.csv`가 생성됩니다.

### Hub Pull 리허설 (로컬 이미지·공유 파일이 없는 클린 환경 검증)

```powershell
docker compose down
docker rmi kimrahui/mission15-researcher1:1.0.0 kimrahui/mission15-researcher1:latest
Remove-Item shared\model.pkl, shared\metrics.json, shared\test.csv -ErrorAction SilentlyContinue
docker compose up -d --build                # Hub 에서 pull 되는지 확인 (Image ... Pulled)
```

## 개발 도구 (코드 수정 시)

```powershell
uv sync                                     # 개발 환경(.venv) 생성
uv run pytest                               # 단위 테스트 실행
uv run ruff format .; uv run ruff check --fix .
uv run mypy researcher1/train.py
```

패키지 버전을 변경할 때는 `pyproject.toml`을 수정하고 `uv lock`으로 잠금 파일을 갱신한 뒤, 두 이미지를 모두 다시 빌드합니다.

## 문제 해결

| 증상 | 원인 / 해결 |
|---|---|
| `DOCKERHUB_USER 를 설정하세요` | `.env`가 없음 → `Copy-Item .env.example .env` |
| `failed to connect to the docker API` | Docker Desktop이 꺼져 있음 → 실행 후 `docker info`로 확인 |
| `transfer.ps1`이 `not found` 출력 | 컨테이너가 없음 → `docker compose up -d` 먼저 실행 |
| `transfer.ps1`이 `did not finish successfully` 출력 | 학습 실패 → `docker logs researcher1`로 원인 확인 |
| 노트북에서 `EnvironmentMismatchError` | 두 이미지의 `uv.lock`이 다름 → 같은 파일로 두 이미지를 다시 빌드 |
| 노트북이 `shared`에 파일이 없다고 함 | `transfer.ps1` / `transfer.sh`를 아직 실행하지 않음 |
| `docker compose up`이 이미지를 못 찾음 | 이미지 이름·태그(`docker images`) 및 Docker Hub Public 여부 확인 |
