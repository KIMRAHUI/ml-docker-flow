# 연구자 1: 검증 + 튜닝 + model.pkl 생성 자동화 이미지
# 빌드 컨텍스트는 프로젝트 루트:
#   docker build -f researcher1/Dockerfile -t <DOCKERHUB_USER>/mission15-researcher1:1.0.0 \
#                -t <DOCKERHUB_USER>/mission15-researcher1:latest .
FROM python:3.13-slim

# uv 실행 파일만 공식 이미지에서 가져온다. 버전을 고정해 로컬(uv 0.13.1)과 맞춘다.
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv

# UV_PROJECT_ENVIRONMENT: 가상환경 위치(/opt/venv). 작업 폴더와 분리하고 PATH 에 넣어 python 이 이 환경을 쓰게 한다
# UV_LINK_MODE=copy: 캐시에서 복사해 설치 (도커 레이어 사이 하드링크 경고 방지)
# UV_PYTHON_DOWNLOADS=never: 베이스 이미지의 파이썬 3.13 만 사용 (몰래 다른 파이썬을 받지 않음)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH"

# 보안: 비루트 사용자로 실행
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

# 두 연구자가 공유하는 pyproject.toml(== 고정) + uv.lock (환경 일치의 핵심)
# --frozen: uv.lock 을 그대로 설치하고 수정하지 않는다 (잠금 파일과 다르면 실패)
# --no-default-groups: dev, notebook 그룹은 설치하지 않는다 (학습에 필요한 핵심 패키지만)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY --chown=appuser:appuser researcher1/train.py researcher1/config.py researcher1/modeling.py researcher1/config.toml ./
COPY --chown=appuser:appuser researcher1/data ./data
RUN mkdir -p /app/output && chown appuser:appuser /app/output

USER appuser
# 설정은 /app/config.toml (이미지에 포함). 일회성 변경은 인자로: docker run ... --seed 7
# 설정 파일 자체를 바꾸려면: -v ./my.toml:/app/config.toml:ro
# 실패 시 0이 아닌 종료 코드 -> compose 의 service_completed_successfully 가 정확히 동작
ENTRYPOINT ["python", "train.py"]
CMD ["--train", "data/train.csv", "--output", "output"]
