# 연구자 2: 추론용 JupyterLab 이미지
# 연구자 1 이미지와 같은 베이스(python:3.13-slim) + 같은 pyproject.toml / uv.lock 으로 버전을 맞춘다.
# 빌드 컨텍스트는 프로젝트 루트:
#   docker build -f researcher2/Dockerfile -t mission15-researcher2:1.0.0 .
FROM python:3.13-slim

# uv 실행 파일만 공식 이미지에서 가져온다. 버전을 고정해 로컬(uv 0.13.1)과 맞춘다.
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv

LABEL org.opencontainers.image.title="mission15-researcher2" \
      org.opencontainers.image.description="Inference notebook environment (JupyterLab)"

# UV_PROJECT_ENVIRONMENT: 가상환경 위치(/opt/venv). 작업 폴더와 분리하고 PATH 에 넣어 python 이 이 환경을 쓰게 한다
# UV_LINK_MODE=copy: 캐시에서 복사해 설치 (도커 레이어 사이 하드링크 경고 방지)
# UV_PYTHON_DOWNLOADS=never: 베이스 이미지의 파이썬 3.13 만 사용 (몰래 다른 파이썬을 받지 않음)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH" \
    SHARED_DIR=/workspace/shared

# 보안: 비루트 사용자로 실행 (연구자 1 이미지와 동일한 uid)
RUN useradd --create-home --uid 1000 appuser
WORKDIR /workspace

# 연구자 1 과 같은 pyproject.toml + uv.lock (환경 일치의 핵심). 핵심 패키지는 연구자 1 과 같은 버전
# 여기에 노트북 전용 그룹을 더한다: notebook(matplotlib, ipykernel) + jupyter(jupyterlab)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --group notebook --group jupyter --no-install-project

COPY --chown=appuser:appuser researcher2/notebooks ./notebooks
RUN mkdir -p /workspace/shared && chown -R appuser:appuser /workspace

USER appuser
EXPOSE 8888

# 로컬 학습용이므로 토큰을 끈다. 호스트에는 127.0.0.1 로만 공개한다(docker-compose.yml 참고).
# 외부에 공개되는 서버에서는 이 설정을 그대로 쓰지 말 것.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--ServerApp.token=", "--ServerApp.password=", "--ServerApp.root_dir=/workspace"]

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8888/api', timeout=3)"
