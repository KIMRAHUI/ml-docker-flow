#!/usr/bin/env bash
# 연구자 1 컨테이너 -> 호스트 ./shared 로 파일을 복사한다 (docker cp).
# 사용: bash scripts/transfer.sh   (프로젝트 루트에서 실행)
set -euo pipefail

CONTAINER="${1:-researcher1}"
SHARED_DIR="${2:-shared}"

if [[ "$(docker ps -a --filter "name=^/${CONTAINER}$" --format '{{.Names}}')" != "$CONTAINER" ]]; then
  echo "Container '$CONTAINER' not found. Run: docker compose up -d" >&2
  exit 1
fi

state="$(docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}}' "$CONTAINER")"
echo "Container state: $state"
if [[ "$state" != *"exit=0" ]]; then
  echo "Container did not finish successfully. Check: docker logs $CONTAINER" >&2
  exit 1
fi

mkdir -p "$SHARED_DIR"
docker cp "${CONTAINER}:/app/output/model.pkl"    "$SHARED_DIR/model.pkl"
docker cp "${CONTAINER}:/app/output/metrics.json" "$SHARED_DIR/metrics.json"
docker cp "${CONTAINER}:/app/data/test.csv"       "$SHARED_DIR/test.csv"

echo "Copied files:"
( cd "$SHARED_DIR" && sha256sum model.pkl metrics.json test.csv | cut -c1-12,65- )
