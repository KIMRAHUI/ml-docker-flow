# 연구자 1 컨테이너 -> 호스트 ./shared 로 파일을 복사한다 (docker cp).
# 사용: .\scripts\transfer.ps1            (프로젝트 루트에서 실행)
[CmdletBinding()]
param(
    [string]$Container = "researcher1",
    [string]$SharedDir = "shared"
)
$ErrorActionPreference = "Stop"

# (컨테이너 안 경로) -> (호스트 파일명)
$files = @(
    @{ Src = "/app/output/model.pkl";    Dst = "model.pkl" },
    @{ Src = "/app/output/metrics.json"; Dst = "metrics.json" },
    @{ Src = "/app/data/test.csv";       Dst = "test.csv" }
)

# 컨테이너가 있는지 먼저 확인한다 (종료된 컨테이너도 docker cp 가능)
$found = docker ps -a --filter "name=^/$Container$" --format "{{.Names}}"
if ($found -ne $Container) {
    throw "Container '$Container' not found. Run: docker compose up -d"
}
$state = docker inspect -f "{{.State.Status}} exit={{.State.ExitCode}}" $Container
Write-Host "Container state: $state"
if ($state -notmatch "exit=0") {
    throw "Container did not finish successfully ($state). Check: docker logs $Container"
}

New-Item -ItemType Directory -Force -Path $SharedDir | Out-Null

foreach ($f in $files) {
    $dst = Join-Path $SharedDir $f.Dst
    docker cp "${Container}:$($f.Src)" $dst
    if ($LASTEXITCODE -ne 0) { throw "docker cp failed: $($f.Src)" }
}

Write-Host ""
Write-Host "Copied files:"
Get-ChildItem $SharedDir | ForEach-Object {
    $hash = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.Substring(0, 12)
    "{0,-14} {1,8} bytes  sha256={2}..." -f $_.Name, $_.Length, $hash
}
