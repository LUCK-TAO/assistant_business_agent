# Run the recovered stack from the project drive.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv\Scripts\python.exe'
$logs = Join-Path $root 'data\runtime_logs'
$env:TEMP = Join-Path $root 'data\downloads'
New-Item -ItemType Directory -Force -Path $logs,$env:TEMP | Out-Null
$env:TMP = $env:TEMP
$env:HF_HOME = "$env:TEMP\huggingface"
$env:TORCH_HOME = "$env:TEMP\torch"
$env:DOCLING_CACHE_DIR = "$env:TEMP\docling"
$env:XDG_CACHE_HOME = "$env:TEMP\cache"
$env:EASYOCR_MODULE_PATH = "$env:TEMP\easyocr"
$env:HF_HUB_DISABLE_XET = '1'
$env:PYTHONUTF8 = '1'
$env:PIP_CACHE_DIR = "$env:TEMP\pip"
if (!(Test-Path .env) -or !(Test-Path $python)) { throw 'Missing .env or .venv' }
docker compose start
if ($LASTEXITCODE -ne 0) { throw 'Check Docker Desktop and existing Compose containers' }
$stamp = Get-Date -Format yyyyMMdd-HHmmss
function Start-LocalAssistantService($label, $arguments) {
    Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput "$logs\$label-$stamp.out.log" -RedirectStandardError "$logs\$label-$stamp.err.log"
}
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*$python*" }
if (!($running | Where-Object { $_.CommandLine -like '*-m celery -A app.celery_app.celery_app worker*' })) {
    Start-LocalAssistantService celery '-m celery -A app.celery_app.celery_app worker --loglevel=INFO --pool=solo --concurrency=1'
}
if (!($running | Where-Object { $_.CommandLine -like '*-m uvicorn app.main:app*' })) {
    Start-LocalAssistantService api '-m uvicorn app.main:app --host 127.0.0.1 --port 8000'
}
for ($attempt=0; $attempt -lt 12; $attempt++) {
    Start-Sleep -Seconds 1
    try {
        $probe = Invoke-RestMethod http://127.0.0.1:8000/health/ready -TimeoutSec 5
        if ($probe.status -eq 'ready' -and $probe.components.postgresql.status -eq 'ok') {
            Write-Output 'Ready http://127.0.0.1:8000/ui'
            return
        }
    } catch { Write-Verbose $_.Exception.Message }
}
throw "Not ready. Check $logs"
