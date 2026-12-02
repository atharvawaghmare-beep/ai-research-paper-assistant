<#
.SYNOPSIS
  Public demo link (Phase 22): makes the app on this laptop reachable from any
  other device through a temporary https address (Cloudflare quick tunnel).

.DESCRIPTION
  1. Builds the frontend for the link (API at the same address: /api/v1) into frontend/dist-demo.
  2. Serves it with `vite preview` on 127.0.0.1:4173, which forwards /api to the
     backend on 127.0.0.1:8000 (frontend/vite.config.ts) - the backend itself is
     never exposed to the internet.
  3. Opens a Cloudflare quick tunnel to that port and prints the https address.

  The address is random and changes every time the link is started; anyone who
  has it can open the app (they still need an account to see anything). Stop the
  link when the demo is over:  .\scripts\demo-link.ps1 -Stop

  Needs: the backend running on port 8000 (with Postgres and Ollama), Node.js,
  and cloudflared (downloaded to %LOCALAPPDATA%\Programs\cloudflared\ if missing,
  from Cloudflare's GitHub releases).

.EXAMPLE
  .\scripts\demo-link.ps1          # start, prints the link
  .\scripts\demo-link.ps1 -Stop    # stop the link
#>
param([switch]$Stop, [switch]$SkipBuild)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$frontend = Join-Path $repo 'frontend'
$state = Join-Path $env:TEMP 'marginal-demo-link.json'
$cloudflared = Join-Path $env:LOCALAPPDATA 'Programs\cloudflared\cloudflared.exe'

function Stop-DemoLink {
    if (-not (Test-Path $state)) { Write-Host 'No demo link is running.'; return }
    $saved = Get-Content $state -Raw | ConvertFrom-Json
    foreach ($procId in @($saved.preview_pid, $saved.tunnel_pid)) {
        if ($procId) { & taskkill.exe /PID $procId /T /F 2>$null | Out-Null }
    }
    Remove-Item $state -Force
    Write-Host 'Demo link stopped.'
}

if ($Stop) { Stop-DemoLink; return }
if (Test-Path $state) { Write-Host 'A demo link was already running - stopping it first.'; Stop-DemoLink }

try {
    $health = Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/health' -TimeoutSec 10
    Write-Host "Backend: $($health.status), database $($health.database)"
} catch {
    throw 'The backend is not running on port 8000 - start Postgres, Ollama and the backend first.'
}

if (-not (Test-Path $cloudflared)) {
    Write-Host 'Downloading cloudflared (Cloudflare tunnel client)...'
    New-Item -ItemType Directory -Force (Split-Path $cloudflared) | Out-Null
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile $cloudflared -UseBasicParsing
    if ((Get-AuthenticodeSignature $cloudflared).Status -ne 'Valid') { Remove-Item $cloudflared; throw 'cloudflared download is not validly signed - not using it.' }
}

$logs = Join-Path $env:TEMP 'marginal-demo-link'
New-Item -ItemType Directory -Force $logs | Out-Null

if (-not $SkipBuild) {
    Write-Host 'Building the frontend for the link...'
    # Through cmd with a log file: Vite prints notices (e.g. chunk sizes) on
    # stderr, which Windows PowerShell 5.1 would otherwise treat as errors.
    $build = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', "set VITE_API_BASE_URL=/api/v1&& npx.cmd vite build --outDir dist-demo --emptyOutDir > `"$logs\build.log`" 2>&1" -WorkingDirectory $frontend -WindowStyle Hidden -Wait -PassThru
    if ($build.ExitCode -ne 0) { throw "Frontend build failed - see $logs\build.log" }
    Select-String -Path "$logs\build.log" -Pattern 'built in' | ForEach-Object { Write-Host "  $($_.Line.Trim())" }
}
$tunnelLog = Join-Path $logs 'cloudflared.log'
Remove-Item $tunnelLog -ErrorAction SilentlyContinue

$preview = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', "npx.cmd vite preview --outDir dist-demo > `"$logs\preview.log`" 2>&1" -WorkingDirectory $frontend -WindowStyle Hidden -PassThru
for ($i = 0; $i -lt 60; $i++) {
    try { Invoke-WebRequest 'http://127.0.0.1:4173/' -UseBasicParsing -TimeoutSec 3 | Out-Null; break } catch { Start-Sleep -Seconds 1 }
}

$tunnel = Start-Process -FilePath $cloudflared -ArgumentList 'tunnel', '--url', 'http://127.0.0.1:4173', '--no-autoupdate', '--logfile', "`"$tunnelLog`"" -WindowStyle Hidden -PassThru
@{ preview_pid = $preview.Id; tunnel_pid = $tunnel.Id; started = (Get-Date).ToString('s') } | ConvertTo-Json | Set-Content $state

$url = $null
for ($i = 0; $i -lt 60 -and -not $url; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $tunnelLog) {
        $found = Select-String -Path $tunnelLog -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -AllMatches | Select-Object -First 1
        if ($found) { $url = $found.Matches[0].Value }
    }
}
if (-not $url) { Stop-DemoLink; throw "No tunnel address appeared - see $tunnelLog" }

Write-Host 'Waiting for the link to answer...'
for ($i = 0; $i -lt 60; $i++) {
    try { Invoke-WebRequest "$url/" -UseBasicParsing -TimeoutSec 10 | Out-Null; break } catch { Start-Sleep -Seconds 2 }
}
$saved = Get-Content $state -Raw | ConvertFrom-Json
$saved | Add-Member -NotePropertyName url -NotePropertyValue $url -Force
$saved | ConvertTo-Json | Set-Content $state
Write-Host ''
Write-Host "Demo link: $url" -ForegroundColor Green
Write-Host 'Open it on any device. Stop it afterwards with: .\scripts\demo-link.ps1 -Stop'
