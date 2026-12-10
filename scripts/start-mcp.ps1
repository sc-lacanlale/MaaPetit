<#
.SYNOPSIS
  Start the MaaPetit MCP server on 127.0.0.1 and (optionally) a Cloudflare quick tunnel.

.DESCRIPTION
  Creates tools\maapetit-mcp\.venv on first run (Python 3.12), installs its requirements,
  starts `python -m maapetit_mcp`, waits for it, then starts
  `cloudflared tunnel --url http://127.0.0.1:<port>` and prints the public MCP URL and
  where the bearer token is stored. Ctrl+C stops the server and the tunnel.

  The game runs elevated, and Windows drops input sent from a non-elevated process to an
  elevated window, so this script relaunches itself as administrator unless -NoElevate.

  Works in Windows PowerShell 5.1 and PowerShell 7.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\start-mcp.ps1

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\start-mcp.ps1 -NoTunnel -Record
#>
[CmdletBinding()]
param(
    [int]$Port = 8765,
    [string]$Root = "",
    [string]$Python = "",
    [string[]]$GameDir = @(),
    [switch]$NoTunnel,
    [switch]$NoElevate,
    [switch]$Record,
    [switch]$Reinstall,
    [switch]$ShowToken,
    [string[]]$ServerArgs = @()
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2.0

function Write-Step([string]$Message) {
    Write-Host ("[mcp] " + $Message) -ForegroundColor Cyan
}

function Test-Admin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Quote-Arg([string]$Value) {
    if ($Value -match '[\s"]') { return '"' + ($Value -replace '"', '\"') + '"' }
    return $Value
}

if (-not $NoElevate -and -not (Test-Admin)) {
    Write-Step "Relaunching as administrator (the game runs elevated; input from a non-elevated process is blocked)."
    $relaunch = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", (Quote-Arg $PSCommandPath))
    foreach ($entry in $PSBoundParameters.GetEnumerator()) {
        $value = $entry.Value
        if ($value -is [System.Management.Automation.SwitchParameter]) {
            if ($value.IsPresent) { $relaunch += "-" + $entry.Key }
        } elseif ($value -is [array]) {
            foreach ($item in $value) { $relaunch += "-" + $entry.Key; $relaunch += (Quote-Arg ([string]$item)) }
        } else {
            $relaunch += "-" + $entry.Key
            $relaunch += (Quote-Arg ([string]$value))
        }
    }
    $shell = (Get-Process -Id $PID).Path
    Start-Process -FilePath $shell -Verb RunAs -ArgumentList ($relaunch -join " ")
    exit 0
}

if (-not $Root) { $Root = Split-Path -Parent $PSScriptRoot }
$Root = (Resolve-Path $Root).Path
$ToolDir = Join-Path $Root "tools\maapetit-mcp"
$Venv = Join-Path $ToolDir ".venv"
$VenvPython = Join-Path $Venv "Scripts\python.exe"
$Requirements = Join-Path $ToolDir "requirements.txt"
$McpDebug = Join-Path $Root "debug\mcp"
$TokenFile = Join-Path $McpDebug "token.txt"

if (-not (Test-Path (Join-Path $Root "interface.json"))) { throw "No interface.json in $Root. Pass -Root <MaaPetit folder>." }
if (-not (Test-Path $Requirements)) { throw "Missing $Requirements. Copy tools\maapetit-mcp into $Root." }
New-Item -ItemType Directory -Force -Path $McpDebug | Out-Null

function Find-Python {
    if ($Python) { return @($Python) }
    # Windows PowerShell turns redirected native stderr into errors; probing must not stop the script.
    $ErrorActionPreference = "Continue"
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -c "import sys" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { return @("py", "-3.12") }
    }
    foreach ($name in @("python3.12", "python")) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command) {
            $version = & $command.Source -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ("$version".Trim() -eq "3.12") { return @($command.Source) }
        }
    }
    return @()
}

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw ("Command failed (" + $LASTEXITCODE + "): " + $Exe + " " + ($Arguments -join " ")) }
}

function Install-Environment {
    $stamp = Join-Path $Venv ".requirements.sha256"
    $hash = (Get-FileHash -Algorithm SHA256 $Requirements).Hash
    if ($Reinstall -and (Test-Path $Venv)) {
        Write-Step "Removing $Venv"
        Remove-Item -Recurse -Force $Venv
    }
    if ((Test-Path $VenvPython) -and (Test-Path $stamp) -and ((Get-Content $stamp -Raw).Trim() -eq $hash)) { return }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not (Test-Path $VenvPython)) {
        $found = @(Find-Python)
        if ($found.Count -gt 0) {
            Write-Step ("Creating " + $Venv + " with " + ($found -join " "))
            $venvArgs = @($found | Select-Object -Skip 1) + @("-m", "venv", $Venv)
            Invoke-Checked $found[0] $venvArgs
        } elseif ($uv) {
            Write-Step "Creating $Venv with uv (downloads Python 3.12 if needed)"
            Invoke-Checked $uv.Source @("venv", "--python", "3.12", $Venv)
        } else {
            throw "Python 3.12 not found. Install it (winget install Python.Python.3.12) or pass -Python C:\path\to\python.exe."
        }
    }
    Write-Step "Installing requirements (first run downloads MaaFramework, OpenCV and the MCP SDK)"
    if ($uv -and -not (Test-Path (Join-Path $Venv "Scripts\pip.exe"))) {
        Invoke-Checked $uv.Source @("pip", "install", "--python", $VenvPython, "-r", $Requirements)
    } else {
        Invoke-Checked $VenvPython @("-m", "pip", "install", "--disable-pip-version-check", "-q", "--upgrade", "pip")
        Invoke-Checked $VenvPython @("-m", "pip", "install", "--disable-pip-version-check", "-r", $Requirements)
    }
    Set-Content -Path $stamp -Value $hash -Encoding ASCII
}

function Find-Cloudflared {
    $command = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $local = Join-Path $ToolDir "bin\cloudflared.exe"
    if (Test-Path $local) { return $local }
    Write-Step "cloudflared not found; downloading the official Windows build to $local"
    New-Item -ItemType Directory -Force -Path (Split-Path $local) | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    Invoke-WebRequest -Uri $url -OutFile $local -UseBasicParsing
    return $local
}

function Wait-Health([System.Diagnostics.Process]$Process, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { return $false }
        try {
            $reply = Invoke-WebRequest -Uri ("http://127.0.0.1:" + $Port + "/healthz") -UseBasicParsing -TimeoutSec 2
            if ($reply.StatusCode -eq 200) { return $true }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    return $false
}

function Wait-TunnelUrl([System.Diagnostics.Process]$Process, [string]$LogFile, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { return "" }
        if (Test-Path $LogFile) {
            $text = Get-Content $LogFile -Raw -ErrorAction SilentlyContinue
            if ($text) {
                $match = [regex]::Match($text, "https://[a-z0-9-]+\.trycloudflare\.com")
                if ($match.Success) { return $match.Value }
            }
        }
        Start-Sleep -Milliseconds 500
    }
    return ""
}

Install-Environment

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$serverOut = Join-Path $McpDebug ("server-" + $stamp + ".log")
$serverErr = Join-Path $McpDebug ("server-" + $stamp + ".err.log")
$arguments = @("-m", "maapetit_mcp", "--root", (Quote-Arg $Root), "--port", [string]$Port)
foreach ($dir in $GameDir) { $arguments += @("--game-dir", (Quote-Arg $dir)) }
if ($Record) { $arguments += "--record" }
$arguments += $ServerArgs

Invoke-Checked $VenvPython @("-m", "maapetit_mcp", "--root", $Root, "--print-token") | Out-Null

Write-Step ("Starting the MCP server on http://127.0.0.1:" + $Port + "/mcp (logs: " + $serverErr + ")")
$server = Start-Process -FilePath $VenvPython -ArgumentList ($arguments -join " ") -WorkingDirectory $ToolDir `
    -RedirectStandardOutput $serverOut -RedirectStandardError $serverErr -WindowStyle Hidden -PassThru
$tunnel = $null
try {
    if (-not (Wait-Health $server 90)) {
        if (Test-Path $serverErr) { Get-Content $serverErr -Tail 30 | Write-Host }
        throw "The MCP server did not become healthy. See $serverErr."
    }
    $publicUrl = ""
    if (-not $NoTunnel) {
        $cloudflared = Find-Cloudflared
        $tunnelLog = Join-Path $McpDebug ("cloudflared-" + $stamp + ".log")
        $tunnelOut = Join-Path $McpDebug ("cloudflared-" + $stamp + ".out.log")
        Write-Step "Starting the Cloudflare quick tunnel"
        $tunnel = Start-Process -FilePath $cloudflared `
            -ArgumentList ("tunnel --no-autoupdate --url http://127.0.0.1:" + $Port) `
            -RedirectStandardError $tunnelLog -RedirectStandardOutput $tunnelOut -WindowStyle Hidden -PassThru
        $publicUrl = Wait-TunnelUrl $tunnel $tunnelLog 60
        if (-not $publicUrl) {
            if (Test-Path $tunnelLog) { Get-Content $tunnelLog -Tail 30 | Write-Host }
            throw "cloudflared did not report a trycloudflare.com URL. See $tunnelLog."
        }
    }

    Write-Host ""
    Write-Host "MaaPetit MCP is running." -ForegroundColor Green
    Write-Host ("  Local URL : http://127.0.0.1:" + $Port + "/mcp")
    if ($publicUrl) {
        Write-Host ("  Public URL: " + $publicUrl + "/mcp") -ForegroundColor Green
        Write-Host "              (a new URL every time the tunnel starts)"
    }
    Write-Host ("  Token file: " + $TokenFile)
    Write-Host  "  Header    : Authorization: Bearer <contents of the token file>"
    if ($ShowToken) { Write-Host ("  Token     : " + (Get-Content $TokenFile -Raw).Trim()) }
    Write-Host ("  Server log: " + $serverErr)
    Write-Host ""
    Write-Host "Press Ctrl+C to stop the server and the tunnel."

    while ($true) {
        Start-Sleep -Seconds 2
        if ($server.HasExited) {
            Write-Host "The MCP server exited (code $($server.ExitCode)). Last log lines:" -ForegroundColor Yellow
            if (Test-Path $serverErr) { Get-Content $serverErr -Tail 30 | Write-Host }
            break
        }
        if ($tunnel -and $tunnel.HasExited) {
            Write-Host "cloudflared exited; the public URL no longer works. Restart this script." -ForegroundColor Yellow
            break
        }
    }
} finally {
    foreach ($process in @($tunnel, $server)) {
        if ($process -and -not $process.HasExited) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Step "Stopped."
}
