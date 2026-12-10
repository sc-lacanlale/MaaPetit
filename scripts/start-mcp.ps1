<#
.SYNOPSIS
  Start the MaaPetit MCP server on 127.0.0.1 and (optionally) a Cloudflare quick tunnel.

.DESCRIPTION
  First run sets up Python for the server:
  - a full Python 3.12 (py -3.12, %LOCALAPPDATA%\Programs\Python\Python312, PATH, or -Python)
    gets tools\maapetit-mcp\.venv with requirements.txt;
  - otherwise MaaPetit's embedded python\python.exe is used as is: pip is bootstrapped into
    tools\maapetit-mcp\.pip and the MCP SDK installed into tools\maapetit-mcp\.deps, and
    embedded.py adds those folders at run time. MaaPetit's own Python is not modified.
  Then it starts the server, waits for it, then starts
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
$VenvStamp = Join-Path $Venv ".requirements.sha256"
$Requirements = Join-Path $ToolDir "requirements.txt"
$ServerRequirements = Join-Path $ToolDir "requirements-server.txt"
$Launcher = Join-Path $ToolDir "embedded.py"
$DepsDir = Join-Path $ToolDir ".deps"
$DepsStamp = Join-Path $DepsDir ".requirements.sha256"
$PipDir = Join-Path $ToolDir ".pip"
$Downloads = Join-Path $ToolDir ".downloads"
# Bytecode caches go here rather than next to MaaPetit's own packages. -X works even when a ._pth
# file puts the interpreter in isolated mode, where PYTHON* environment variables are ignored.
$PyCacheArgs = @("-X", ("pycache_prefix=" + (Join-Path $ToolDir ".pycache")))
$BundledPython = Join-Path $Root "python\python.exe"
$McpDebug = Join-Path $Root "debug\mcp"
$TokenFile = Join-Path $McpDebug "token.txt"
$TunnelUrlFile = Join-Path $McpDebug "tunnel-url.txt"
$TokenEnv = "MAAPETIT_MCP_TOKEN"
$MinTokenLength = 16

if (-not (Test-Path (Join-Path $Root "interface.json"))) { throw "No interface.json in $Root. Pass -Root <MaaPetit folder>." }
foreach ($file in @($Requirements, $ServerRequirements, $Launcher)) {
    if (-not (Test-Path $file)) { throw "Missing $file. Copy the whole tools\maapetit-mcp folder into $Root." }
}
New-Item -ItemType Directory -Force -Path $McpDebug | Out-Null

function Invoke-Checked([string]$Exe, [string[]]$Arguments, [switch]$Silent) {
    # Native output must not leak into callers' return values.
    if ($Silent) { & $Exe @Arguments | Out-Null } else { & $Exe @Arguments | Out-Host }
    if ($LASTEXITCODE -ne 0) { throw ("Command failed (" + $LASTEXITCODE + "): " + $Exe + " " + ($Arguments -join " ")) }
}

function Get-Download([string]$Url, [string]$OutFile) {
    New-Item -ItemType Directory -Force -Path (Split-Path $OutFile) | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
}

function Get-FilesHash([string[]]$Paths) {
    return (($Paths | ForEach-Object { (Get-FileHash -Algorithm SHA256 $_).Hash }) -join "-")
}

function Get-PythonInfo([string]$Exe, [string[]]$PrefixArgs) {
    # Windows PowerShell turns redirected native stderr into errors; probing must not stop the script.
    $ErrorActionPreference = "Continue"
    $probe = "import sys,importlib.util as u; print('%d.%d' % sys.version_info[:2]); " +
        "print(int(bool(u.find_spec('venv') and u.find_spec('ensurepip')))); print(sys.executable)"
    try {
        $lines = @(& $Exe @PrefixArgs -c $probe 2>$null)
    } catch {
        return $null
    }
    if ($LASTEXITCODE -ne 0 -or $lines.Count -lt 3) { return $null }
    return New-Object PSObject -Property @{
        Exe = $Exe; PrefixArgs = $PrefixArgs; Version = ([string]$lines[0]).Trim()
        HasVenv = (([string]$lines[1]).Trim() -eq "1"); Executable = ([string]$lines[2]).Trim()
    }
}

function Select-Python {
    # Prefer a full Python 3.12 (venv); otherwise use a 3.12 without venv, such as MaaPetit's
    # embedded python\python.exe, with private .pip/.deps folders.
    $tries = @()
    if ($Python) {
        $tries += New-Object PSObject -Property @{ Exe = $Python; PrefixArgs = $PyCacheArgs }
    } else {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $tries += New-Object PSObject -Property @{ Exe = "py"; PrefixArgs = @("-3.12") + $PyCacheArgs }
        }
        $paths = @()
        if ($env:LOCALAPPDATA) { $paths += Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe" }
        if ($env:ProgramFiles) { $paths += Join-Path $env:ProgramFiles "Python312\python.exe" }
        foreach ($name in @("python3.12", "python")) {
            $command = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($command) { $paths += $command.Source }
        }
        $paths += $BundledPython
        foreach ($path in $paths) {
            if (Test-Path $path) { $tries += New-Object PSObject -Property @{ Exe = $path; PrefixArgs = $PyCacheArgs } }
        }
    }
    $fallback = $null
    $seen = @()
    foreach ($try in $tries) {
        $info = Get-PythonInfo $try.Exe $try.PrefixArgs
        if ($null -eq $info) { continue }
        $seen += ($info.Executable + " (" + $info.Version + ")")
        if ($info.Version -ne "3.12") { continue }
        if ($info.HasVenv) { return New-Object PSObject -Property @{ Mode = "venv"; Info = $info } }
        if ($null -eq $fallback) { $fallback = $info }
    }
    if ($null -ne $fallback) { return New-Object PSObject -Property @{ Mode = "embedded"; Info = $fallback } }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv -and -not $Python) { return New-Object PSObject -Property @{ Mode = "uv"; Info = $uv } }
    $found = "none"
    if ($seen.Count -gt 0) { $found = $seen -join ", " }
    throw ("No usable Python 3.12 found (looked at: " + $found + "). MaaPetit's python\python.exe is used " +
        "automatically when present; otherwise install Python 3.12 or pass -Python C:\path\to\python.exe.")
}

function Install-Venv($Choice) {
    if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv }
    if ($Choice.Mode -eq "uv") {
        Write-Step "Creating $Venv with uv (downloads Python 3.12 if needed)"
        Invoke-Checked $Choice.Info.Source @("venv", "--python", "3.12", $Venv)
        Write-Step "Installing requirements (first run downloads MaaFramework, OpenCV and the MCP SDK)"
        Invoke-Checked $Choice.Info.Source @("pip", "install", "--python", $VenvPython, "-r", $Requirements)
    } else {
        Write-Step ("Creating " + $Venv + " with " + $Choice.Info.Executable)
        Invoke-Checked $Choice.Info.Exe (@($Choice.Info.PrefixArgs) + @("-m", "venv", $Venv))
        Write-Step "Installing requirements (first run downloads MaaFramework, OpenCV and the MCP SDK)"
        Invoke-Checked $VenvPython @("-m", "pip", "install", "--disable-pip-version-check", "-q", "--upgrade", "pip")
        Invoke-Checked $VenvPython @("-m", "pip", "install", "--disable-pip-version-check", "-r", $Requirements)
    }
    Set-Content -Path $VenvStamp -Value (Get-FilesHash @($Requirements, $ServerRequirements)) -Encoding ASCII
}

function Invoke-Launcher($Info, [string[]]$Arguments) {
    & $Info.Exe @($Info.PrefixArgs) $Launcher @Arguments | Out-Host
    return $LASTEXITCODE
}

function Install-DepsInto($Info, [string]$RequirementsFile) {
    if (Test-Path $DepsDir) { Remove-Item -Recurse -Force $DepsDir }
    $code = Invoke-Launcher $Info @("pip", "install", "--disable-pip-version-check", "--no-warn-script-location",
        "--only-binary=:all:", "--target", $DepsDir, "-r", $RequirementsFile)
    if ($code -ne 0) { throw "pip install into $DepsDir failed ($code)." }
}

function Test-Embedded($Info, [switch]$Quiet) {
    $ErrorActionPreference = "Continue"
    $report = @(& $Info.Exe @($Info.PrefixArgs) $Launcher check 2>&1 | ForEach-Object { [string]$_ })
    $code = $LASTEXITCODE
    if (-not $Quiet -or $code -ne 0) { $report | Write-Host }
    return $code
}

function Install-Embedded($Info) {
    # MaaPetit's embedded Python has no venv or pip and ignores PYTHONPATH (python312._pth).
    # pip goes to .pip, the server's packages to .deps; embedded.py puts both on sys.path.
    # MaaPetit's own python folder is never written to.
    $hash = Get-FilesHash @($Requirements, $ServerRequirements)
    if ($Reinstall) {
        foreach ($dir in @($DepsDir, $PipDir)) { if (Test-Path $dir) { Remove-Item -Recurse -Force $dir } }
    }
    if ((Test-Path $DepsStamp) -and ((Get-Content $DepsStamp -Raw).Trim() -eq $hash)) {
        if ((Test-Embedded $Info -Quiet) -eq 0) { return }
    }
    if (-not (Test-Path (Join-Path $PipDir "pip\__init__.py"))) {
        $getPip = Join-Path $Downloads "get-pip.py"
        Write-Step "Bootstrapping pip into $PipDir (MaaPetit's embedded Python has none)"
        Get-Download "https://bootstrap.pypa.io/get-pip.py" $getPip
        Invoke-Checked $Info.Exe (@($Info.PrefixArgs) + @($getPip, "--target", $PipDir, "--no-setuptools", "--no-wheel",
            "--no-warn-script-location", "--disable-pip-version-check"))
    }
    Write-Step "Installing the MCP SDK and uvicorn into $DepsDir"
    Install-DepsInto $Info $ServerRequirements
    $code = Test-Embedded $Info -Quiet
    if ($code -eq 3) {
        Write-Step "MaaPetit's own maa/numpy/opencv are not importable here; installing the pinned versions into $DepsDir"
        Install-DepsInto $Info $Requirements
        $code = Test-Embedded $Info
    }
    if ($code -ne 0) { throw "The server's packages are still not importable (check exit code $code); see the report above." }
    Set-Content -Path $DepsStamp -Value $hash -Encoding ASCII
}

function Initialize-Runner {
    # Returns @{ Exe; Args } that starts the server when followed by server options.
    $venvReady = (Test-Path $VenvPython) -and (Test-Path $VenvStamp) -and
        ((Get-Content $VenvStamp -Raw).Trim() -eq (Get-FilesHash @($Requirements, $ServerRequirements)))
    if ($venvReady -and -not $Reinstall -and -not $Python) {
        return New-Object PSObject -Property @{ Exe = $VenvPython; Args = @("-m", "maapetit_mcp"); Mode = "venv" }
    }
    $choice = Select-Python
    if ($choice.Mode -eq "embedded") {
        Write-Step ("Using " + $choice.Info.Executable + " without a venv (private packages in " + $DepsDir + ")")
        Install-Embedded $choice.Info
        return New-Object PSObject -Property @{
            Exe = $choice.Info.Exe; Args = @($choice.Info.PrefixArgs) + @($Launcher, "serve"); Mode = "embedded"
        }
    }
    Install-Venv $choice
    return New-Object PSObject -Property @{ Exe = $VenvPython; Args = @("-m", "maapetit_mcp"); Mode = "venv" }
}

function Initialize-Token {
    # Same rules as maapetit_mcp.settings.load_or_create_token: the environment variable wins,
    # then the file; otherwise a new 32-byte URL-safe token is written. Done here rather than by
    # running Python, so it does not depend on the working directory of an elevated shell.
    $fromEnv = [Environment]::GetEnvironmentVariable($TokenEnv)
    if ($fromEnv -and $fromEnv.Trim().Length -ge $MinTokenLength) { return "env" }
    if ($fromEnv) { throw ($TokenEnv + " must be at least " + $MinTokenLength + " characters.") }
    if (Test-Path $TokenFile) {
        $stored = [IO.File]::ReadAllText($TokenFile).Trim([char]0xFEFF, " ", "`t", "`r", "`n")
        if ($stored.Length -ge $MinTokenLength) { return "file" }
    }
    $bytes = New-Object byte[] 32
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $token = [Convert]::ToBase64String($bytes).TrimEnd("=").Replace("+", "-").Replace("/", "_")
    [IO.File]::WriteAllText($TokenFile, $token + "`n", (New-Object Text.ASCIIEncoding))
    return "created"
}

function Find-Cloudflared {
    $command = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $local = Join-Path $ToolDir "bin\cloudflared.exe"
    if (Test-Path $local) { return $local }
    Write-Step "cloudflared not found; downloading the official Windows build to $local"
    Get-Download "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" $local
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

$runner = Initialize-Runner

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$serverOut = Join-Path $McpDebug ("server-" + $stamp + ".log")
$serverErr = Join-Path $McpDebug ("server-" + $stamp + ".err.log")
$serverOptions = @("--root", $Root, "--port", [string]$Port)
foreach ($dir in $GameDir) { $serverOptions += @("--game-dir", $dir) }
if ($Record) { $serverOptions += "--record" }
$serverOptions += $ServerArgs

$tokenSource = Initialize-Token
if ($tokenSource -eq "created") { Write-Step ("Created a new bearer token in " + $TokenFile) }
if (Test-Path $TunnelUrlFile) { Remove-Item -Force $TunnelUrlFile }
Set-Location $ToolDir

$commandLine = (@($runner.Args) + $serverOptions | ForEach-Object { Quote-Arg ([string]$_) }) -join " "
Write-Step ("Starting the MCP server on http://127.0.0.1:" + $Port + "/mcp (logs: " + $serverErr + ")")
$server = Start-Process -FilePath $runner.Exe -ArgumentList $commandLine -WorkingDirectory $ToolDir `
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
        [IO.File]::WriteAllText($TunnelUrlFile, $publicUrl + "/mcp`r`n", (New-Object Text.ASCIIEncoding))
    }

    Write-Host ""
    Write-Host "MaaPetit MCP is running." -ForegroundColor Green
    Write-Host ("  Local URL : http://127.0.0.1:" + $Port + "/mcp")
    if ($publicUrl) {
        Write-Host ("  Public URL: " + $publicUrl + "/mcp") -ForegroundColor Green
        Write-Host "              (a new URL every time the tunnel starts)"
        Write-Host ("  URL file  : " + $TunnelUrlFile)
    }
    if ($tokenSource -eq "env") {
        Write-Host ("  Token     : from the " + $TokenEnv + " environment variable")
        if ($ShowToken) { Write-Host ("  Token     : " + [Environment]::GetEnvironmentVariable($TokenEnv).Trim()) }
    } else {
        Write-Host ("  Token file: " + $TokenFile)
        if ($ShowToken) { Write-Host ("  Token     : " + (Get-Content $TokenFile -Raw).Trim()) }
    }
    Write-Host  "  Header    : Authorization: Bearer <token>"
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
    if (Test-Path $TunnelUrlFile) { Remove-Item -Force $TunnelUrlFile -ErrorAction SilentlyContinue }
    Write-Step "Stopped."
}
