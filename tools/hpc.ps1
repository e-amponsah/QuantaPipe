<#
.SYNOPSIS
  Local <-> cluster round trip for HTCondor campaigns (src/jobs/campaigns.py).

.DESCRIPTION
  push              send the committed code (git bundle of HEAD) and fast-forward the cluster clone
  submit <c>        submit every unfinished task of campaign <c> on the cluster
  status <c>        task status on the cluster (done / pending / failed)
  pull <c>          package results + logs on the cluster, download, unpack into this checkout
  list              campaigns and their resources (runs locally)

  HPC_SSH / HPC_SCP override the connection commands (e.g. extra options or a jump host).
  push uses one SSH connection; pull uses two (ssh to package, scp to download), so without
  Kerberos it asks for the password twice.

.EXAMPLE
  $env:HPC_USER = "<username>"; $env:HPC_HOST = "<login-node>"
  .\tools\hpc.ps1 push
  .\tools\hpc.ps1 submit feh_svp
  .\tools\hpc.ps1 status feh_svp
  .\tools\hpc.ps1 pull feh_svp
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("push", "submit", "status", "pull", "list")]
    [string]$Command,
    [Parameter(Position = 1)]
    [string]$Campaign,
    [string]$User = $env:HPC_USER,
    [string]$HostName = $env:HPC_HOST,
    [string]$RemoteDir = "work/QuantaPipe",       # relative to the cluster home directory
    [string]$Venv = ""                                # default: chosen on the cluster by jobs/hpc/env.sh
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = if (Test-Path "$env:USERPROFILE\.venvs\insar\Scripts\python.exe") { "$env:USERPROFILE\.venvs\insar\Scripts\python.exe" } else { "python" }

if ($Command -eq "list") { & $Python -m src.jobs.campaigns list; exit $LASTEXITCODE }
if (-not $User) { throw "Set your cluster username: `$env:HPC_USER = '<username>' (or pass -User)" }
if (-not $HostName) { throw "Set the cluster login node: `$env:HPC_HOST = '<host>' (or pass -HostName)" }
if ($Command -ne "push" -and -not $Campaign) { throw "Usage: hpc.ps1 $Command <campaign>" }
$Target = "$User@$HostName"
$Prefix = if ($Venv) { "export VENV=$Venv; cd `$HOME/$RemoteDir" } else { "cd `$HOME/$RemoteDir" }

function Invoke-Remote([string]$script, [string]$stdin = "", [string]$stdout = "") {
    # The script is one double-quoted argument: it must not contain double quotes or '%'.
    $ssh = if ($env:HPC_SSH) { $env:HPC_SSH } else { "ssh -o ServerAliveInterval=60 $Target" }
    $cmd = "$ssh `"$script`""
    if ($stdin) { $cmd += " < `"$stdin`"" }
    if ($stdout) { $cmd += " > `"$stdout`"" }
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "remote command failed (exit $LASTEXITCODE)" }
}

switch ($Command) {
    "push" {
        if (git status --porcelain --untracked-files=no) { throw "Commit your changes first: the cluster runs the committed code only." }
        $branch = git rev-parse --abbrev-ref HEAD
        $bundle = Join-Path $env:TEMP "quantapipe.bundle"
        git bundle create $bundle HEAD $branch | Out-Null
        $head = git rev-parse --short HEAD
        Write-Host "pushing $branch @ $head to ${Target}:~/$RemoteDir"
        $script = "set -e; cat > `$HOME/quantapipe.bundle; " +
                  "if [ ! -d `$HOME/$RemoteDir/.git ]; then mkdir -p `$(dirname `$HOME/$RemoteDir); " +
                  "git clone -q -b $branch `$HOME/quantapipe.bundle `$HOME/$RemoteDir; else " +
                  "cd `$HOME/$RemoteDir && git fetch -q `$HOME/quantapipe.bundle $branch && git checkout -q $branch && git merge --ff-only FETCH_HEAD; fi; " +
                  "cd `$HOME/$RemoteDir && echo cluster now at `$(git rev-parse --short HEAD); " +
                  "echo first time only: bash jobs/hpc/setup_env.sh"
        Invoke-Remote $script -stdin $bundle
    }
    "submit" { Invoke-Remote "$Prefix && bash jobs/hpc/submit.sh $Campaign" }
    "status" { Invoke-Remote "$Prefix && bash jobs/hpc/status.sh $Campaign" }
    "pull" {
        # 1) package on the cluster (its messages and errors appear here); the last stdout line is the
        #    tarball's absolute path. 2) download it with scp (byte-exact; no shell redirection).
        New-Item -ItemType Directory -Force exports | Out-Null
        $ssh = if ($env:HPC_SSH) { $env:HPC_SSH } else { "ssh -o ServerAliveInterval=60 $Target" }
        $lines = cmd /c "$ssh `"$Prefix && bash jobs/hpc/collect.sh $Campaign`""
        if ($LASTEXITCODE -ne 0) { throw "collect.sh failed on the cluster (exit $LASTEXITCODE): see the messages above" }
        $remote = (@($lines) | Where-Object { $_ -match '\.tar\.gz$' } | Select-Object -Last 1)
        if (-not $remote) { throw "collect.sh printed no tarball path; output was:`n$($lines -join "`n")" }
        $remote = $remote.Trim()
        $tarball = Join-Path $Root ("exports\" + (Split-Path -Leaf $remote))
        $scp = if ($env:HPC_SCP) { $env:HPC_SCP } else { "scp -o ServerAliveInterval=60" }
        cmd /c "$scp ${Target}:$remote `"$tarball`""
        if ($LASTEXITCODE -ne 0) { throw "scp of $remote failed (exit $LASTEXITCODE)" }
        if (-not (Test-Path $tarball) -or (Get-Item $tarball).Length -lt 100) { throw "downloaded file $tarball is empty" }
        tar -xzf $tarball -C $Root
        if ($LASTEXITCODE -ne 0) { throw "could not unpack $tarball" }
        $manifest = Get-Content "results\manifests\$Campaign.json" -Raw | ConvertFrom-Json
        $states = $manifest.tasks.PSObject.Properties | Group-Object Value | ForEach-Object { "$($_.Name)=$($_.Count)" }
        Write-Host "unpacked $tarball  (cluster commit $($manifest.git_commit.Substring(0,7)); $($states -join ', '))"
        if ($manifest.after) { Write-Host "next, locally:  $($manifest.after)" }
    }
}
