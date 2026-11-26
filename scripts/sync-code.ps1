param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Git {
    & git -C $root @args
    if ($LASTEXITCODE -ne 0) { throw "git $($args[0]) failed ($LASTEXITCODE)." }
}

$remote = Invoke-Git config --get remote.origin.url
if ($remote -ne 'https://github.com/aozakiko/memsys.git') {
    throw "Unexpected origin. Check 'git remote -v'."
}
if ((Invoke-Git branch --show-current) -ne 'main') { throw 'Switch to main before syncing.' }
if (Invoke-Git status --porcelain) { throw 'Review and commit the code changes before syncing.' }

Invoke-Git push --set-upstream origin main
$local = Invoke-Git rev-parse HEAD
$upstream = Invoke-Git ls-remote --exit-code origin refs/heads/main
if (($upstream -split '\s+')[0] -ne $local) { throw 'Remote main moved; fetch and inspect.' }
Write-Output "Verified remote main: $local"
