# Run the local WSL beta without activating a virtual environment.
# Example from the repository root: .\tools\qec-audit.ps1 self-test
$ErrorActionPreference = 'Stop'
[string[]]$forward = @(foreach ($item in $args) {
    $value = [string]$item
    if ($value -match '^([A-Za-z]):[\\/](.*)$') {
        '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + $Matches[2].Replace('\','/')
    } else {
        $value.Replace('\','/')
    }
})
wsl.exe --distribution Ubuntu --exec bash -c 'exec "$HOME/.local/share/qec-audit/0.3.0b1/bin/qec-audit" "$@"' qec-audit @forward
if ($LASTEXITCODE -ne 0) { throw "QEC Audit exited with status $LASTEXITCODE." }
