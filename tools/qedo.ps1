# Run the local WSL beta without activating a virtual environment.
# Example from the repository root: .\tools\qedo.ps1 self-test
$ErrorActionPreference = 'Stop'
[string[]]$forward = @(foreach ($item in $args) {
    $value = [string]$item
    if ($value -match '^([A-Za-z]):[\\/](.*)$') {
        '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + $Matches[2].Replace('\','/')
    } else {
        $value.Replace('\','/')
    }
})
wsl.exe --distribution Ubuntu --exec bash -c 'exec "$HOME/.local/share/qedo/0.4.0b1/bin/qedo" "$@"' qedo @forward
if ($LASTEXITCODE -ne 0) { throw "QEDO exited with status $LASTEXITCODE." }
