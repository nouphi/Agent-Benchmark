[CmdletBinding()]
param(
    [ValidateSet('Plan','Verify','Mock','Real','Prepare','Preflight')]
    [string]$Mode = 'Plan',
    [string]$Config,
    [string]$Python = 'python.exe',
    [string[]]$Tasks,
    [string[]]$Agents,
    [ValidateRange(1,64)][int]$Workers,
    [ValidateRange(1,100)][int]$Seeds,
    [double]$AgentTimeout,
    [string]$ModelAlias,
    [string]$ProviderConfig
)

$ErrorActionPreference = 'Stop'
function Invoke-BenchCommand {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

$previousConfig = $env:BENCH_CONFIG
$interpreter = (Get-Command $Python -CommandType Application | Select-Object -First 1).Source
if ($Config) { $Config = (Resolve-Path -LiteralPath $Config).Path }
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Config) { $env:BENCH_CONFIG = $Config }
    $paths = Invoke-BenchCommand $interpreter @('bench_config.py') | ConvertFrom-Json
    $root = $paths.env_root
    if ($Mode -in 'Prepare','Preflight') {
        $prepare = @('prepare_env.py')
        if ($Mode -eq 'Preflight') { $prepare += '--offline' }
        Invoke-BenchCommand $interpreter $prepare
        return
    }
    if ($Mode -ne 'Plan' -and (!(Test-Path -LiteralPath "$root/runtime_config.json") -or !(Test-Path -LiteralPath "$root/preflight.json"))) {
        Invoke-BenchCommand $interpreter @('prepare_env.py')
    }
    if ($Mode -eq 'Verify') {
        $venv = $paths.test_venv
        $testPython = Join-Path $venv 'Scripts/python.exe'
        $uvOptions = @('--cache-dir', (Join-Path $root 'uv-cache'))
        if (!(Test-Path -LiteralPath $testPython)) {
            Invoke-BenchCommand uv ($uvOptions + @('venv','--python',$interpreter,$venv))
        }
        if (!(Test-Path -LiteralPath "$venv/Scripts/pytest.exe") -or !(Test-Path -LiteralPath "$venv/Lib/site-packages/xxhash") -or !(Test-Path -LiteralPath "$venv/Lib/site-packages/coverage")) {
            Invoke-BenchCommand uv ($uvOptions + @('pip','install','--python',$testPython,'-r','requirements-dev.txt'))
        }
        $coverageFile = "--data-file=$root/.coverage"
        $tests = (Get-ChildItem -LiteralPath $PSScriptRoot -Filter 'test_*.py' -File).Name
        Invoke-BenchCommand $testPython (@('-m','coverage','run',$coverageFile,'-m','pytest','-q',"--junitxml=$root/pytest.xml") + $tests)
        Invoke-BenchCommand $testPython @('-m','coverage','report',$coverageFile,'--fail-under=100')
    }
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $out = Join-Path $paths.results_root "$($Mode.ToLowerInvariant())_$stamp"
    $run = @('run_all_bench.py','--out',$out)
    $options = @{
        Tasks = '--tasks'; Agents = '--agents'; Seeds = '--seeds'; Workers = '--workers'
        AgentTimeout = '--agent-timeout'; ModelAlias = '--model-alias'; ProviderConfig = '--provider-config'
    }
    foreach ($key in $options.Keys) {
        if ($PSBoundParameters.ContainsKey($key)) {
            $run += @($options[$key], ($PSBoundParameters[$key] -join ','))
        }
    }
    if ($Mode -in 'Plan','Verify') {
        Invoke-BenchCommand $interpreter ($run + @('--dry-run','--mock-backend'))
        return
    }
    if ($Mode -eq 'Mock') { $run += '--mock-backend' }
    Invoke-BenchCommand $interpreter $run
    Invoke-BenchCommand $interpreter @('audit_results.py','--results',$out)
    Invoke-BenchCommand $interpreter @('build_report.py','--results',$out)
} finally {
    $env:BENCH_CONFIG = $previousConfig
    Pop-Location
}
