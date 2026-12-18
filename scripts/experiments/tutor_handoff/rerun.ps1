param([Parameter(Mandatory=$true)][string]$Directory)
$ErrorActionPreference='Stop'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONHASHSEED='0'
$env:PYTHONPATH="$(Get-Location);$(Get-Location)/.codex_tmp/diagnosis_probe_deps"
$parent=(Resolve-Path -LiteralPath (Split-Path -Path $Directory -Parent)).Path
if($parent -ne (Resolve-Path -LiteralPath 'outputs/pa_opsd').Path){throw 'Use a new direct child of outputs/pa_opsd'}
New-Item -ItemType Directory -Path $Directory -ErrorAction Stop | Out-Null
$source='outputs/pa_opsd/tutor_handoff_20261216_r1'
foreach ($name in '实验约定','模型约定','追问约定','评分约定'){
    Copy-Item -LiteralPath "$source/$name.md" -Destination $Directory
}
function Invoke-HandoffStage([string]$entry,[string]$stage,[string]$mode='normal'){
    $ErrorActionPreference='Continue'
    Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) start $stage"
    python -X utf8 -m "scripts.experiments.tutor_handoff.$entry" "$Directory/$stage" $mode *> "$Directory/$stage.log"
    if ($LASTEXITCODE -ne 0){
        Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) failed $stage"
        throw "Failed $Directory/$stage.log"
    }
    Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) ok $stage"
}
Invoke-HandoffStage pack pack02
Invoke-HandoffStage learn short01 short
Invoke-HandoffStage learn fit01
Invoke-HandoffStage evaluate score01
Invoke-HandoffStage ask qshort01 short
Invoke-HandoffStage ask qfit01
Invoke-HandoffStage qaudit qscore01
Invoke-HandoffStage prepare prep01
