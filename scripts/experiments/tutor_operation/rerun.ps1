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
$source='outputs/pa_opsd/tutor_operation_20261216_r1'
foreach ($name in '提取约定','训练约定','角色转移约定','遮蔽核验口径','换稿约定'){
    Copy-Item -LiteralPath "$source/$name.md" -Destination $Directory
}
function Invoke-OperationStage([string]$entry,[string]$stage,[string]$mode='normal'){
    $ErrorActionPreference='Continue'
    Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) start $stage"
    python -X utf8 -m "scripts.experiments.tutor_operation.$entry" "$Directory/$stage" $mode *> "$Directory/$stage.log"
    if ($LASTEXITCODE -ne 0){
        Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) failed $stage"
        throw "Failed $Directory/$stage.log"
    }
    Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) ok $stage"
}
Invoke-OperationStage extract raw02
Invoke-OperationStage train smoke01 short
Invoke-OperationStage train fit01
Invoke-OperationStage evaluate eval01
Invoke-OperationStage induce induce01
Invoke-OperationStage holdout held01
Invoke-OperationStage review review01
Invoke-OperationStage switch switch01
