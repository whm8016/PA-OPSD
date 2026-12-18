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
New-Item -ItemType Directory -Path $Directory -ErrorAction Stop | Out-Null
$source='outputs/pa_opsd/tutor_peer_20261216_r1'
foreach ($name in '预案','追加对照','反证约定','转移约定','整组复算约定'){
    Copy-Item -LiteralPath "$source/$name.md" -Destination $Directory
}
function Invoke-PeerReviewStage([string]$entry,[string]$stage){
    $ErrorActionPreference='Continue'
    Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) start $entry"
    python -X utf8 -m "scripts.experiments.tutor_peer.$entry" "$Directory/$stage" *> "$Directory/$stage.log"
    if ($LASTEXITCODE -ne 0){
        Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) failed $entry"
        throw "Failed $Directory/$stage.log"
    }
    Add-Content -LiteralPath "$Directory/status.log" -Value "$(Get-Date -Format o) ok $entry"
}
Invoke-PeerReviewStage policy smoke02
Invoke-PeerReviewStage run train02
Invoke-PeerReviewStage contrast match01
Invoke-PeerReviewStage evaluate score01
Invoke-PeerReviewStage reference ref01
Invoke-PeerReviewStage placebo null02
Invoke-PeerReviewStage diagnose audit01
Invoke-PeerReviewStage transfer pool01
Invoke-PeerReviewStage repeat repeat01
Invoke-PeerReviewStage transport_eval external01
Invoke-PeerReviewStage verify verify01
