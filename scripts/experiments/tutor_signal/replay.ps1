param([string]$Directory = ("outputs/pa_opsd/tutor_signal_" + (Get-Date -Format "yyyyMMdd_HHmmss")))
$ErrorActionPreference='Stop'
if ($Directory -notmatch '^outputs/pa_opsd/tutor_signal_[A-Za-z0-9_]+$' -or (Test-Path -LiteralPath $Directory)) {throw 'Use a fresh tutor_signal run directory'}
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONHASHSEED='0'
$env:TOKENIZERS_PARALLELISM='false'
$env:PYTHONPATH="$((Get-Location).Path);$((Get-Location).Path)/.codex_tmp/diagnosis_probe_deps"
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
New-Item -ItemType Directory -Path $Directory | Out-Null
Get-ChildItem 'outputs/pa_opsd/tutor_signal_20261216_r1' -Filter '*.md' | Where-Object {$_.Name -notin @('结果.md','审阅.md')} | Copy-Item -Destination $Directory
$steps=@(
    'probe smoke01 small','probe full01 full','score score01',
    'active pilot01 small','active active01 full','check check01',
    'transfer trial01 small','transfer transfer01 full','compare compare01',
    'pool pool01','audit audit01','view view01'
)
foreach($step in $steps){
    $entry,$folder,$mode=$step.Split(' ')
    $proc=Start-Process -FilePath (Get-Command python).Source -ArgumentList "-X utf8 -u -m scripts.experiments.tutor_signal.$entry $Directory/$folder $mode" -PassThru -WindowStyle Hidden -RedirectStandardOutput "$Directory/$folder.log" -RedirectStandardError "$Directory/$folder.err"
    $proc.WaitForExit()
    Add-Content -Path "$Directory/status.log" -Value "$(Get-Date -Format o) $step $($proc.ExitCode)"
    if ($proc.ExitCode -ne 0){throw "Check $folder.err"}
}
