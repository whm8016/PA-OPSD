param([string]$Directory = ("outputs/pa_opsd/tutor_switch_" + (Get-Date -Format "yyyyMMdd_HHmmss")), [switch]$Reencode)
$ErrorActionPreference='Stop'
if ($PSVersionTable.PSVersion.Major -lt 7) {throw 'Run with pwsh 7 or later to capture exit codes'}
if ($Directory -notmatch '^outputs/pa_opsd/tutor_switch_[A-Za-z0-9_]+$' -or (Test-Path -LiteralPath $Directory)) {throw 'Use a fresh tutor_switch run directory'}
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONHASHSEED='0'
$env:TOKENIZERS_PARALLELISM='false'
$env:PYTHONPATH="$((Get-Location).Path);$((Get-Location).Path)/.codex_tmp/diagnosis_probe_deps"
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
New-Item -ItemType Directory -Path $Directory | Out-Null
$reference='outputs/pa_opsd/tutor_switch_20261216_r1'
Get-ChildItem $reference -Filter '*.md' | Where-Object {$_.Name -notin @('结果.md','审阅.md')} | Copy-Item -Destination $Directory
$steps=@('pack input01')
if($Reencode){$steps+=@('encode probe01 small','encode encode01 full')}else{$steps+=@('reuse reuse01')}
$steps+=@('fit short02 small','fit fit02 full','score score02','audit audit02','cv cvprobe01 small','cv cv01 full','match match01','retain retain02','budget budget01','view view02','verify verify01')
foreach($step in $steps){
    $entry,$folder,$mode=$step.Split(' ')
    $proc=Start-Process -FilePath (Get-Command python).Source -ArgumentList "-X utf8 -u -m scripts.experiments.tutor_switch.$entry $Directory/$folder $mode" -PassThru -WindowStyle Hidden -RedirectStandardOutput "$Directory/$folder.log" -RedirectStandardError "$Directory/$folder.err"
    $proc.WaitForExit()
    Add-Content -Path "$Directory/status.log" -Value "$(Get-Date -Format o) $step $($proc.ExitCode)"
    if ($proc.ExitCode -ne 0){throw "Check $folder.err"}
}
