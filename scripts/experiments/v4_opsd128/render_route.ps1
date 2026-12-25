param([Parameter(Mandatory)][string]$OutDir, [Parameter(Mandatory)][string]$Source, [string]$Expected)
$ErrorActionPreference='Stop'
$folder=(Resolve-Path -LiteralPath $OutDir).Path
$inputFile=(Resolve-Path -LiteralPath $Source).Path
$dest=Join-Path $folder 'render.pdf'
$srcHash=(Get-FileHash -LiteralPath $inputFile).Hash
$status=1
$app=$null
$opened=$null
try {
    if ((Test-Path -LiteralPath $dest) -or ($Expected -and $Expected -ne $srcHash)) {throw 'Source changed or render path already exists'}
    $app=New-Object -ComObject Word.Application
    if($app.Visible -or $app.Documents.Count -ne 0){$app=$null; throw 'Cannot obtain a separate hidden Word instance'}
    $app.Visible=$false
    $app.DisplayAlerts=0
    $app.AutomationSecurity=3
    $opened=$app.Documents.Open($inputFile,$false,$true,$false)
    if (-not $opened.ReadOnly) {throw 'Document should have opened read-only'}
    $opened.Repaginate()
    $count=$opened.ComputeStatistics(2)
    $opened.ExportAsFixedFormat($dest,17)
    if ((Get-FileHash -LiteralPath $inputFile).Hash -ne $srcHash) {throw 'Source changed during rendering'}
    $record=[ordered]@{source=$inputFile;sha=$srcHash;pages=$count;render=(Get-FileHash -LiteralPath $dest).Hash;readonly=$true}
    $record | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath (Join-Path $folder 'verified.json')
    $status=0
} catch {
    $_.Exception.ToString() | Set-Content -LiteralPath (Join-Path $folder 'failure.log')
} finally {
    if($null -ne $opened) { $opened.Close(0); [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($opened) }
    if($null -ne $app) { $app.Quit(0); [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) }
    Set-Content -LiteralPath (Join-Path $folder 'exit.txt') -Value $status
}
exit $status
