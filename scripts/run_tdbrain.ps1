# One command: unpack TDBRAIN outside OneDrive (asks for the dataset password), try 3 people, then run everyone.
# Safe to run again after an interruption: unpacked files and scored recordings are skipped.
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
# The zip is kept outside OneDrive; it is only needed to unpack files that are not there yet.
$zip = "C:\qeeg_data\TDBRAIN_Dataset_V3_1_Encr.zip"
$data = "C:\qeeg_data\tdbrain"
$out = "C:\qeeg_data\results"
$python = "$env:USERPROFILE\.venvs\eeg-minor\Scripts\python.exe"

New-Item -ItemType Directory -Force $data | Out-Null
if (Test-Path $zip) {
    & "C:\Program Files\Git\usr\bin\unzip.exe" -n -q $zip -x "*.DS_Store" -d $data
    if ($LASTEXITCODE -gt 1) { throw "unzip failed (wrong password?)" }
}
& $python "$repo\scripts\biotype_tdbrain_run.py" --data $data --out "$out\trial" --limit 3 --workers 1
if ($LASTEXITCODE -ne 0) { throw "the 3-person trial failed: see $out\trial\failures.csv" }
& $python "$repo\scripts\biotype_tdbrain_run.py" --data $data --out "$out\full"
