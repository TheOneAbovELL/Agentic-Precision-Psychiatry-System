# Start n8n 2.x on the portable Node.js 24 with the environment the qEEG workflow reads (decision D-037).
#
#   powershell -ExecutionPolicy Bypass -File scripts\n8n_local.ps1 -Import     # first time: import + publish the workflow
#   powershell -ExecutionPolicy Bypass -File scripts\n8n_local.ps1             # later: just start n8n (http://localhost:5678)
#
# Start the analysis service first (python start.py). n8n keeps its own data in %USERPROFILE%\.n8n-qeeg.
param(
    [string]$Node = "$env:USERPROFILE\.node24\node-v24.22.0-win-x64",
    [string]$App = "$env:USERPROFILE\.n8n-app",
    [int]$Port = 5678,
    [string]$ApiUrl = "http://127.0.0.1:8000",
    [switch]$Import
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$n8n = Join-Path $App "node_modules\n8n\bin\n8n"
if (-not (Test-Path (Join-Path $Node "node.exe"))) { throw "Node.js 24 not found at $Node (see docs/n8n_setup.md)" }
if (-not (Test-Path $n8n)) { throw "n8n not found at $App (see docs/n8n_setup.md)" }

$env:PATH = "$Node;$env:PATH"
$env:N8N_USER_FOLDER = "$env:USERPROFILE\.n8n-qeeg"
$env:N8N_PORT = "$Port"
$env:N8N_DIAGNOSTICS_ENABLED = "false"
$env:N8N_VERSION_NOTIFICATIONS_ENABLED = "false"
$env:N8N_BLOCK_ENV_ACCESS_IN_NODE = "false"             # the workflow reads $env.QEEG_* in expressions
$env:NODES_EXCLUDE = "[]"                               # n8n 2.x disables the Local File Trigger by default
$env:N8N_RESTRICT_FILE_ACCESS_TO = "$repo\data;$repo\reports"
$env:QEEG_API_URL = $ApiUrl
$env:QEEG_WATCHED_FOLDER = "$repo\data\watched"
$env:QEEG_OUTPUT_FOLDER = "$repo\reports\n8n"
# n8n's file node does not create folders: the failure branch writes into <output>\errors
New-Item -ItemType Directory -Force $env:QEEG_WATCHED_FOLDER, $env:QEEG_OUTPUT_FOLDER, "$env:QEEG_OUTPUT_FOLDER\errors" | Out-Null

if ($Import) {
    & node $n8n import:workflow --input="$repo\orchestration\n8n\qeeg_pipeline_automation.json"
    & node $n8n publish:workflow --id=qeegPipelineAuto1
}
& node $n8n start
