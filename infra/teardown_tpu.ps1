<#
.SYNOPSIS
  SparseScale-TPU: Safe Windows PowerShell TPU teardown script to prevent idle spend.
.EXAMPLE
  .\infra\teardown_tpu.ps1 -Name sparsescale-v6e-dev -Zone us-east5-b
#>
param(
    [string]$ProjectId = "",
    [string]$Name = "sparsescale-v6e-dev",
    [string]$Zone = "europe-west4-a"
)

$ErrorActionPreference = "Stop"
if (-not $ProjectId) {
    $ProjectId = (gcloud config get-value project 2>$null).Trim()
}
if (-not $ProjectId) {
    throw "ProjectId is required. Pass -ProjectId <YOUR_GCP_PROJECT_ID> or run 'gcloud config set project <ID>'."
}
Write-Host "Deleting TPU Queued Resource '$Name' in $Zone ($ProjectId)..." -ForegroundColor Yellow
gcloud compute tpus queued-resources delete $Name `
    --project=$ProjectId `
    --zone=$Zone `
    --force `
    --quiet

Write-Host "Verifying remaining TPU VMs:"
gcloud compute tpus tpu-vm list --project=$ProjectId --zone=$Zone
