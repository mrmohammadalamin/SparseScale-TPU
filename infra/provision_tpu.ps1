<#
.SYNOPSIS
  SparseScale-TPU: Windows PowerShell provisioning script for Google Cloud TPU & GCS.
.EXAMPLE
  .\infra\provision_tpu.ps1 -Type v6e-1 -Zone us-east5-b -Spot
  .\infra\provision_tpu.ps1 -Name sparsescale-v6e-4 -Type v6e-4 -Zone us-east5-b -Spot
#>
param(
    [string]$ProjectId = "",
    [string]$Name = "sparsescale-v6e-dev",
    [string]$Type = "v6e-1",
    [string]$Zone = "europe-west4-a",
    [string]$Runtime = "v6e-ubuntu-2404",
    [switch]$Spot = $true,
    [string]$BucketName = ""
)

$ErrorActionPreference = "Stop"
if (-not $ProjectId) {
    $ProjectId = (gcloud config get-value project 2>$null).Trim()
}
if (-not $ProjectId) {
    throw "ProjectId is required. Pass -ProjectId <YOUR_GCP_PROJECT_ID> or run 'gcloud config set project <ID>'."
}
$Region = ($Zone -split "-")[0..1] -join "-"
if (-not $BucketName) {
    $BucketName = "sparsescale-tpu-data-$ProjectId"
}

if ($Type -like "v5e*" -or $Type -like "v5lite*") {
    Write-Warning "TPU v5e does NOT include hardware SparseCores. Prefer v6e-* or v5p-* for SparseCore benchmarks."
}

Write-Host "=== SparseScale-TPU Provisioning Summary ===" -ForegroundColor Cyan
Write-Host "  Project          : $ProjectId"
Write-Host "  Zone / Region    : $Zone ($Region)"
Write-Host "  TPU Name         : $Name"
Write-Host "  Accelerator Type : $Type"
Write-Host "  Runtime Version  : $Runtime"
Write-Host "  Spot Instance    : $Spot"
Write-Host "  GCS Bucket       : gs://$BucketName"
Write-Host "============================================" -ForegroundColor Cyan

Write-Host "[1/3] Enabling required GCP APIs..."
gcloud services enable tpu.googleapis.com storage.googleapis.com --project=$ProjectId

Write-Host "[2/3] Ensuring co-located GCS bucket gs://$BucketName in $Region..."
$bucketExists = $true
try {
    gcloud storage buckets describe "gs://$BucketName" --project=$ProjectId 2>$null | Out-Null
} catch {
    $bucketExists = $false
}
if (-not $bucketExists) {
    gcloud storage buckets create "gs://$BucketName" `
        --project=$ProjectId `
        --location=$Region `
        --uniform-bucket-level-access
}

Write-Host "[3/3] Submitting TPU Queued Resource '$Name'..."
$argsList = @(
    "compute", "tpus", "queued-resources", "create", $Name,
    "--project=$ProjectId",
    "--zone=$Zone",
    "--node-id=$Name",
    "--accelerator-type=$Type",
    "--runtime-version=$Runtime"
)
if ($Spot) {
    $argsList += "--spot"
}
& gcloud @argsList

Write-Host "`nCheck status:" -ForegroundColor Green
Write-Host "  gcloud compute tpus queued-resources describe $Name --zone=$Zone --project=$ProjectId"
Write-Host "`nSSH with XProf/TensorBoard port forwarding:" -ForegroundColor Green
Write-Host "  gcloud compute tpus tpu-vm ssh $Name --zone=$Zone --project=$ProjectId -- -L 6006:localhost:6006"
