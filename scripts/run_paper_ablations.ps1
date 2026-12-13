param(
    [string]$City = "IM",
    [int]$Seed = 17,
    [string]$Device = "cuda",
    [string]$Groups = "M0,M1,M2,M3,WS-SOFT,WS-RELIABILITY,WS-FULL,ROBUST-SHIFT,ROBUST-MASK,ROBUST-MISSING",
    [string]$OutputRoot = "artifacts/runs/process",
    [switch]$RebuildPrior
)

$ErrorActionPreference = "Stop"
$configPath = "configs/experiments/main_ecotone_refined.yaml"
$outputRoot = $OutputRoot
$allowedGroups = @(
    "M0", "M1", "M2", "M3",
    "WS-SOFT", "WS-RELIABILITY", "WS-FULL",
    "ROBUST-SHIFT", "ROBUST-MASK", "ROBUST-MISSING"
)
$requestedGroups = @(
    $Groups -split "," |
        ForEach-Object { $_.Trim().ToUpper().Replace("_", "-") } |
        Where-Object { $_ }
)

foreach ($group in $requestedGroups) {
    if ($group -notin $allowedGroups) {
        throw "Unknown or retired ablation group '$group'. Allowed groups: $($allowedGroups -join ', ')."
    }
}

if ($RebuildPrior) {
    & conda run -n ecoregion_py312 python run.py `
        --stage build-ecotone-prior `
        --city $City `
        --ecotone-prior-variant L4 `
        --overwrite
    if ($LASTEXITCODE -ne 0) {
        throw "L4 rebuild failed with exit code $LASTEXITCODE."
    }

    & conda run -n ecoregion_py312 python scripts/audit_ecotone_prior.py --city $City
    if ($LASTEXITCODE -ne 0) {
        throw "L4 audit failed with exit code $LASTEXITCODE."
    }
}

foreach ($group in $requestedGroups) {
    # M3 and WS-FULL resolve to the same complete model/objective/sampler.
    # Keep the conceptual WS-FULL row but avoid a duplicate training job.
    if ($group -eq "WS-FULL" -and "M3" -in $requestedGroups) {
        Write-Host "Reuse M3/seed_$Seed as WS-FULL; duplicate training skipped."
        continue
    }

    $outputDir = Join-Path $outputRoot (Join-Path $group "seed_$Seed")
    & conda run -n ecoregion_py312 python train_boundary.py `
        --mode train `
        --experiment-protocol paper `
        --city $City `
        --config $configPath `
        --ablation-group $group `
        --device $Device `
        --seed $Seed `
        --output-dir $outputDir
    if ($LASTEXITCODE -ne 0) {
        throw "Ablation $group failed with exit code $LASTEXITCODE."
    }
}
