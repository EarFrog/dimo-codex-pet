$ErrorActionPreference = "Stop"

$PetId = "dimo-retina-sharp-v2-beta"
$ExpectedSpriteSha256 = "da6a8fe34a3dea6324014fd03db608f3d3a5f45e416e487f169ff3a739e0a450"
$SourceDir = Join-Path $PSScriptRoot "pet\$PetId"
$SourceManifest = Join-Path $SourceDir "pet.json"
$SourceSprite = Join-Path $SourceDir "spritesheet-complete-row.png"

if (-not $env:USERPROFILE) {
    throw "USERPROFILE is unavailable. Run this installer from your Windows user account."
}

if (-not (Test-Path -LiteralPath $SourceManifest -PathType Leaf)) {
    throw "Package is incomplete: pet.json is missing."
}

if (-not (Test-Path -LiteralPath $SourceSprite -PathType Leaf)) {
    throw "Package is incomplete: spritesheet-complete-row.png is missing."
}

$ActualSpriteSha256 = (Get-FileHash -LiteralPath $SourceSprite -Algorithm SHA256).Hash.ToLowerInvariant()
if ($ActualSpriteSha256 -ne $ExpectedSpriteSha256) {
    throw "Sprite checksum mismatch. Re-download or re-extract the package before installing."
}

$PetsRoot = Join-Path $env:USERPROFILE ".codex\pets"
$TargetDir = Join-Path $PetsRoot $PetId

New-Item -ItemType Directory -Path $PetsRoot -Force | Out-Null

if (Test-Path -LiteralPath $TargetDir) {
    $Timestamp = Get-Date -Format "yyyyMMdd-HHmmss-fff"
    $BackupDir = "$TargetDir.backup-$Timestamp"
    Copy-Item -LiteralPath $TargetDir -Destination $BackupDir -Recurse -Force
    Write-Host "Existing Dimo pet backed up to:"
    Write-Host "  $BackupDir"
}

New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
Copy-Item -LiteralPath $SourceManifest -Destination (Join-Path $TargetDir "pet.json") -Force
Copy-Item -LiteralPath $SourceSprite -Destination (Join-Path $TargetDir "spritesheet-complete-row.png") -Force

$InstalledSprite = Join-Path $TargetDir "spritesheet-complete-row.png"
$InstalledSha256 = (Get-FileHash -LiteralPath $InstalledSprite -Algorithm SHA256).Hash.ToLowerInvariant()
if ($InstalledSha256 -ne $ExpectedSpriteSha256) {
    throw "Installed sprite checksum mismatch."
}

Write-Host ""
Write-Host "Dimo v2 Beta was installed successfully."
Write-Host "Open Codex > Settings > Pets, select Refresh, then choose Dimo v2 Beta."
Write-Host "Use /pet in a task if you need to wake the pet."
