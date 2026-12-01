# Downloads the open-access datasets into data/raw. Re-running resumes partial files.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$raw = Join-Path $root "data\raw"
New-Item -ItemType Directory -Force $raw | Out-Null

$isic = "https://isic-challenge-data.s3.amazonaws.com/2018/"
$pad = "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/"
$items = @(
    @{ u = "${isic}ISIC2018_Task3_Training_LesionGroupings.csv"; f = "isic2018\ISIC2018_Task3_Training_LesionGroupings.csv" },
    @{ u = "${isic}ISIC2018_Task3_Training_GroundTruth.zip"; f = "isic2018\ISIC2018_Task3_Training_GroundTruth.zip" },
    @{ u = "${isic}ISIC2018_Task3_Validation_GroundTruth.zip"; f = "isic2018\ISIC2018_Task3_Validation_GroundTruth.zip" },
    @{ u = "${isic}ISIC2018_Task3_Test_GroundTruth.zip"; f = "isic2018\ISIC2018_Task3_Test_GroundTruth.zip" },
    @{ u = "${isic}ISIC2018_Task3_Validation_Input.zip"; f = "isic2018\ISIC2018_Task3_Validation_Input.zip" },
    @{ u = "${isic}ISIC2018_Task3_Test_Input.zip"; f = "isic2018\ISIC2018_Task3_Test_Input.zip" },
    @{ u = "${isic}ISIC2018_Task1_Training_GroundTruth.zip"; f = "isic2018\ISIC2018_Task1_Training_GroundTruth.zip" },
    @{ u = "${isic}ISIC2018_Task3_Training_Input.zip"; f = "isic2018\ISIC2018_Task3_Training_Input.zip" },
    @{ u = "${pad}fa850265-57da-48f0-ba3e-998b3e44b1f6/file_downloaded"; f = "pad_ufes_20\metadata.csv" },
    @{ u = "${pad}1cc2f71f-20a2-412d-b746-a9b9bc20c966/file_downloaded"; f = "pad_ufes_20\imgs_part_1.zip" },
    @{ u = "${pad}559a60ed-5504-475d-996c-6a8bc253b5e7/file_downloaded"; f = "pad_ufes_20\imgs_part_2.zip" },
    @{ u = "${pad}34dcdf8e-e5f1-4b35-aa0b-5135051ff852/file_downloaded"; f = "pad_ufes_20\imgs_part_3.zip" }
)

foreach ($it in $items) {
    $dst = Join-Path $raw $it.f
    New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
    Write-Output "[$(Get-Date -Format HH:mm:ss)] $($it.f)"
    curl.exe -L -C - --retry 5 --retry-delay 10 -sS -o $dst $it.u
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 33) { throw "download failed: $($it.f) (curl $LASTEXITCODE)" }
}

Write-Output "[$(Get-Date -Format HH:mm:ss)] extracting"
Get-ChildItem $raw -Recurse -Filter *.zip | ForEach-Object {
    $out = Join-Path $_.DirectoryName ($_.BaseName)
    if (-not (Test-Path $out)) { tar.exe -xf $_.FullName -C $_.DirectoryName }
}
Write-Output "[$(Get-Date -Format HH:mm:ss)] DONE"
