#requires -Version 5.1
<#
.SYNOPSIS
    Satranç Koçu projesini challenge-01 fork'una takım klasörü olarak kopyalar.

.DESCRIPTION
    Kaynak proje kökündeki dosyaları <Hedef>\takimlar\<TakimAdi>\ altına kopyalar.
    Geliştirme artıkları (__pycache__, .pytest_cache, testler, eğitim betikleri,
    yerel veri) kopyalanmaz. Var olan takım klasörünün üzerine yazmadan önce
    yedek alır. Git işlemi yapmaz; commit/push adımlarını yazdırır.

.PARAMETER Hedef
    Fork'un yerel kopyasının kök dizini (içinde takimlar/ bulunmalı).

.PARAMETER TakimAdi
    takimlar/ altındaki klasör adı. Yalnızca küçük harf, rakam ve tire.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File yarisma/fork_hazirla.ps1 `
        -Hedef C:\Users\musas\OneDrive\Belgeler\GitHub\challenge-01 -TakimAdi satranc-kocu
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Hedef,

    [string]$TakimAdi = 'satranc-kocu'
)

$ErrorActionPreference = 'Stop'

$Kaynak = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Hedef = (Resolve-Path $Hedef).Path

if ($TakimAdi -notmatch '^[a-z0-9]+(?:-[a-z0-9]+)*$') {
    throw "Takım adı yalnızca küçük harf, rakam ve tire içerebilir: $TakimAdi"
}
if (-not (Test-Path (Join-Path $Hedef 'takimlar'))) {
    throw "Hedef bir challenge-01 kopyası değil (takimlar/ yok): $Hedef"
}
if (-not (Test-Path (Join-Path $Kaynak 'degerlendir.sh'))) {
    throw "Kaynak proje kökü yanlış görünüyor: $Kaynak"
}

$Varış = Join-Path $Hedef (Join-Path 'takimlar' $TakimAdi)

# Geliştirme artıkları ve büyük/yerel dosyalar kopyalanmaz.
$HariçTut = @(
    '.git', '.pytest_cache', '__pycache__', '.mypy_cache', '.ruff_cache',
    'venv', '.venv', 'data', 'tests', 'yarisma',
    'sonuclar', 'chess_cnn.pt'
)

if (Test-Path $Varış) {
    $Yedek = "$Varış.yedek-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    Write-Host "Var olan takım klasörü yedekleniyor: $Yedek"
    Move-Item -LiteralPath $Varış -Destination $Yedek
}

New-Item -ItemType Directory -Path $Varış -Force | Out-Null

Write-Host "Kopyalanıyor: $Kaynak -> $Varış"
Get-ChildItem -LiteralPath $Kaynak -Force | Where-Object { $HariçTut -notcontains $_.Name } | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $Varış -Recurse -Force
}

# model/ içindeki PyTorch ağırlığı yarışma paketine gerekmez.
$Pt = Join-Path $Varış 'model\chess_cnn.pt'
if (Test-Path $Pt) { Remove-Item -LiteralPath $Pt -Force }

$DosyaSayisi = (Get-ChildItem -LiteralPath $Varış -Recurse -File | Measure-Object).Count
Write-Host "Tamam: $DosyaSayisi dosya kopyalandı."
Write-Host ''
Write-Host 'Sonraki adımlar (fork klasöründe):'
Write-Host "  cd `"$Hedef`""
Write-Host "  python3 olcum/kontrol.py --takim $TakimAdi"
Write-Host ("  git add takimlar/" + $TakimAdi)
Write-Host "  git commit -m `"$TakimAdi`: Satranç Koçu teslimi`""
Write-Host '  git push'
Write-Host ''
Write-Host 'Not: Push işlemi bu betik tarafından yapılmaz.'
