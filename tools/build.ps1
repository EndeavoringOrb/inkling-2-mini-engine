param([switch]$Profile)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $profileFlags = @()
    if ($Profile) { $profileFlags += '-DINKLING_PROFILE' }
    & 'C:/Program Files/LLVM/bin/clang++.exe' @profileFlags -std=c++20 -O3 -mcpu=native -ffp-contract=off -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Ithird_party -Isrc/native src/native/main.cpp -lws2_32 -lwindowscodecs -lole32 -o inkling.exe
    if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
    if ($Profile) { return }
    & 'C:/Program Files/LLVM/bin/clang++.exe' -std=c++20 -O3 -mcpu=native -ffp-contract=off -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Ithird_party -Isrc/native -shared src/native/api.cpp -o inkling.dll
    if ($LASTEXITCODE -ne 0) { throw 'Native library build failed' }
} finally { Pop-Location }
