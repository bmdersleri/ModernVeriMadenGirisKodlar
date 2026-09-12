# PowerShell local verification script for Modern Veri Madenciliğine Giriş companion code (100% offline, 0 CI quota)
$ErrorActionPreference = "Continue"

Write-Host "=== Verifying companion code for Modern Veri Madenciliğine Giriş ===" -ForegroundColor Cyan

$passed = 0
$failed = 0

$hasTsc = [bool](Get-Command tsc -ErrorAction SilentlyContinue)
$hasNode = [bool](Get-Command node -ErrorAction SilentlyContinue)
$hasPython = [bool](Get-Command python -ErrorAction SilentlyContinue)

# Verify TypeScript/JavaScript solutions and examples
Get-ChildItem -Path chapters -Recurse -File | Where-Object {
    ($_.Extension -in ".ts", ".js") -and ($_.FullName -notmatch "[\\/]labs[\\/]starter[\\/]")
} | ForEach-Object {
    $filePath = $_.FullName
    Write-Host "Checking: $($_.Name)" -NoNewline

    $isOk = $false
    if ($hasTsc -and $_.Extension -eq ".ts") {
        tsc --noEmit $filePath | Out-Null
        if ($LASTEXITCODE -eq 0) { $isOk = $true }
    } elseif ($hasNode) {
        node --check $filePath | Out-Null
        if ($LASTEXITCODE -eq 0) { $isOk = $true }
    }

    if ($isOk) {
        Write-Host " [PASS]" -ForegroundColor Green
        $passed++
    } else {
        Write-Host " [FAIL]" -ForegroundColor Red
        $failed++
    }
}

# Verify Python
if ($hasPython) {
    Get-ChildItem -Path chapters -Recurse -File -Filter "*.py" | Where-Object {
        $_.FullName -notmatch "[\\/]labs[\\/]starter[\\/]"
    } | ForEach-Object {
        Write-Host "Checking: $($_.Name)" -NoNewline
        python -m py_compile $_.FullName | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Write-Host " [PASS]" -ForegroundColor Green
            $passed++
        } else {
            Write-Host " [FAIL]" -ForegroundColor Red
            $failed++
        }
    }
}

Write-Host "----------------------------------------"
Write-Host "Verification complete: $passed passed, $failed failed."
if ($failed -gt 0) {
    exit 1
}
