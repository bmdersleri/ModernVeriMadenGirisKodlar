#!/usr/bin/env bash
# Local verification script for Modern Veri Madenciliğine Giriş companion code (100% offline, 0 CI quota)
set -e

echo "=== Verifying companion code for Modern Veri Madenciliğine Giriş ==="

has_tsc=0
if command -v tsc &> /dev/null; then
    has_tsc=1
fi

passed=0
failed=0

# Verify TypeScript/JavaScript solutions and examples
for f in $(find chapters -type f \( -name "*.ts" -o -name "*.js" \) ! -path "*/labs/starter/*"); do
    echo "Checking: $f"
    if [ $has_tsc -eq 1 ] && [[ "$f" == *.ts ]]; then
        if tsc --noEmit "$f" &> /dev/null; then
            echo "  [PASS] $f"
            passed=$((passed + 1))
        else
            echo "  [FAIL] $f"
            failed=$((failed + 1))
        fi
    elif command -v node &> /dev/null; then
        if node --check "$f" &> /dev/null; then
            echo "  [PASS] $f"
            passed=$((passed + 1))
        else
            echo "  [FAIL] $f"
            failed=$((failed + 1))
        fi
    else
        echo "  [SKIP] No compiler found for $f"
    fi
done

# Verify Python solutions and examples
if command -v python3 &> /dev/null; then
    for f in $(find chapters -type f -name "*.py" ! -path "*/labs/starter/*"); do
        echo "Checking: $f"
        if python3 -m py_compile "$f" &> /dev/null; then
            echo "  [PASS] $f"
            passed=$((passed + 1))
        else
            echo "  [FAIL] $f"
            failed=$((failed + 1))
        fi
    done
fi

echo "----------------------------------------"
echo "Verification complete: $passed passed, $failed failed."
if [ $failed -gt 0 ]; then
    exit 1
fi
