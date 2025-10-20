#!/bin/bash
# Verify Backend Support for Architecture
#
# Usage: ./tools/verify_backend_support.sh <architecture_file>
# Example: ./tools/verify_backend_support.sh crates/rullur-decomposer/src/mistral.rs

set -e

ARCH_FILE="${1:-}"

if [ -z "$ARCH_FILE" ]; then
    echo "Usage: $0 <architecture_file>"
    echo ""
    echo "Example:"
    echo "  $0 crates/rullur-decomposer/src/mistral.rs"
    exit 1
fi

if [ ! -f "$ARCH_FILE" ]; then
    echo "Error: File not found: $ARCH_FILE"
    exit 1
fi

BACKEND_FILE="crates/rullur-cpu/src/backend.rs"

echo "================================================"
echo "  Backend Support Verification"
echo "================================================"
echo ""
echo "Architecture file: $ARCH_FILE"
echo "Backend file:      $BACKEND_FILE"
echo ""

# Extract all MicroOpType usages from architecture file
echo "Extracting micro-ops used by architecture..."
OPS=$(grep -o "MicroOpType::[A-Za-z_]*" "$ARCH_FILE" | \
      sed 's/MicroOpType:://' | \
      sort -u)

if [ -z "$OPS" ]; then
    echo "Warning: No micro-ops found in $ARCH_FILE"
    echo "Make sure the file uses MicroOpType:: syntax"
    exit 1
fi

echo "Found $(echo "$OPS" | wc -l) unique micro-ops"
echo ""

# Check each op against backend
echo "Checking backend support:"
echo ""

UNSUPPORTED=""
SUPPORTED=""

for op in $OPS; do
    # Check if op is in the match statement
    if grep -q "MicroOpType::$op" "$BACKEND_FILE"; then
        echo "  ✅ $op"
        SUPPORTED="$SUPPORTED $op"
    else
        echo "  ❌ $op - NOT IMPLEMENTED"
        UNSUPPORTED="$UNSUPPORTED $op"
    fi
done

echo ""
echo "================================================"
echo "  Results"
echo "================================================"
echo ""

SUPPORTED_COUNT=$(echo "$SUPPORTED" | wc -w)
UNSUPPORTED_COUNT=$(echo "$UNSUPPORTED" | wc -w)
TOTAL_COUNT=$(echo "$OPS" | wc -l)

echo "Supported:     $SUPPORTED_COUNT / $TOTAL_COUNT"
echo "Unsupported:   $UNSUPPORTED_COUNT / $TOTAL_COUNT"
echo ""

if [ -n "$UNSUPPORTED" ]; then
    echo "⚠️  WARNING: Unsupported operations found!"
    echo ""
    echo "The following operations are NOT implemented in the CPU backend:"
    for op in $UNSUPPORTED; do
        echo "  - $op"
    done
    echo ""
    echo "This will cause runtime failures with UnsupportedOp errors."
    echo ""
    echo "Action required:"
    echo "  1. Implement missing ops in crates/rullur-cpu/src/ops.rs"
    echo "  2. Add execution methods in crates/rullur-cpu/src/backend.rs"
    echo "  3. Update match statement in execute_micro_op()"
    echo ""
    echo "See ARCHITECTURE_ADDITION_GUIDE.md for details."
    echo ""
    exit 1
else
    echo "✅ All operations are supported!"
    echo ""
    echo "The architecture can execute successfully on the CPU backend."
    echo ""
fi
