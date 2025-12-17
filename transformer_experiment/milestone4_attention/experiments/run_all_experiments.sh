#!/bin/bash
# Run all softmax approximation experiments

set -e

EXPERIMENTS=(
    "baseline_taylor2"
    "taylor3_order"
    "taylor4_order"
    "lut_interpolation"
    "reciprocal_opt"
    "range_reduced"
)

echo "========================================"
echo "  Softmax Approximation Experiments"
echo "========================================"
echo ""

# Create results directory
mkdir -p results

for exp in "${EXPERIMENTS[@]}"; do
    echo "----------------------------------------"
    echo "Running: $exp"
    echo "----------------------------------------"
    
    if [ -d "$exp" ]; then
        cd "$exp"
        
        # Clean previous builds
        rm -rf proj_attention 2>/dev/null || true
        
        # Run C simulation
        echo "Building and testing $exp..."
        if ./build.sh -csim 2>&1 | tee "../results/${exp}_csim.log"; then
            echo "✓ $exp: C simulation PASSED"
            
            # Extract key metrics (latency, error)
            grep -E "(Verification Statistics|Max.*error|Latency|PASS|FAIL)" "../results/${exp}_csim.log" | tail -5
        else
            echo "✗ $exp: C simulation FAILED"
        fi
        
        cd ..
        echo ""
    else
        echo "⚠ Directory $exp not found, skipping..."
        echo ""
    fi
done

echo "========================================"
echo "  All Experiments Complete"
echo "========================================"
echo ""
echo "Analyzing results..."
python3 analyze_results.py

echo ""
echo "Results summary saved to: results/COMPARISON.md"
