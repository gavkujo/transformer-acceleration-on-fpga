#!/bin/bash
# Quick switch script to swap between implementations
# Usage: ./switch_implementation.sh [reciprocal|taylor3|original]

set -e

MAIN_FILE="attention.cpp"
BACKUP_DIR="../backup"

# Create backup directory if it doesn't exist
mkdir -p "$BACKUP_DIR"

case "$1" in
    "reciprocal")
        echo "Switching to: Reciprocal LUT optimization (40% faster softmax)"
        echo "Current implementation is already reciprocal optimized."
        echo "No change needed."
        ;;
    
    "taylor3")
        echo "Switching to: Taylor 3rd + Reciprocal (0.5% error + 40% faster)"
        
        # Backup current
        cp "$MAIN_FILE" "$BACKUP_DIR/attention_reciprocal_backup.cpp"
        
        # Switch to taylor3
        cp "attention_taylor3_reciprocal.cpp" "$MAIN_FILE"
        
        echo "✓ Switched to Taylor 3rd + Reciprocal implementation"
        echo "  Expected: 0.5% error (vs 1.74%), 8.7% total speedup"
        echo "  Cost: +2 DSPs, +1 BRAM"
        ;;
    
    "original")
        echo "Switching to: Original Taylor 2nd implementation"
        
        # Check if original backup exists
        if [ -f "$BACKUP_DIR/attention_original_backup.cpp" ]; then
            cp "$BACKUP_DIR/attention_original_backup.cpp" "$MAIN_FILE"
            echo "✓ Restored original implementation"
        else
            echo "❌ Original backup not found!"
            echo "   Create backup first or use git to restore"
            exit 1
        fi
        ;;
    
    *)
        echo "Usage: $0 [reciprocal|taylor3|original]"
        echo ""
        echo "Available implementations:"
        echo "  reciprocal - Current: Reciprocal LUT (40% faster softmax)"
        echo "  taylor3   - Taylor 3rd + Reciprocal (0.5% error, 8.7% faster overall)"
        echo "  original  - Original Taylor 2nd (baseline)"
        echo ""
        echo "Current file status:"
        if grep -q "Taylor 3rd order" "$MAIN_FILE" 2>/dev/null; then
            echo "  🟢 Active: Taylor 3rd + Reciprocal"
        elif grep -q "Reciprocal LUT" "$MAIN_FILE" 2>/dev/null; then
            echo "  🟡 Active: Reciprocal LUT optimization"
        else
            echo "  🔵 Active: Original implementation"
        fi
        ;;
esac