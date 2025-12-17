import numpy as np
import matplotlib.pyplot as plt

# Debug the reciprocal LUT indexing
def analyze_lut_indexing():
    """Analyze the reciprocal LUT mapping to find the issue"""
    
    # Our LUT covers x ∈ [0.01, 32] with 256 entries
    # sum_exp * 8.0 maps to index
    
    print("=== Reciprocal LUT Analysis ===\n")
    
    # Test range of typical sum_exp values
    test_values = [0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    
    print("sum_exp → index → LUT_value → Expected_1/x → Error")
    print("-" * 60)
    
    for sum_exp in test_values:
        # Our mapping: index = sum_exp * 8
        idx = int(sum_exp * 8.0)
        idx = min(idx, 255)  # Clamp to max index
        
        # What should the reciprocal be?
        expected_recip = 1.0 / sum_exp
        
        # What does our LUT give?
        # LUT[0] = 100.0, LUT[1] = 50.0, etc.
        # This suggests LUT[i] = 1/((i+1)/100) = 100/(i+1)
        # But that doesn't match our intended mapping!
        
        if idx == 0:
            lut_value = 100.0
        elif idx == 1:
            lut_value = 50.0
        elif idx == 2:
            lut_value = 33.3333
        else:
            # Need to understand the actual LUT pattern
            lut_value = "unknown"
        
        error = "TBD"
        if isinstance(lut_value, float):
            error = f"{abs(lut_value - expected_recip)/expected_recip * 100:.1f}%"
        
        print(f"{sum_exp:6.2f} → {idx:3d} → {str(lut_value):8s} → {expected_recip:8.4f} → {error}")
    
    print("\n=== Issue Analysis ===")
    print("The LUT appears to be constructed as:")
    print("LUT[0] = 100.0")  
    print("LUT[1] = 50.0")
    print("LUT[2] = 33.3333")
    print("This suggests LUT[i] = 100/(i+1)")
    print("\nBut our indexing is: idx = sum_exp * 8")
    print("For sum_exp=1.0: idx=8, but we need idx where LUT[idx] ≈ 1.0")
    print("LUT[99] should be ≈ 1.0, so we need idx = 99 when sum_exp = 1.0")
    print("This means: idx = sum_exp * 100 - 1 (approximately)")
    
    print("\n=== Corrected Mapping ===")
    print("For LUT covering [0.01, 32] with step 0.125:")
    print("idx = (sum_exp - 0.01) / 0.125")
    print("Or simpler: idx = sum_exp * 8 - 0.08")
    
    # Test corrected mapping
    print("\nCorrected sum_exp → index → Expected reciprocal")
    print("-" * 45)
    for sum_exp in test_values:
        # Corrected mapping for [0.01, 32] range
        idx_corrected = max(0, int((sum_exp - 0.01) * 8))
        idx_corrected = min(idx_corrected, 255)
        expected_recip = 1.0 / sum_exp
        print(f"{sum_exp:6.2f} → {idx_corrected:3d} → {expected_recip:8.4f}")

if __name__ == "__main__":
    analyze_lut_indexing()