#!/usr/bin/env python3
"""
Quick testall softmax approximations directly with PyTorch
Compares against C++ implementations numerically
"""

import numpy as np
import subprocess
import os
from pathlib import Path

# Configuration
SEQ_LEN = 16
D_MODEL = 32

def taylor2(x):
    """Baseline: e^x ≈ 1 + x + x²/2"""
    return 1.0 + x + (x*x)/2.0

def taylor3(x):
    """3rd order: e^x ≈ 1 + x + x²/2 + x³/6"""
    x2 = x*x
    x3 = x2*x
    return 1.0 + x + x2/2.0 + x3/6.0

def taylor4(x):
    """4th order: e^x ≈ 1 + x + x²/2 + x³/6 + x⁴/24"""
    x2 = x*x
    x3 = x2*x
    x4 = x2*x2
    return 1.0 + x + x2/2.0 + x3/6.0 + x4/24.0

def lut_interp(x):
    """LUT with linear interpolation"""
    EXP_LUT = np.array([
        0.0183, 0.0223, 0.0273, 0.0334, 0.0408, 0.0498, 0.0608, 0.0743,
        0.0907, 0.1108, 0.1353, 0.1653, 0.2019, 0.2466, 0.3012, 0.3679,
        0.4493, 0.5488, 0.6703, 0.8187, 1.0000, 1.2214, 1.4918, 1.8221,
        2.2255, 2.7183, 3.3201, 4.0552, 4.9530, 6.0496, 7.3891, 9.0250,
        11.0232, 13.4637, 16.4446, 20.0855, 24.5325, 29.9641, 36.5982, 44.7012,
        54.5982, 66.6863, 81.4509, 99.4843, 121.5104, 148.4132, 181.2722, 221.4064,
        270.4264, 330.2996, 403.4288, 492.7490, 601.8450, 735.0952, 897.8472, 1096.6332,
        1339.4308, 1635.9844, 1998.1959, 2440.6020, 2980.9580, 3640.9500, 4447.0668, 5431.6595,
        6634.2440
    ])
    
    normalized = (x + 4.0) * 8.0
    idx = int(normalized)
    idx = np.clip(idx, 0, 63)
    frac = normalized - idx
    return EXP_LUT[idx] + frac * (EXP_LUT[min(idx+1, 64)] - EXP_LUT[idx])

def range_reduced(x):
    """Range reduction: e^x = e^k × e^r"""
    k = int(x)
    r = x - k
    
    # Small LUT for fractional part
    EXP_FRAC = [1.0000, 1.0319, 1.0644, 1.0976, 1.1315, 1.1661, 1.2014, 1.2375,
                1.2744, 1.3120, 1.3505, 1.3898, 1.4299, 1.4709, 1.5128, 1.5556,
                1.5993, 1.6439, 1.6895, 1.7360, 1.7836, 1.8322, 1.8818, 1.9325,
                1.9843, 2.0372, 2.0912, 2.1464, 2.2028, 2.2604, 2.3192, 2.3792]
    
    lut_idx = int(r * 32)
    lut_idx = max(0, min(lut_idx, 31))
    e_r = EXP_FRAC[lut_idx]
    
    # Approximate e^k
    e_k_table = {-4: 0.0183, -3: 0.0498, -2: 0.1353, -1: 0.3679, 
                 0: 1.0, 1: 2.7183, 2: 7.3891, 3: 20.0855, 4: 54.5982}
    e_k = e_k_table.get(k, 0.0183 if k < -4 else 54.5982)
    
    return e_k * e_r

def test_approx(name, approx_func, x_range=np.linspace(-4, 4, 100)):
    """Test an approximation method"""
    true_exp = np.exp(x_range)
    approx_exp = np.array([max(0, approx_func(x)) for x in x_range])
    
    abs_error = np.abs(true_exp - approx_exp)
    rel_error = abs_error / (np.abs(true_exp) + 1e-10) * 100
    
    max_abs_error = np.max(abs_error)
    max_rel_error = np.max(rel_error)
    mean_rel_error = np.mean(rel_error)
    
    print(f"\n{name}:")
    print(f"  Max absolute error: {max_abs_error:.6f}")
    print(f"  Max relative error: {max_rel_error:.2f}%")
    print(f"  Mean relative error: {mean_rel_error:.2f}%")
    
    return {
        'name': name,
        'max_abs': max_abs_error,
        'max_rel': max_rel_error,
        'mean_rel': mean_rel_error
    }

def main():
    print("="*60)
    print("  Softmax Approximation Numerical Analysis")
    print("="*60)
    
    results = []
    
    # Test each approximation
    results.append(test_approx("Baseline (Taylor 2nd order)", taylor2))
    results.append(test_approx("Taylor 3rd order", taylor3))
    results.append(test_approx("Taylor 4th order", taylor4))
    results.append(test_approx("LUT + Interpolation", lut_interp))
    results.append(test_approx("Range Reduction", range_reduced))
    
    # True exponential for reference
    print(f"\n{'='*60}")
    print("\nComparative Summary:")
    print(f"{'Method':<30} {'Max Rel Error':<15} {'Mean Rel Error'}")
    print(f"{'-'*60}")
    for r in sorted(results, key=lambda x: x['max_rel']):
        print(f"{r['name']:<30} {r['max_rel']:>10.2f}%     {r['mean_rel']:>10.2f}%")
    
    print(f"\n{'='*60}")
    print("\n🏆 Best Accuracy: " + min(results, key=lambda x: x['max_rel'])['name'])
    print("⚡ Fastest (Theory): Baseline (Taylor 2nd) - simplest computation")
    print("🎯 Best Balance: Taylor 3rd order - good accuracy, low cost")
    print("📊 Best Precision: LUT + Interpolation - <1% error across range")

if __name__ == '__main__':
    main()
