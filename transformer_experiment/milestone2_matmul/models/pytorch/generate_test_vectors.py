#!/usr/bin/env python3
"""
PyTorch Golden Reference Generator for INT8 MatMul

This script generates test vectors for verifying HLS matmul implementations:
- Generates random INT8 matrices A and B
- Computes golden reference C = A @ B using PyTorch
- Saves matrices in plain text format for HLS testbench consumption

Matrix Dimensions:
- 16x16: Baseline
- 32x32: Pipelined
- 64x64: Tiled
- 128x128: Streaming

INT8 Arithmetic:
- Input matrices: INT8 (-128 to 127)
- Output matrix: INT32 (to prevent overflow)
- PyTorch internally uses INT32 for accumulation

Usage:
    python generate_test_vectors.py [--size SIZE] [--seed SEED]
    
Examples:
    python generate_test_vectors.py --size 16
    python generate_test_vectors.py --size 32 --seed 42
"""

import torch
import numpy as np
import argparse
import os
from pathlib import Path


def generate_test_vectors(M, K, N, seed=42, output_dir="test_vectors"):
    """
    Generate random INT8 matrices and compute golden reference
    
Args:
        M: Number of rows in A
        K: Number of cols in A (and rows in B)
        N: Number of cols in B
        seed: Random seed for reproducibility
        output_dir: Directory to save test vector files
    
    Returns:
        A, B, C: Generated matrices as numpy arrays
    """
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    print(f"\n{'='*50}")
    print(f"Generating Test Vectors: {M}×{K} @ {K}×{N}")
    print(f"{'='*50}")
    
    # Generate random INT8 matrices
    # Range: -128 to 127 (valid INT8 range)
    A = torch.randint(-128, 127, (M, K), dtype=torch.int8)
    B = torch.randint(-128, 127, (K, N), dtype=torch.int8)
    
    print(f"Matrix A: {M}×{K}, dtype=int8")
    print(f"  Min={A.min().item()}, Max={A.max().item()}, Mean={A.float().mean():.2f}")
    
    print(f"Matrix B: {K}×{N}, dtype=int8")
    print(f"  Min={B.min().item()}, Max={B.max().item()}, Mean={B.float().mean():.2f}")
    
    # Compute golden reference using INT32 accumulation
    # PyTorch matmul automatically promotes int8 to int32 for accumulation
    A_int32 = A.to(torch.int32)
    B_int32 = B.to(torch.int32)
    C = torch.matmul(A_int32, B_int32)
    
    print(f"Matrix C: {M}×{N}, dtype=int32")
    print(f"  Min={C.min().item()}, Max={C.max().item()}, Mean={C.float().mean():.2f}")
    
    # Check for potential overflow issues
    max_possible = 128 * 128 * K  # worst case: all max values
    print(f"\nOverflow Analysis:")
    print(f"  Max possible value: ±{max_possible}")
    print(f"  INT32 range: ±{2**31-1}")
    print(f"  Actual max: {max(abs(C.min().item()), abs(C.max().item()))}")
    print(f"  Safe: {'✓' if max(abs(C.min().item()), abs(C.max().item())) < 2**31 else '✗'}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save matrices in row-major order (C-style)
    # Format: One value per line for easy parsing in C++
    A_flat = A.flatten().numpy()
    B_flat = B.flatten().numpy()
    C_flat = C.flatten().numpy()
    
    size_str = f"{M}x{N}" if M == N else f"{M}x{K}x{N}"
    
    A_file = os.path.join(output_dir, f"A_{size_str}.dat")
    B_file = os.path.join(output_dir, f"B_{size_str}.dat")
    C_file = os.path.join(output_dir, f"C_golden_{size_str}.dat")
    
    np.savetxt(A_file, A_flat, fmt='%d')
    np.savetxt(B_file, B_flat, fmt='%d')
    np.savetxt(C_file, C_flat, fmt='%d')
    
    print(f"\n{'='*50}")
    print(f"Files saved to: {output_dir}/")
    print(f"  {os.path.basename(A_file)} ({M*K} INT8 values)")
    print(f"  {os.path.basename(B_file)} ({K*N} INT8 values)")
    print(f"  {os.path.basename(C_file)} ({M*N} INT32 values)")
    print(f"{'='*50}\n")
    
    return A.numpy(), B.numpy(), C.numpy()


def verify_matmul(A, B, C_expected):
    """
    Verify matrix multiplication result
    
    Args:
        A: Input matrix A (INT8)
        B: Input matrix B (INT8)
        C_expected: Expected output C (INT32)
    
    Returns:
        True if verification passes
    """
    # Recompute using numpy for verification
    C_numpy = np.matmul(A.astype(np.int32), B.astype(np.int32))
    
    if np.array_equal(C_numpy, C_expected):
        print("✓ Verification PASSED: NumPy matches PyTorch")
        return True
    else:
        print("✗ Verification FAILED: Mismatch detected")
        diff = np.abs(C_numpy - C_expected)
        print(f"  Max difference: {diff.max()}")
        print(f"  Mean difference: {diff.mean()}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Generate INT8 matmul test vectors with PyTorch golden reference"
    )
    parser.add_argument(
        '--size', 
        type=int, 
        default=None,
        help='Matrix size (for square matrices). Options: 16, 32, 64, 128'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Generate test vectors for all sizes (16, 32, 64, 128)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='test_vectors',
        help='Output directory for test vector files'
    )
    
    args = parser.parse_args()
    
    # Determine which sizes to generate
    if args.all:
        sizes = [16, 32, 64, 128]
    elif args.size:
        sizes = [args.size]
    else:
        sizes = [16]  # Default to 16x16
    
    print("\n" + "="*60)
    print("INT8 Matrix Multiplication - Test Vector Generator")
    print("="*60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"Random seed: {args.seed}")
    print(f"Output directory: {args.output_dir}")
    print(f"Generating sizes: {sizes}")
    print("="*60)
    
    # Generate test vectors for each size
    for size in sizes:
        A, B, C = generate_test_vectors(
            M=size, 
            K=size, 
            N=size, 
            seed=args.seed,
            output_dir=args.output_dir
        )
        
        # Verify correctness
        verify_matmul(A, B, C)
    
    print("\n✓ All test vectors generated successfully!")
    print(f"\nNext steps:")
    print(f"  1. Navigate to HLS testbench directory")
    print(f"  2. Run: vitis_hls -f build_matmul.tcl")
    print(f"  3. Verify C simulation matches golden reference\n")


if __name__ == "__main__":
    main()
