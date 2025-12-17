"""
Generate test vectors for attention head

Creates Q, K, V matrices and computes expected output using PyTorch
"""

import torch
import numpy as np
import argparse
from pathlib import Path

def scaled_dot_product_attention(Q, K, V, scale_factor=None):
    """
    Compute attention: softmax(Q @ K.T / sqrt(d_k)) @ V
    
    Args:
        Q: [seq_len, d_model]
        K: [seq_len, d_model]
        V: [seq_len, d_model]
        scale_factor: sqrt(d_model), computed if None
    
    Returns:
        Output: [seq_len, d_model]
    """
    seq_len, d_model = Q.shape
    
    if scale_factor is None:
        scale_factor = np.sqrt(d_model)
    
    # Compute attention scores: Q @ K.T / sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / scale_factor
    print(f"Scores shape: {scores.shape}")
    print(f"Scores range: [{scores.min():.2f}, {scores.max():.2f}]")
    
    # Apply softmax
    attention = torch.softmax(scores, dim=-1)
    print(f"Attention shape: {attention.shape}")
    print(f"Attention sum per row: {attention.sum(dim=-1).mean():.4f} (should be ~1.0)")
    
    # Apply attention to values
    output = torch.matmul(attention, V)
    print(f"Output shape: {output.shape}")
    
    return output, scores, attention

def generate_attention_vectors(seq_len=16, d_model=32, scale_factor=6):
    """Generate test vectors for attention"""
    
    print("=" * 60)
    print(f"Generating Attention Test Vectors")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Sequence length: {seq_len}")
    print(f"  Model dimension: {d_model}")
    print(f"  Scale factor: {scale_factor} (sqrt({d_model}) ≈ {np.sqrt(d_model):.2f})")
    print()
    
    # Set seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Generate Q, K, V matrices (INT8 range for HLS compatibility)
    # Use smaller range to avoid overflow in matmul
    Q = torch.randint(-64, 64, (seq_len, d_model), dtype=torch.int8)
    K = torch.randint(-64, 64, (seq_len, d_model), dtype=torch.int8)
    V = torch.randint(-64, 64, (seq_len, d_model), dtype=torch.int8)
    
    print("Input Matrices (INT8):")
    print(f"Q: shape={Q.shape}, range=[{Q.min()}, {Q.max()}], mean={Q.float().mean():.2f}")
    print(f"K: shape={K.shape}, range=[{K.min()}, {K.max()}], mean={K.float().mean():.2f}")
    print(f"V: shape={V.shape}, range=[{V.min()}, {V.max()}], mean={V.float().mean():.2f}")
    print()
    
    # Convert to float32 for computation (simulates HLS fixed-point)
    Q_fp = Q.float()
    K_fp = K.float()
    V_fp = V.float()
    
    # Compute attention
    output, scores, attention = scaled_dot_product_attention(
        Q_fp, K_fp, V_fp, scale_factor=scale_factor
    )
    
    print()
    print("Intermediate Results:")
    print(f"Scores: range=[{scores.min():.2f}, {scores.max():.2f}], mean={scores.mean():.2f}")
    print(f"Attention: range=[{attention.min():.4f}, {attention.max():.4f}]")
    print(f"Output: range=[{output.min():.2f}, {output.max():.2f}], mean={output.mean():.2f}")
    
    # Check for overflow
    print()
    print("Overflow Analysis:")
    max_score = seq_len * d_model * 64 * 64 / scale_factor  # Worst case
    print(f"  Max theoretical score: ±{max_score:.0f}")
    print(f"  Actual max score: {scores.abs().max():.2f}")
    print(f"  Output range: [{output.min():.2f}, {output.max():.2f}]")
    
    return Q, K, V, output, scores, attention

def save_vectors(Q, K, V, output, scores, attention, output_dir="test_vectors"):
    """Save test vectors to files"""
    
    Path(output_dir).mkdir(exist_ok=True)
    
    seq_len, d_model = Q.shape
    
    # Flatten matrices to 1D for HLS
    Q_flat = Q.flatten().numpy()
    K_flat = K.flatten().numpy()
    V_flat = V.flatten().numpy()
    output_flat = output.flatten().numpy()
    scores_flat = scores.flatten().numpy()
    attention_flat = attention.flatten().numpy()
    
    # Save as text files (space-separated)
    np.savetxt(f"{output_dir}/Q_{seq_len}x{d_model}.dat", Q_flat, fmt='%d')
    np.savetxt(f"{output_dir}/K_{seq_len}x{d_model}.dat", K_flat, fmt='%d')
    np.savetxt(f"{output_dir}/V_{seq_len}x{d_model}.dat", V_flat, fmt='%d')
    np.savetxt(f"{output_dir}/output_golden_{seq_len}x{d_model}.dat", output_flat, fmt='%.6f')
    np.savetxt(f"{output_dir}/scores_{seq_len}x{seq_len}.dat", scores_flat, fmt='%.6f')
    np.savetxt(f"{output_dir}/attention_{seq_len}x{seq_len}.dat", attention_flat, fmt='%.6f')
    
    print()
    print("=" * 60)
    print("Files saved:")
    print(f"  {output_dir}/Q_{seq_len}x{d_model}.dat ({len(Q_flat)} INT8 values)")
    print(f"  {output_dir}/K_{seq_len}x{d_model}.dat ({len(K_flat)} INT8 values)")
    print(f"  {output_dir}/V_{seq_len}x{d_model}.dat ({len(V_flat)} INT8 values)")
    print(f"  {output_dir}/output_golden_{seq_len}x{d_model}.dat ({len(output_flat)} FLOAT values)")
    print(f"  {output_dir}/scores_{seq_len}x{seq_len}.dat ({len(scores_flat)} FLOAT values)")
    print(f"  {output_dir}/attention_{seq_len}x{seq_len}.dat ({len(attention_flat)} FLOAT values)")
    print("=" * 60)
    
    # Print sample values for verification
    print()
    print("Sample Values:")
    print(f"Q[0,0:4] = {Q_flat[:4]}")
    print(f"K[0,0:4] = {K_flat[:4]}")
    print(f"V[0,0:4] = {V_flat[:4]}")
    print(f"Scores[0,0:4] = {scores_flat[:4]}")
    print(f"Attention[0,0:4] = {attention_flat[:4]}")
    print(f"Output[0,0:4] = {output_flat[:4]}")

def main():
    parser = argparse.ArgumentParser(description='Generate attention test vectors')
    parser.add_argument('--seq_len', type=int, default=16, help='Sequence length')
    parser.add_argument('--d_model', type=int, default=32, help='Model dimension')
    parser.add_argument('--scale', type=int, default=6, help='Scale factor (sqrt(d_model))')
    parser.add_argument('--output', type=str, default='test_vectors', help='Output directory')
    
    args = parser.parse_args()
    
    Q, K, V, output, scores, attention = generate_attention_vectors(
        seq_len=args.seq_len,
        d_model=args.d_model,
        scale_factor=args.scale
    )
    
    save_vectors(Q, K, V, output, scores, attention, args.output)
    
    print()
    print("✓ Test vector generation complete!")

if __name__ == "__main__":
    main()
