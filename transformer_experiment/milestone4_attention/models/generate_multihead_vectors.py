"""
Generate multi-head attention test vectors

Creates Q, K, V matrices and computes expected multi-head attention output using PyTorch
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

def multihead_attention_pytorch(Q, K, V, num_heads=4):
    """
    Compute multi-head attention: 
    1. Split Q,K,V into num_heads
    2. Apply attention to each head 
    3. Concatenate results
    
    Args:
        Q, K, V: [seq_len, d_model] = [32, 32]
        num_heads: Number of attention heads = 4
    
    Returns:
        output: [seq_len, d_model] = [32, 32]
        head_outputs: List of individual head outputs for debugging
    """
    seq_len, d_model = Q.shape
    d_head = d_model // num_heads  # 32 // 4 = 8
    
    print(f"Multi-head config: {num_heads} heads × {d_head} dimensions")
    
    # Reshape for multi-head: [seq_len, d_model] → [seq_len, num_heads, d_head]
    Q_multihead = Q.view(seq_len, num_heads, d_head)  # [32, 4, 8]
    K_multihead = K.view(seq_len, num_heads, d_head)  # [32, 4, 8] 
    V_multihead = V.view(seq_len, num_heads, d_head)  # [32, 4, 8]
    
    print(f"Q_multihead shape: {Q_multihead.shape}")
    
    # Process each head
    head_outputs = []
    for h in range(num_heads):
        print(f"\n--- Head {h} ---")
        
        Q_h = Q_multihead[:, h, :]  # [32, 8]
        K_h = K_multihead[:, h, :]  # [32, 8] 
        V_h = V_multihead[:, h, :]  # [32, 8]
        
        print(f"Q_h shape: {Q_h.shape}, range: [{Q_h.min():.1f}, {Q_h.max():.1f}]")
        
        # Compute attention scores: Q_h @ K_h^T / scale_factor
        # Using integer /3 to match HLS (instead of /sqrt(8) = /2.828)
        scores_h = torch.matmul(Q_h, K_h.transpose(-2, -1)) / 3.0  # [32, 32]
        print(f"Scores_h range: [{scores_h.min():.2f}, {scores_h.max():.2f}]")
        
        # Apply softmax
        attn_h = torch.softmax(scores_h, dim=-1)  # [32, 32]
        print(f"Attention_h sum per row: {attn_h.sum(dim=-1).mean():.4f}")
        
        # Apply to values
        out_h = torch.matmul(attn_h, V_h)  # [32, 8]
        print(f"Output_h shape: {out_h.shape}, range: [{out_h.min():.2f}, {out_h.max():.2f}]")
        
        head_outputs.append({
            'Q': Q_h.clone(),
            'K': K_h.clone(), 
            'V': V_h.clone(),
            'scores': scores_h.clone(),
            'attention': attn_h.clone(),
            'output': out_h.clone()
        })
    
    # Concatenate head outputs back to full dimension
    concat_outputs = torch.stack([head['output'] for head in head_outputs], dim=1)  # [32, 4, 8]
    final_output = concat_outputs.view(seq_len, d_model)  # [32, 32]
    
    print(f"\nFinal output shape: {final_output.shape}")
    print(f"Final output range: [{final_output.min():.2f}, {final_output.max():.2f}]")
    
    return final_output, head_outputs

def generate_multihead_vectors(seq_len=32, d_model=32, num_heads=4):
    """Generate test vectors for multi-head attention"""
    
    print("=" * 70)
    print("Generating Multi-Head Attention Test Vectors")
    print("=" * 70)
    print(f"Configuration:")
    print(f"  Sequence length: {seq_len}")
    print(f"  Model dimension: {d_model}") 
    print(f"  Number of heads: {num_heads}")
    print(f"  Head dimension: {d_model // num_heads}")
    print()
    
    # Set seed for reproducibility (same as single-head for comparison)
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Generate same Q, K, V as single-head (for comparison)
    Q = torch.randint(-64, 64, (seq_len, d_model), dtype=torch.int8)
    K = torch.randint(-64, 64, (seq_len, d_model), dtype=torch.int8)
    V = torch.randint(-64, 64, (seq_len, d_model), dtype=torch.int8)
    
    print("Input Matrices (INT8):")
    print(f"Q: shape={Q.shape}, range=[{Q.min()}, {Q.max()}], mean={Q.float().mean():.2f}")
    print(f"K: shape={K.shape}, range=[{K.min()}, {K.max()}], mean={K.float().mean():.2f}")
    print(f"V: shape={V.shape}, range=[{V.min()}, {V.max()}], mean={V.float().mean():.2f}")
    
    # Convert to float for computation
    Q_fp = Q.float()
    K_fp = K.float() 
    V_fp = V.float()
    
    # Compute multi-head attention
    output, head_outputs = multihead_attention_pytorch(Q_fp, K_fp, V_fp, num_heads)
    
    print("\n" + "=" * 50)
    print("Multi-Head Results Summary:")
    print("=" * 50)
    print(f"Output range: [{output.min():.2f}, {output.max():.2f}]")
    print(f"Output mean: {output.mean():.2f}")
    
    # Compare with single-head attention for reference
    print(f"\nIndividual Head Ranges:")
    for h, head in enumerate(head_outputs):
        out_h = head['output']
        print(f"  Head {h}: [{out_h.min():.2f}, {out_h.max():.2f}], mean={out_h.mean():.2f}")
    
    return Q, K, V, output, head_outputs

def save_multihead_vectors(Q, K, V, output, head_outputs, output_dir="test_vectors_multihead"):
    """Save test vectors to files"""
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"\nSaving vectors to {output_dir}/")
    
    # Save input matrices (same format as single-head)  
    def save_int8_matrix(matrix, filename):
        with open(output_path / filename, 'w') as f:
            for val in matrix.flatten().numpy():
                f.write(f"{val}\n")
    
    def save_float_matrix(matrix, filename):
        with open(output_path / filename, 'w') as f:
            for val in matrix.flatten().numpy():
                f.write(f"{val:.6f}\n")
    
    # Input matrices
    save_int8_matrix(Q, "Q_32x32_multihead.dat")
    save_int8_matrix(K, "K_32x32_multihead.dat")
    save_int8_matrix(V, "V_32x32_multihead.dat")
    
    # Multi-head output  
    save_float_matrix(output, "output_golden_32x32_multihead.dat")
    
    # Individual head data for debugging
    for h, head in enumerate(head_outputs):
        save_int8_matrix(head['Q'], f"Q_head{h}_32x8.dat")
        save_int8_matrix(head['K'], f"K_head{h}_32x8.dat") 
        save_int8_matrix(head['V'], f"V_head{h}_32x8.dat")
        save_float_matrix(head['scores'], f"scores_head{h}_32x32.dat")
        save_float_matrix(head['attention'], f"attention_head{h}_32x32.dat")
        save_float_matrix(head['output'], f"output_head{h}_32x8.dat")
    
    print(f"Files saved:")
    print(f"  Main: Q/K/V_32x32_multihead.dat, output_golden_32x32_multihead.dat")
    print(f"  Heads: Q/K/V/scores/attention/output for each of 4 heads")
    
    # Print sample values
    print(f"\nSample Values:")
    print(f"Q[0,0:4] = {Q[0,0:4].numpy()}")
    print(f"Output[0,0:4] = {output[0,0:4].numpy()}")
    for h in range(min(2, len(head_outputs))):  # Show first 2 heads
        head = head_outputs[h]
        print(f"Head {h} Q[0,0:4] = {head['Q'][0,0:4].numpy()}")
        print(f"Head {h} Output[0,0:4] = {head['output'][0,0:4].numpy()}")

def main():
    # Generate multi-head attention vectors
    Q, K, V, output, head_outputs = generate_multihead_vectors()
    
    # Save vectors
    save_multihead_vectors(Q, K, V, output, head_outputs)
    
    print(f"\n✓ Multi-head attention test vector generation complete!")

if __name__ == "__main__":
    main()