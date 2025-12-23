"""
Debug multi-head attention by comparing individual head extractions
"""

import torch
import numpy as np

def debug_head_extraction():
    """Check if head extraction logic matches PyTorch"""
    
    # Use same test data as generated 
    torch.manual_seed(42)
    Q = torch.randint(-64, 64, (32, 32), dtype=torch.int8).float()
    
    print("=== Head Extraction Debug ===")
    print(f"Q shape: {Q.shape}")
    print(f"Q[0,0:8] = {Q[0,0:8].numpy()}")  # First 8 elements of first row
    
    # PyTorch multi-head reshaping
    Q_multihead = Q.view(32, 4, 8)  # [seq_len, num_heads, d_head]
    
    print(f"\nPyTorch multi-head reshape:")
    print(f"Q_multihead shape: {Q_multihead.shape}")
    for h in range(4):
        print(f"Head {h} Q[0,0:4] = {Q_multihead[0, h, 0:4].numpy()}")
    
    # My HLS extraction logic (simulated)
    print(f"\nHLS extraction simulation:")
    for h in range(4):
        start_col = h * 8  # 0, 8, 16, 24
        extracted = Q[0, start_col:start_col+4]  # First 4 elements of head h
        print(f"Head {h} Q[0,0:4] = {extracted.numpy()}")
    
    # Check if they match
    print(f"\nVerification:")
    for h in range(4):
        start_col = h * 8
        pytorch_head = Q_multihead[0, h, 0:4]
        hls_head = Q[0, start_col:start_col+4]
        match = torch.allclose(pytorch_head, hls_head)
        print(f"Head {h} extraction matches: {match}")
        if not match:
            print(f"  PyTorch: {pytorch_head.numpy()}")
            print(f"  HLS sim: {hls_head.numpy()}")

def debug_attention_computation():
    """Compare single head attention computation"""
    
    torch.manual_seed(42)
    Q = torch.randint(-64, 64, (32, 32), dtype=torch.int8).float()
    K = torch.randint(-64, 64, (32, 32), dtype=torch.int8).float()  
    V = torch.randint(-64, 64, (32, 32), dtype=torch.int8).float()
    
    # Extract head 0 for both methods
    print(f"\n=== Head 0 Attention Computation Debug ===")
    
    # PyTorch method
    Q_multihead = Q.view(32, 4, 8)
    K_multihead = K.view(32, 4, 8)
    V_multihead = V.view(32, 4, 8)
    
    Q_h = Q_multihead[:, 0, :]  # [32, 8]
    K_h = K_multihead[:, 0, :]  # [32, 8]
    V_h = V_multihead[:, 0, :]  # [32, 8]
    
    # Attention computation
    scores_pytorch = torch.matmul(Q_h, K_h.transpose(-2, -1)) / np.sqrt(8)  # [32, 32]
    attn_pytorch = torch.softmax(scores_pytorch, dim=-1)
    out_pytorch = torch.matmul(attn_pytorch, V_h)  # [32, 8]
    
    print(f"PyTorch Head 0:")
    print(f"  Q_h[0,0:4] = {Q_h[0,0:4].numpy()}")
    print(f"  Scores[0,0:4] = {scores_pytorch[0,0:4].numpy()}")
    print(f"  Output[0,0:4] = {out_pytorch[0,0:4].numpy()}")
    
    # HLS method (simulated)
    Q_h_hls = Q[:, 0:8]  # Extract columns 0:8
    K_h_hls = K[:, 0:8]
    V_h_hls = V[:, 0:8]
    
    scores_hls = torch.matmul(Q_h_hls, K_h_hls.transpose(-2, -1)) / 3.0  # Using HLS scale factor
    attn_hls = torch.softmax(scores_hls, dim=-1)
    out_hls = torch.matmul(attn_hls, V_h_hls)
    
    print(f"\nHLS simulation Head 0:")
    print(f"  Q_h[0,0:4] = {Q_h_hls[0,0:4].numpy()}")
    print(f"  Scores[0,0:4] = {scores_hls[0,0:4].numpy()}")  
    print(f"  Output[0,0:4] = {out_hls[0,0:4].numpy()}")
    
    # Compare
    print(f"\nComparison:")
    print(f"  Q_h match: {torch.allclose(Q_h, Q_h_hls, atol=1e-6)}")
    print(f"  Scale factor difference: sqrt(8)={np.sqrt(8):.3f} vs 3.0 = {abs(np.sqrt(8) - 3.0)/np.sqrt(8)*100:.1f}% error")
    print(f"  Output difference: {torch.abs(out_pytorch - out_hls).max().item():.3f}")

if __name__ == "__main__":
    debug_head_extraction()
    debug_attention_computation()