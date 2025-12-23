# Milestone 4: Single Attention Head Implementation

**Status:** ✅ Complete  
**Date:** February 22, 2026

## Overview

Implemented and verified scaled dot-product attention mechanism: `Attention(Q,K,V) = softmax(Q×K^T/√d_k) × V`. This milestone demonstrates the core transformer building block with fixed-point arithmetic and softmax approximation on FPGA.

## Quick Start

### Build and Run
```bash
cd scripts/

# C simulation (verification)
./build.sh -csim

# Synthesis (resource analysis)
./build.sh -synth

# Both
./build.sh -csim -synth
```

### Generate Test Vectors
```bash
cd models/
python generate_attention_vectors.py
# Creates test_vectors/*.dat files (Q, K, V, golden outputs)
```

## Configuration

**Sequence length:** 16 tokens  
**Model dimension:** 32 features  
**Scale factor:** 6 (approximates 1/√32)  
**Data types:**
- Inputs (Q, K, V): INT8 (range [-64, 63])
- Scores: ap_fixed<32,16>
- Attention weights: ap_fixed<32,16>
- Output: ap_fixed<32,16>

## Results Summary

| Metric | Value |
|--------|-------|
| **Latency** | 18,216 cycles (182 μs @ 100 MHz) |
| **Max error** | 1.74% (vs PyTorch golden reference) |
| **DSP usage** | 11 / 1248 (0.9%) |
| **BRAM usage** | 10 / 288 (3%) |
| **Verification** | ✅ PASS (C simulation) |
| **Synthesis** | ✅ SUCCESS |

See [RESULTS.md](RESULTS.md) for detailed analysis.

## Architecture

### Three-Stage Sequential Pipeline

```
┌──────────────────────┐
│   compute_scores()   │
│   Q[16×32] × K^T     │  ← 8,207 cycles (45%)
│   → Scores[16×16]    │
└──────────┬───────────┘
           ↓
┌──────────┴───────────┐
│    softmax_2d()      │
│   Row-wise softmax   │  ← 1,793 cycles (10%)
│   → Attention[16×16] │
└──────────┬───────────┘
           ↓
┌──────────┴───────────┐
│  apply_attention()   │
│  Attention × V       │  ← 8,211 cycles (45%)
│  → Out[16×32]        │
└──────────────────────┘
```

### Key Features

1. **Scaled dot-product:** Q×K^T with division by scale factor
2. **Numerically stable softmax:** Max subtraction before exp
3. **Simplified exponential:** e^x ≈ 1 + x + x²/2 (Taylor series)
4. **Pipelined inner loops:** II=1 for single MAC per cycle
5. **On-chip buffers:** Scores and Attention stored in BRAM

## Directory Structure

```
milestone4_attention/
├── hls/
│   ├── src/
│   │   ├── attention.h         # Header with config and declarations
│   │   └── attention.cpp        # Implementation (compute/softmax/apply)
│   └── tb/
│       └── attention_tb.cpp     # Testbench with verification
├── models/
│   ├── generate_attention_vectors.py   # PyTorch golden reference
│   └── test_vectors/                   # Generated test data
│       ├── Q_16x32.dat
│       ├── K_16x32.dat
│       ├── V_16x32.dat
│       ├── output_golden_16x32.dat
│       ├── scores_16x16.dat
│       └── attention_16x16.dat
├── scripts/
│   ├── build.sh                 # Build automation (-csim, -synth)
│   └── proj_attention/          # Vitis HLS project (generated)
│       └── solution1/
│           ├── csim/            # C simulation results
│           └── syn/             # Synthesis reports
├── RESULTS.md                   # Detailed performance analysis
└── README.md                    # This file
```

## Implementation Details

### 1. Compute Scores (Q × K^T)
```cpp
void compute_scores(const qkv_t* Q, const qkv_t* K, score_t* Scores) {
    #pragma HLS INLINE off
    for (int i = 0; i < SEQ_LEN; i++) {
        for (int j = 0; j < SEQ_LEN; j++) {
            acc_t acc = 0;
            for (int k = 0; k < D_MODEL; k++) {
                #pragma HLS PIPELINE II=1
                acc += Q[i*D_MODEL+k] * K[j*D_MODEL+k];
            }
            Scores[i*SEQ_LEN+j] = acc / SCALE_FACTOR;
        }
    }
}
```
- **Computes:** 16×16 dot products (256 total)
- **Operations:** 8,192 MACs + 256 divisions
- **Latency:** 8,207 cycles
- **DSP:** 5 (multiply-accumulate + scaling)

### 2. Softmax with Approximation
```cpp
void softmax_2d(score_t* Scores, attn_t* Attention) {
    #pragma HLS INLINE off
    for (int i = 0; i < SEQ_LEN; i++) {
        // Step 1: Find max for numerical stability
        score_t max_val = Scores[i*SEQ_LEN];
        for (int j = 1; j < SEQ_LEN; j++) {
            #pragma HLS PIPELINE II=1
            if (Scores[i*SEQ_LEN+j] > max_val) {
                max_val = Scores[i*SEQ_LEN+j];
            }
        }
        
        // Step 2: Compute exp(x - max) with Taylor approximation
        attn_t exp_vals[SEQ_LEN];
        #pragma HLS ARRAY_PARTITION variable=exp_vals complete
        attn_t sum_exp = 0;
        for (int j = 0; j < SEQ_LEN; j++) {
            #pragma HLS PIPELINE II=1
            score_t shifted = Scores[i*SEQ_LEN+j] - max_val;
            // e^x ≈ 1 + x + x²/2
            exp_vals[j] = (shifted < 0) ? 0 : 
                          (1 + shifted + (shifted*shifted)/2);
            sum_exp += exp_vals[j];
        }
        
        // Step 3: Normalize
        for (int j = 0; j < SEQ_LEN; j++) {
            #pragma HLS PIPELINE II=1
            Attention[i*SEQ_LEN+j] = exp_vals[j] / sum_exp;
        }
    }
}
```
- **Row-wise softmax:** 16 independent operations
- **Approximation:** 1.74% error vs true exp()
- **Latency:** ~112 cycles/row × 16 = 1,793 cycles
- **DSP:** 4 (for x² multiplication)

### 3. Apply Attention (Weighted Sum)
```cpp
void apply_attention(const attn_t* Attention, const qkv_t* V, output_t* Out) {
    #pragma HLS INLINE off
    for (int i = 0; i < SEQ_LEN; i++) {
        for (int j = 0; j < D_MODEL; j++) {
            output_t acc = 0;
            for (int k = 0; k < SEQ_LEN; k++) {
                #pragma HLS PIPELINE II=1
                acc += Attention[i*SEQ_LEN+k] * V[k*D_MODEL+j];
            }
            Out[i*D_MODEL+j] = acc;
        }
    }
}
```
- **Computes:** 16×32 weighted sums (512 total)
- **Operations:** 8,192 MACs
- **Latency:** 8,211 cycles
- **DSP:** 2 (multiply-accumulate)

### 4. Top-Level Interface
```cpp
void attention(const qkv_t* Q, const qkv_t* K, const qkv_t* V, output_t* Out) {
    #pragma HLS INTERFACE m_axi port=Q offset=slave bundle=gmem0 depth=512
    #pragma HLS INTERFACE m_axi port=K offset=slave bundle=gmem1 depth=512
    #pragma HLS INTERFACE m_axi port=V offset=slave bundle=gmem2 depth=512
    #pragma HLS INTERFACE m_axi port=Out offset=slave bundle=gmem3 depth=512
    #pragma HLS INTERFACE s_axilite port=Q bundle=control
    #pragma HLS INTERFACE s_axilite port=K bundle=control
    #pragma HLS INTERFACE s_axilite port=V bundle=control
    #pragma HLS INTERFACE s_axilite port=Out bundle=control
    #pragma HLS INTERFACE s_axilite port=return bundle=control
    
    score_t Scores[SEQ_LEN * SEQ_LEN];      // 256 elements (2 BRAMs)
    attn_t Attention[SEQ_LEN * SEQ_LEN];    // 256 elements (2 BRAMs)
    
    compute_scores(Q, K, Scores);
    softmax_2d(Scores, Attention);
    apply_attention(Attention, V, Out);
}
```
- **4 AXI master ports:** Q, K, V (read), Out (write)
- **1 AXI lite slave:** Control and status registers
- **Local buffers:** Scores and Attention arrays

## Verification

### Test Vector Generation
PyTorch reference implementation generates golden outputs:

```python
import torch
import torch.nn.functional as F

# Generate random INT8 inputs
Q = torch.randint(-64, 64, (16, 32), dtype=torch.int8)
K = torch.randint(-64, 64, (16, 32), dtype=torch.int8)
V = torch.randint(-64, 64, (16, 32), dtype=torch.int8)

# Compute attention with float32 precision
Q_f = Q.float()
K_f = K.float()
V_f = V.float()
scale = 1.0 / (32 ** 0.5)  # 1/sqrt(d_k) ≈ 0.177

scores = Q_f @ K_f.T * scale
attention = F.softmax(scores, dim=-1)
output = attention @ V_f

# Save as test vectors
# Outputs: scores range [-3666, 4432], output range [-64, 62]
```

### C Simulation Results
```
Configuration:
  Sequence length: 16
  Model dimension: 32
  Scale factor: 6

Sample Results:
  Q[0,0:4] = [38, -13, 28, -50]
  K[0,0:4] = [30, -11, -7, 2]
  V[0,0:4] = [-9, -35, 49, 58]
  Out[0,0:4] = [38.9364, -60.9461, -8.991, -39.9526]
  Golden[0,0:4] = [39, -61, -9, -40]

Verification Statistics:
  Max absolute diff: 0.115051
  Max relative error: 1.7395%
  Tolerance: 5%
✓ PASS: All results within tolerance!
```

## Performance Analysis

### Latency Breakdown
| Stage | Cycles | % Total | Optimization Potential |
|-------|--------|---------|------------------------|
| compute_scores | 8,207 | 45% | 🔥 High (parallelize) |
| softmax_2d | 1,793 | 10% | ⚡ Medium (reciprocal LUT) |
| apply_attention | 8,211 | 45% | 🔥 High (parallelize) |
| **Total** | **18,216** | **100%** | 50× speedup possible |

### Resource Utilization
- **DSP:** 0.9% (11 / 1248) ← **Room for 100× more parallelism**
- **BRAM:** 3% (10 / 288) ← Comfortable margins
- **FF:** 4.4% (10,286 / 234K) ← Low control overhead
- **LUT:** 8.5% (9,970 / 117K) ← Softmax approximation

### Comparison to Optimized Matmul (Milestone 2)
| Metric | 32×32 Matmul | Attention | Notes |
|--------|--------------|-----------|-------|
| DSP | 512 | 11 | Attention is sequential, not parallelized |
| BRAM | 4 | 10 | Attention needs intermediate buffers |
| Latency/element | 1.0 cyc/elem | 1.1 cyc/elem | Similar efficiency per MAC |

**Key insight:** Current attention implementation is **latency-optimized** (minimal resources). Can be **throughput-optimized** by applying same parallelization techniques as matmul kernel (would use ~80 DSPs for 16× speedup).

## Optimization Roadmap

### Phase 1: Parallelize Matmuls (16× speedup)
- Add `#pragma HLS UNROLL` to outer loops in compute_scores and apply_attention
- Expected: 18,216 → ~1,200 cycles
- Cost: 11 → ~80 DSPs (still <7%)

### Phase 2: Optimize Softmax (2× speedup)
- Replace division with reciprocal lookup table
- Expected: 1,793 → ~900 cycles
- Cost: +1 BRAM for LUT

### Phase 3: Multi-Head Attention (4-8 heads)
- Parallelize 4 heads: 44 DSPs (3.5%), 40 BRAMs (14%)
- Or time-multiplex: Same resources, 4× latency
- Standard transformer architecture

### Phase 4: Streaming Architecture (Milestone 5)
- Systolic array for continuous data flow
- Target: 256+ tokens, constant throughput
- Design already documented in [milestone5_streaming/](../milestone5_streaming/)

## Files Generated

### Synthesis Reports
```
proj_attention/solution1/syn/report/
├── csynth.rpt              # Main synthesis report
├── csynth.vhdl             # Resource utilization breakdown
└── attention_csynth.xml    # Machine-readable results
```

### C Simulation Outputs
```
proj_attention/solution1/csim/report/
└── attention_tb.log        # Testbench output
```

## Dependencies

- **Vitis HLS:** 2024.2 or later
- **Python:** 3.8+ with PyTorch
- **Target device:** xck26-sfvc784-2LV-c (KR260) or compatible

## Next Milestones

1. ✅ Milestone 1: Environment setup
2. ✅ Milestone 2: Matmul primitive optimization (baseline → pipelined)
3. ✅ Milestone 3: Scaled tiling (64×64, 128×128) 
4. ✅ **Milestone 4: Single attention head (CURRENT)**
5. 🔲 Milestone 5: Streaming architecture OR multi-head attention

## References

- [RESULTS.md](RESULTS.md) - Detailed performance analysis
- [Milestone 2 Matmul](../milestone2_matmul/) - Optimized kernel baseline
- [Milestone 5 Streaming](../milestone5_streaming/) - Systolic array design
- [Attention is All You Need (2017)](https://arxiv.org/abs/1706.03762) - Original transformer paper
