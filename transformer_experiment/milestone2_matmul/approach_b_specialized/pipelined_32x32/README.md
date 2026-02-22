# Pipelined 32×32 Matrix Multiplication

## Overview

This implementation extends the baseline 16×16 matmul with **explicit HLS optimization pragmas** to improve throughput and resource utilization. The goal is to achieve near-maximum parallelism through pipelining, array partitioning, and loop unrolling.

### Design Philosophy

The baseline relied on HLS auto-optimization, which flattened loops and achieved II=16. This pipelined version takes manual control with pragmas to:

1. **Target II=1** on inner loops for maximum throughput
2. **Partition arrays** to enable parallel memory access
3. **Unroll loops** to instantiate multiple compute units
4. **Use local buffers** to optimize memory access patterns

---

## Key Optimizations

### 1. **Local Buffers**
```cpp
int8_t local_A[SIZE][SIZE];
int8_t local_B[SIZE][SIZE];
int32_t local_C[SIZE][SIZE];
```

- **Why**: External memory (DRAM) has high latency and limited bandwidth
- **Benefit**: On-chip BRAM has single-cycle access → enables high II
- **Cost**: 32×32 INT8 = 1 KB each for A/B, 4 KB for C (total ~6 KB BRAM)

### 2. **Array Partitioning**
```cpp
#pragma HLS ARRAY_PARTITION variable=local_A cyclic factor=32 dim=2
#pragma HLS ARRAY_PARTITION variable=local_B cyclic factor=32 dim=1
#pragma HLS ARRAY_PARTITION variable=local_C complete dim=0
```

- **local_A**: Partition columns (dim=2) → parallel access to A[i,k] for k=0..31
- **local_B**: Partition rows (dim=1) → parallel access to B[k,j] for k=0..31
- **local_C**: Complete partition → all elements accessible in parallel
- **Effect**: Creates 32 memory banks → 32 simultaneous reads/writes

### 3. **Pipeline II=1**
```cpp
matmul_dot: for (int k = 0; k < SIZE; k++) {
    #pragma HLS PIPELINE II=1
    #pragma HLS UNROLL factor=32
    acc += local_A[i][k] * local_B[k][j];
}
```

- **PIPELINE II=1**: Start new iteration every cycle (vs II=16 baseline)
- **UNROLL factor=32**: Compute all 32 dot product elements in parallel
- **Combined**: 32 multiplications per cycle → 32 DSP units active

### 4. **Burst Memory Transfers**
```cpp
load_a_row: for (int i = 0; i < SIZE; i++) {
    load_a_col: for (int j = 0; j < SIZE; j++) {
        #pragma HLS PIPELINE II=1
        local_A[i][j] = A[i * SIZE + j];
    }
}
```

- **Sequential access** (row-major) enables burst inference by HLS
- **Amortizes** latency over large transfers (1024 elements)
- **Minimizes** memory transfer overhead

---

## Expected Performance Changes

### Baseline vs Pipelined

| Metric              | Baseline 16×16 | Pipelined 32×32 | Change      |
|---------------------|----------------|-----------------|-------------|
| **II**              | 16             | ~1              | 16× better  |
| **DSP**             | 8              | 50-100          | 12× more    |
| **Latency**         | 4116 cycles    | ~5000 cycles    | Minor +     |
| **Throughput**      | 1/16 iter/cyc  | 1 iter/cyc      | 16× better  |
| **BRAM**            | 6 blocks       | 50-80 blocks    | 10× more    |
| **Fmax**            | 137 MHz        | 80-120 MHz      | May degrade |

### Bottleneck Analysis

**Baseline bottleneck**: Memory port conflicts (II=16)  
**Pipelined bottleneck**: Likely memory bandwidth or critical path

With II≈1, the kernel will:
- Consume **32 DSPs per cycle** for parallel multiplications
- Require **32 reads from A + 32 reads from B** per cycle
- May be limited by **BRAM read ports** or **routing congestion**

---

## Directory Structure

```
pipelined_32x32/
├── hls/
│   ├── src/
│   │   ├── matmul.cpp       # Optimized with pragmas
│   │   └── matmul.h         # SIZE=32 definition
│   └── tb/
│       └── matmul_tb.cpp    # PyTorch-verified testbench
├── scripts/
│   └── build.sh             # Automated build script
└── README.md                # This file
```

---

## Building & Testing

### Prerequisites

1. **Generate test vectors** (if not already done):
   ```bash
   cd ../../models/pytorch
   source ../../../../.garvvenv/bin/activate
   python generate_test_vectors.py --size 32
   ```

2. **Vitis HLS 2024.2** installed and in PATH

### Build Commands

```bash
cd scripts/

# Full build (C sim + synthesis)
chmod +x build.sh
./build.sh

# C simulation only (fast verification)
./build.sh -csim

# Synthesis only (skip simulation)
./build.sh -synth
```

### Interpreting Results

After synthesis, check:
- **`proj_matmul_pipelined_32x32/solution1/syn/report/matmul_csynth.rpt`**

Key metrics to analyze:
1. **II achieved**: Is it close to 1? If not, check for dependencies
2. **DSP count**: Should be 50-100 (vs baseline 8)
3. **BRAM count**: Should be 50-80 blocks (vs baseline 6)
4. **Fmax**: May drop due to longer critical path (acceptable if >50 MHz)
5. **Latency**: Total cycles (should be ~5000-10000 for 32×32)

---

## Learning Objectives

### What This Implementation Teaches

1. **Explicit vs Implicit Optimization**
   - Baseline: HLS auto-optimizes without pragmas
   - Pipelined: Manual pragmas give fine-grained control

2. **II's Impact on Throughput**
   - II=16 → 16 cycles between iterations → low throughput
   - II=1 → 1 cycle between iterations → 16× higher throughput

3. **Memory-Compute Tradeoff**
   - More parallelism (lower II) requires more memory bandwidth
   - Array partitioning creates parallel ports but uses more BRAM

4. **Unrolling and DSP Usage**
   - `UNROLL factor=N` instantiates N copies of loop body
   - Each copy computes in parallel → N× DSP usage

5. **Local Buffers for Performance**
   - DRAM access is slow (hundreds of cycles latency)
   - BRAM access is fast (single cycle)
   - Copy to local buffers enables high II

---

## Next Steps

### After Analyzing This Implementation

1. **Compare to baseline** in [RESULTS_LOG.md](../../RESULTS_LOG.md)
   - Did we achieve II≈1?
   - What's the DSP/BRAM cost?
   - Is memory bandwidth an issue?

2. **Investigate bottlenecks**
   - If II>1: Check schedule viewer for dependencies
   - If Fmax low: Check timing report for critical path
   - If DSP<expected: Check if operations fused/optimized

3. **Move to tiled 64×64**
   - 64×64 won't fit in BRAM (4 KB × 3 = 12 KB)
   - Tiling reuses on-chip buffers for larger matrices
   - Reduces external memory transfers

---

## Common Issues

### C Simulation Fails
- **Symptom**: "Cannot open test_vectors_32/A.dat"
- **Fix**: Run `python generate_test_vectors.py --size 32` first

### Synthesis Warnings About II
- **Symptom**: "Failed to achieve target II=1, achieved II=4"
- **Cause**: Memory port conflicts or data dependencies
- **Fix**: Increase array partition factor or adjust loop structure

### High Resource Usage
- **Symptom**: "BRAM usage: 85% of device"
- **Expected**: Pipelined version uses ~10× more BRAM than baseline
- **If excessive**: Reduce partition factor or use cyclic instead of complete

### Low Fmax
- **Symptom**: "Estimated Fmax: 50 MHz (vs 137 MHz baseline)"
- **Cause**: Longer critical path from parallel adder tree
- **Acceptable**: As long as >50 MHz, throughput gains offset frequency drop

---

## References

- **Baseline 16×16**: [../baseline_16x16/README.md](../baseline_16x16/README.md)
- **HLS Concepts**: [../../docs/hls_concepts.md](../../docs/hls_concepts.md)
- **Results Log**: [../../RESULTS_LOG.md](../../RESULTS_LOG.md)
