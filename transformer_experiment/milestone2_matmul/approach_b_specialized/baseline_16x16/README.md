# Baseline 16×16 INT8 Matrix Multiplication

## Overview
This is the **foundation** for all transformer compute. A simple, unoptimized implementation that establishes correctness and baseline performance metrics.

## Purpose
1. **Functional Correctness**: Verify the algorithm works
2. **Baseline Metrics**: Establish reference for measuring optimization gains
3. **Learning Platform**: Understand HLS basics before adding complexity

## Design Details

### Algorithm
Standard triple-nested loop matrix multiplication:
```
C[M×N] = A[M×K] × B[K×N]

for i in 0..M:      # Rows of A
  for j in 0..N:    # Cols of B
    sum = 0
    for k in 0..K:  # Dot product
      sum += A[i,k] * B[k,j]
    C[i,j] = sum
```

### Data Types
- **Input**: INT8 (-128 to 127)
  - Quantized weights and activations
  - Common in ML inference for efficiency
- **Output**: INT32
  - Prevents overflow during accumulation
  - Safe for up to K=16 multiplications
  - Max accumulation: 128 × 128 × 16 = 262,144 < 2³¹

### Memory Layout
**Row-major order** (C-style):
- A[i,k] → index: `i*K + k`
- B[k,j] → index: `k*N + j`  
- C[i,j] → index: `i*N + j`

### Interface
- **m_axi**: AXI Master for DDR memory access
  - 3 separate bundles (gmem0, gmem1, gmem2) for A, B, C
  - Allows concurrent memory access
- **s_axilite**: AXI-Lite slave for CPU control
  - Start/stop signals
  - Address configuration

## Performance Expectations

### Latency
**Theoretical**: M × N × K = 16 × 16 × 16 = **4,096 cycles**
- One MAC (multiply-accumulate) per cycle
- Plus overhead for memory access and control

**Actual**: Likely 5,000-6,000 cycles
- Memory latency
- Loop overhead
- Interface handshaking

### Throughput
Very low in baseline:
- Cannot start new computation until previous completes
- **Initiation Interval (II)**: Entire latency

### Resource Usage
Minimal (no parallelism):
- **DSPs**: 1-2 (for multiplication)
- **BRAMs**: Minimal (arrays may be in LUTRAM)
- **LUTs**: Low (control logic only)
- **FFs**: Low

## How to Build & Test

### Step 1: Generate Test Vectors
```bash
cd ../../models/pytorch
source /home/mlda/Desktop/Garv/.garvvenv/bin/activate
python generate_test_vectors.py --size 16
```

This creates:
- `test_vectors/A_16x16.dat` - Input matrix A
- `test_vectors/B_16x16.dat` - Input matrix B
- `test_vectors/C_golden_16x16.dat` - Expected output

### Step 2: Run HLS Build
```bash
cd ../approach_b_specialized/baseline_16x16/scripts
vitis_hls -f build_matmul.tcl
```

### Step 3: Check Results
**C Simulation Output**:
```
==========================================
16x16 INT8 MatMul Testbench
==========================================

========================================
Test 1: Simple Known Values
========================================
PASS: Simple test completed

========================================
Test 2: PyTorch Golden Vectors
========================================
PASS: All 256 elements match golden reference

==========================================
Test Summary: 2/2 passed
==========================================
```

**Synthesis Report**:
```bash
cat matmul_baseline_16x16/solution1/syn/report/matmul_csynth.rpt
```

Look for:
- **Latency**: Cycles to complete one matmul
- **DSP Usage**: Number of DSP blocks used
- **BRAM Usage**: On-chip memory consumed
- **Fmax**: Maximum achievable clock frequency

## Key Concepts Demonstrated

### 1. Loop Nesting
Three nested loops with different purposes:
- **Outer (i)**: Spatial - iterates rows
- **Middle (j)**: Spatial - iterates columns  
- **Inner (k)**: Temporal - accumulation over time

### 2. Memory Access Patterns
- **A**: Row-wise access (sequential per i)
- **B**: Column-wise access (strided, cache-unfriendly)
- **C**: Write-once per (i,j) location

### 3. Accumulation
- Requires **local variable** (`sum`)
- Cannot write to C[i,j] until accumulation complete
- Creates **data dependency** preventing parallelism

## Limitations (Why We Need Optimization)

### ❌ No Pipelining
Each MAC operation waits for previous to complete.

### ❌ No Parallelism
Only one multiplication per cycle.

### ❌ Poor Memory Efficiency
- B has strided access (jumps by N each iteration)
- No data reuse
- Memory bandwidth bottleneck

### ❌ Cannot Handle Larger Matrices
Fixed 16×16 size, no tiling.

## What's Next?

This baseline teaches:
1. ✅ Matrix multiplication works in HLS
2. ✅ INT8 arithmetic is correct
3. ✅ Testbench infrastructure is solid

Next implementations will optimize:
1. **Pipelined 32×32**: Add pipeline pragmas for throughput
2. **Tiled 64×64**: Break large matrices into tiles
3. **Streaming 128×128**: Use AXI Stream for continuous flow

Each adds complexity but improves performance!

## Files
```
baseline_16x16/
├── hls/
│   ├── src/
│   │   ├── matmul.cpp        # Implementation
│   │   └── matmul.h          # Interface
│   └── tb/
│       └── matmul_tb.cpp     # Testbench
├── scripts/
│   └── build_matmul.tcl      # Build script
└── README.md                 # This file
```

## References
- [Vitis HLS User Guide (UG1399)](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls)
- [HLS Optimization Methodology](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls/Optimization-Methodology)
