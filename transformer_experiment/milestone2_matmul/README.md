# Milestone 2: Controlled Compute Primitive (MatMul)

## Goal
Build a deterministic, optimized INT8 matrix multiplication kernel - the foundational operation for transformer inference.

## Why MatMul Matters for Transformers

Every transformer layer performs matrix multiplications:
- **Q, K, V projections**: Input × Weight matrices
- **Attention scores**: Q × Kᵀ
- **Attention output**: Attention × V
- **Feed-forward**: 2 dense layers = 2 matmuls per token

**Rule of thumb**: A single transformer layer does ~4-6 matmuls per forward pass.

## Milestone Structure

We're exploring **TWO approaches** to learn different optimization strategies:

### Approach A: Flexible Parameterized (Coming Later)
One unified design that handles multiple sizes:
- Parameterized dimensions
- Runtime configurable (within hardware limits)
- Trade flexibility for complexity

### Approach B: Specialized Implementations (Current)
Multiple optimized versions for different scenarios:
- **Baseline 16×16**: Establish correctness, measure reference performance
- **Pipelined 32×32**: Add loop pipelining for throughput
- **Tiled 64×64**: Memory hierarchy for larger matrices
- **Streaming 128×128**: AXI Stream for continuous dataflow

**Why both?** Different deployment scenarios favor different approaches. This teaches you the tradeoff space.

## Status

| Implementation | Status | Purpose |
|---------------|--------|---------|
| Baseline 16×16 | ✅ Ready | Functional correctness, baseline metrics |
| Pipelined 32×32 | 🔲 TODO | Learn loop pipelining pragmas |
| Tiled 64×64 | 🔲 TODO | Memory hierarchy, BRAM management |
| Streaming 128×128 | 🔲 TODO | AXI Stream, dataflow |
| Flexible (Approach A) | 🔲 Future | Unified parameterized design |

## Quick Start - Baseline 16×16

### 1. Generate Test Vectors
```bash
cd models/pytorch
source /home/mlda/Desktop/Garv/.garvvenv/bin/activate
python generate_test_vectors.py --size 16
```

### 2. Build & Test
```bash
cd ../approach_b_specialized/baseline_16x16/scripts
vitis_hls -f build_matmul.tcl
```

### 3. Check Results
```bash
cat matmul_baseline_16x16/solution1/syn/report/matmul_csynth.rpt
```

## Key Concepts

### INT8 Quantization
- **Why**: 4× smaller than FP32, faster inference
- **Range**: -128 to 127
- **Accumulation**: Use INT32 to prevent overflow
- **PyTorch**: `torch.int8` and `torch.matmul()`

### HLS Optimization Techniques

#### 1. **Loop Pipelining**
Overlap iterations for throughput:
```cpp
#pragma HLS PIPELINE II=1
```
- **II (Initiation Interval)**: Cycles between starting new iterations
- **Goal**: II=1 means new iteration every cycle

#### 2. **Loop Unrolling**
Execute multiple iterations in parallel:
```cpp
#pragma HLS UNROLL factor=4
```
- Increases parallelism (uses more DSPs)
- Trade resources for speed

#### 3. **Array Partitioning**
Split arrays for parallel access:
```cpp
#pragma HLS ARRAY_PARTITION variable=A cyclic factor=4
```
- Overcome memory port limitations
- Enable parallel reads/writes

#### 4. **Tiling**
Break large matrices into manageable chunks:
```
For 64×64 matrix with 16×16 tiles:
  - Process 16 tiles sequentially
  - Each tile fits in BRAM
  - Enables larger-than-memory computation
```

#### 5. **Dataflow**
Pipeline between functions:
```cpp
#pragma HLS DATAFLOW
```
- Overlap execution of different stages
- Increase overall throughput

### Memory Hierarchy

**KR260 Memory**:
- **Registers/LUTs**: Fastest, smallest (~100KB)
- **BRAM**: On-chip, fast, limited (~630KB)
- **URAM**: Ultra RAM, larger blocks (~1MB)
- **DDR**: Off-chip, large, slower (~4GB)

**Strategy**:
- Keep working set in BRAM
- Stream data from DDR
- Reuse data when possible

## Performance Metrics

### Latency
Time to complete one matmul:
- Measured in **clock cycles**
- Lower is better for single operations

### Throughput
Operations per second:
- Related to **Initiation Interval (II)**
- Important for continuous streaming

### Resource Utilization
- **DSPs**: Math operations (multiply-accumulate)
- **BRAMs**: On-chip memory
- **LUTs/FFs**: Logic and control
- **Goal**: Balance resources for target performance

### DSP Efficiency
```
DSP Utilization = (Actual DSPs Used) / (Theoretical Min)
Theoretical Min = (M × N × K) / Latency

Example for 16×16:
- Theoretical: 4096 MACs
- If Latency = 4096 cycles → Need 1 DSP
- If Latency = 256 cycles → Need 16 DSPs
```

## Testing Strategy

### 1. Correctness
Compare HLS output with PyTorch golden reference:
```python
C_golden = torch.matmul(A.to(torch.int32), B.to(torch.int32))
```

### 2. Numerical Accuracy
INT8 arithmetic should be **bit-exact**:
- No floating-point rounding
- Deterministic results
- Perfect match expected

### 3. Edge Cases
- Zero matrices
- Identity matrices
- Maximum/minimum values
- Different matrix sizes

### 4. Performance
- Latency (cycles)
- Throughput (ops/sec)
- Resource usage (DSP, BRAM, LUT)
- Power consumption (watts)

## Directory Structure

```
milestone2_matmul/
├── docs/
│   ├── design_comparison.md          # Compare approaches
│   └── hls_concepts.md                # Deep dive into HLS concepts
├── models/
│   └── pytorch/
│       ├── generate_test_vectors.py   # Generate golden references
│       └── test_vectors/              # Generated .dat files
├── approach_b_specialized/
│   ├── baseline_16x16/                # ← START HERE
│   │   ├── hls/src/                   # Source code
│   │   ├── hls/tb/                    # Testbench
│   │   ├── scripts/                   # Build scripts
│   │   └── README.md
│   ├── pipelined_32x32/               # Next: pipelining
│   ├── tiled_64x64/                   # Next: tiling
│   ├── streaming_128x128/             # Next: streaming
│   └── README.md
├── approach_a_flexible/               # Future: unified design
└── README.md                          # This file
```

## Learning Path

### Phase 1: Baseline (Current)
**Goal**: Get it working
- ✅ Understand algorithm
- ✅ Verify correctness
- ✅ Measure baseline performance

**Skills**:
- HLS basics
- Interface pragmas
- C simulation
- Testbench design

### Phase 2: Pipelining (Next)
**Goal**: Improve throughput
- Add PIPELINE pragmas
- Understand II and latency
- Measure speedup

**Skills**:
- Loop pipelining
- Data dependencies
- Resource tradeoffs

### Phase 3: Tiling
**Goal**: Scale to larger matrices
- Implement tiling algorithm
- Manage BRAM efficiently
- Handle arbitrary sizes

**Skills**:
- Memory hierarchy
- Buffer management
- Control logic

### Phase 4: Streaming
**Goal**: Continuous operation
- AXI Stream interfaces
- Producer-consumer pattern
- Dataflow optimization

**Skills**:
- Streaming protocols
- FIFO sizing
- Dataflow pragma

## Next Steps

1. **Build baseline** (current):
   ```bash
   cd approach_b_specialized/baseline_16x16/scripts
   vitis_hls -f build_matmul.tcl
   ```

2. **Analyze results**:
   - Check synthesis report
   - Understand resource usage
   - Measure latency

3. **Move to pipelined**:
   - Copy baseline as template
   - Add optimization pragmas
   - Compare performance

## Resources

### Documentation
- [Vitis HLS User Guide](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls)
- [HLS Pragmas Reference](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls/HLS-Pragmas)
- [Optimization Techniques](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls/Optimizing-for-Throughput)

### Examples
- [Xilinx HLS Examples](https://github.com/Xilinx/Vitis-HLS-Introductory-Examples)
- [FINN ML Library](https://github.com/Xilinx/finn)

### Papers
- *"Efficient Neural Network Deployment"* - Quantization techniques
- *"FPGA Acceleration of Neural Networks"* - Architecture patterns

---

**Remember**: Start simple (baseline), measure, optimize iteratively. Don't over-engineer too early!
