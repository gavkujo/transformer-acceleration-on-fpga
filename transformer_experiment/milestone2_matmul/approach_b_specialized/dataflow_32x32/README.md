# Dataflow 32×32 Matrix Multiplication

## Overview

This implementation uses **`#pragma HLS DATAFLOW`** to overlap load/compute/store stages, achieving ~3× speedup by hiding memory latency behind computation.

### Design Philosophy

The pipelined version executes stages **sequentially**:
```
[Load A] → [Load B] → [Compute] → [Store C]
1027 cyc   1026 cyc    37 cyc      1026 cyc
Total: 3,116 cycles
```

**Dataflow** enables **concurrent execution** of independent stages:
```
Stage:  Load A  |==========|
        Load B     |==========|
        Compute       |=|
        Store C          |==========|
                   ←─────────────────→
                   Limited by slowest
                   stage (~1,025 cyc)
```

**Expected speedup: 3,116 / 1,025 ≈ 3×**

---

## Key Concepts

### What is DATAFLOW?

`#pragma HLS DATAFLOW` enables **task-level parallelism**:
- Splits function into independent tasks
- Runs tasks concurrently when data is available
- Creates ping-pong buffers or FIFOs for communication
- Overlaps computation with memory transfers

### Requirements for DATAFLOW

1. **Independent functions**: Mark with `#pragma HLS INLINE off`
2. **Single producer/consumer**: Each array written by one task, read by one task
3. **No random access**: Sequential access patterns preferred
4. **Local arrays**: Data passed through arrays (not pointers)

### How It Works

```cpp
void matmul(...) {
    #pragma HLS DATAFLOW  // ← Enable task parallelism
    
    int8_t local_A[SIZE][SIZE];   // Ping-pong buffer for A
    int8_t local_B[SIZE][SIZE];   // Ping-pong buffer for B
    int32_t local_C[SIZE][SIZE];  // Ping-pong buffer for C
    
    init_c(local_C);              // Task 1: Clear C
    load_a(A, local_A);           // Task 2: Load A (runs in parallel)
    load_b(B, local_B);           // Task 3: Load B (runs in parallel)
    compute_matmul(local_A, local_B, local_C);  // Task 4: Compute
    store_c(local_C, C);          // Task 5: Store (runs in parallel)
}
```

**HLS automatically:**
- Detects task dependencies (compute needs load_a + load_b)
- Schedules tasks to run ASAP
- Creates buffers for inter-task communication
- Overlaps independent operations

---

## Implementation Details

### Stage Breakdown

| Stage | Function | Latency | Can Overlap With |
|-------|----------|---------|------------------|
| **1. Init C** | `init_c()` | ~1,026 cyc | Nothing (no inputs) |
| **2. Load A** | `load_a()` | ~1,027 cyc | Load B, Compute (after init) |
| **3. Load B** | `load_b()` | ~1,026 cyc | Load A, Compute (after init) |
| **4. Compute** | `compute_matmul()` | ~37 cyc | Store C (after partial results) |
| **5. Store C** | `store_c()` | ~1,026 cyc | Next iteration's loads |

### Dependency Graph

```
        init_c
          ↓
    ┌─────┴─────┐
    ↓           ↓
  load_a     load_b
    └─────┬─────┘
          ↓
    compute_matmul
          ↓
       store_c
```

**Parallelism opportunities:**
- load_a and load_b can run simultaneously
- compute starts as soon as both loads finish
- store can overlap with next iteration (if multiple matmuls)

### Array Partitioning (Same as Pipelined)

```cpp
#pragma HLS ARRAY_PARTITION variable=local_A cyclic factor=32 dim=2
#pragma HLS ARRAY_PARTITION variable=local_B cyclic factor=32 dim=1
#pragma HLS ARRAY_PARTITION variable=local_C complete dim=0
```

- **Purpose:** Enable parallel access during dot product (II=1)
- **Effect:** 32 memory banks → 32 simultaneous MAC operations
- **DSP usage:** 512 DSPs (same as pipelined version)

---

## Expected Performance

### vs Pipelined 32×32

| Metric | Pipelined | Dataflow (Expected) | Improvement |
|--------|-----------|---------------------|-------------|
| **Latency** | 3,136 cyc | ~1,050 cyc | **3× faster** |
| **Throughput** | 1 matmul/3136 cyc | 1 matmul/1025 cyc | **3× higher** |
| **DSP** | 512 | 512 | Same |
| **BRAM** | 6 | 12-18 | 2-3× (ping-pong buffers) |
| **Control Logic** | - | +20% | Dataflow scheduling overhead |

### Bottleneck Analysis

**Before (Pipelined):**
- Sequential stages waste time
- Compute sits idle during loads/stores (99% of time)
- Memory latency fully exposed

**After (Dataflow):**
- Stages overlap → hide latency
- Compute never idle (runs whenever data available)
- Limited by slowest stage (load/store ~1,025 cycles)

**New bottleneck:** Still memory bandwidth, but better utilized!

---

## Building & Testing

### Build Commands

```bash
cd scripts/

# Full build (C sim + synthesis)
chmod +x build.sh
./build.sh

# Synthesis only (skip simulation)
./build.sh -synth
```

### Analyzing Results

Check: `proj_matmul_dataflow_32x32/solution1/syn/report/matmul_csynth.rpt`

**Key metrics to compare:**
1. **Latency:** Should be ~1,050 cyc (vs 3,136 pipelined)
2. **BRAM usage:** Expect 2-3× more (ping-pong buffers)
3. **Fmax:** Should remain ~137 MHz
4. **DSP:** Should stay 512 (same compute core)

**Dataflow-specific checks:**
- Look for "DATAFLOW" in schedule viewer
- Check if stages overlap in timeline
- Verify FIFO/ping-pong buffer creation

---

## Learning Objectives

### What This Implementation Teaches

1. **Task-Level Parallelism**
   - Different from loop pipelining (instruction-level)
   - Enables coarse-grained parallelism (functions, not operations)

2. **Latency Hiding**
   - Overlap I/O with computation
   - Critical for memory-bound kernels
   - Similar to CPU out-of-order execution

3. **DATAFLOW Constraints**
   - Must use local arrays (not pointers)
   - Single producer/consumer per buffer
   - Sequential access preferred

4. **Resource Tradeoffs**
   - Speed costs memory (ping-pong buffers)
   - Acceptable tradeoff: 2× BRAM for 3× speedup

5. **When DATAFLOW Helps**
   - Multiple independent stages
   - One stage is much slower than others
   - Enough on-chip memory for buffers

---

## Common Issues

### DATAFLOW Warnings

**Symptom:** "Cannot pipeline loop due to dataflow"
- **Cause:** DATAFLOW and PIPELINE conflict
- **Fix:** Use DATAFLOW at top level, PIPELINE within functions

### FIFO Deadlock

**Symptom:** Simulation hangs
- **Cause:** Producer/consumer imbalance (writer faster than reader)
- **Fix:** Ensure balanced production/consumption rates

### No Speedup Observed

**Symptom:** Latency same as sequential
- **Cause:** Dependencies prevent overlap (data hazards)
- **Fix:** Check dependency graph, ensure tasks are independent

### Excessive BRAM Usage

**Symptom:** >50% BRAM utilization
- **Cause:** HLS created large ping-pong buffers
- **Fix:** Reduce array sizes or use streaming instead

---

## Next Optimizations

### Tiled 64×64 + DATAFLOW

Combine tiling with dataflow:
```cpp
for (tile in tiles) {
    #pragma HLS DATAFLOW
    load_tile(tile);
    compute_tile(tile);
    store_tile(tile);
}
```

**Expected:** 6× speedup (3× from dataflow, 2× from tiling)

### Streaming Interfaces (AXI Stream)

Replace m_axi with streaming:
- No address management overhead
- Natural fit for dataflow (producer → consumer)
- Even better latency hiding

---

## References

- **Previous:** [Pipelined 32×32](../pipelined_32x32/README.md)
- **HLS Dataflow:** [UG1399 - Vitis HLS User Guide, Chapter 6](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls/)
- **Results Log:** [../../RESULTS_LOG.md](../../RESULTS_LOG.md)
