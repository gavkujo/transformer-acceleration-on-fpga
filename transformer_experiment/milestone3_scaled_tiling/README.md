# Milestone 3: Scaled MatMul + Tiling

**Status**: ✅ Complete (February 22, 2026)  
**Prerequisites**: Milestone 2 (basic matmul primitive)

---

## Overview

This milestone scales the matmul primitive from Milestone 2 to handle larger matrices using **tiling/blocking** techniques. The goal is to prove that the compute kernel can be reused efficiently while managing memory constraints.

## Goals Achieved ✅

1. **Parameterized Dimensions**
   - SIZE and TILE_SIZE as compile-time constants
   - Generic tiling framework works for any size

2. **Tiled Versions for Larger Matrices**
   - 64×64 using 2×2 tile grid (4 tile operations)
   - 128×128 using 4×4 tile grid (64 tile operations)
   - Reuses optimized 32×32 kernel from Milestone 2

3. **Controlled BRAM Usage**
   - Maintained 6 BRAM across all implementations
   - Only AXI interface buffers, no excessive buffering

4. **Clean Resource Scaling**
   - DSP maintained: 544-550 across sizes
   - Logic scales predictably: +50% for 4× problem size
   - Timing maintained: 136.99 MHz Fmax

---

## Implementations

### 1. Tiled 64×64 (Uncached) ✅ **PRIMARY APPROACH**

**Location:** `tiled_64x64/`

**Design:**
- 2×2 tile grid (4 tile multiplications per output)
- Reuses 32×32 pipelined kernel
- Direct array access (no caching)

**Performance:**
- **16,881 cycles** (0.169 ms @ 100 MHz)
- **4.12 cyc/element** (35% overhead vs pipelined 32×32)
- **550 DSPs** (compute kernel fully utilized)
- **98.2% time in memory transfers** (memory-bound)

**Verdict:** ✅ **Winner** - Proven scalable with acceptable overhead

---

### 2. Tiled 64×64 Cached ❌ **FAILED EXPERIMENT**

**Location:** `tiled_64x64_cached/`

**Attempted Optimization:**
- Cache loaded tiles to eliminate 50% redundant memory traffic
- Store A/B tiles in indexed arrays for reuse

**Results:**
- **16,695 cycles** (1% faster)
- **17 DSPs** (97% reduction!) ❌
- **Compute: 1,030 cyc/tile** (27× slower than uncached)

**Root Cause:**
```cpp
A_cache[ti][tk][i][j]  // Indirect indexing with runtime indices
```
- HLS cannot infer array partition structure through runtime indexing
- `#pragma HLS ARRAY_PARTITION` ignored → no parallelism
- Memory improvement negated by compute collapse

**Lesson:** ❌ Indirect array access breaks HLS optimization. Stick to direct indexing.

---

### 3. Tiled 64×64 Dataflow ❌ **FAILED EXPERIMENT**

**Location:** `tiled_64x64_dataflow/`

**Attempted Optimization:**
- `#pragma HLS DATAFLOW` to overlap tile operations
- Separate functions for load/compute/store

**Results:**
- **20,869 cycles** (24% slower)
- **20 DSPs** (96% reduction!)
- Multiple II violations and DATAFLOW warnings

**Root Cause:**
- Coarse-grain dataflow (tile-level) incompatible with HLS
- Functions pass large arrays (32×32) → no overlap benefit
- HLS DATAFLOW optimized for fine-grain streaming, not bulk transfers

**Lesson:** ❌ DATAFLOW needs proper granularity. Tile-level blocking incompatible.

---

### 4. Tiled 128×128 ⚠️ **SCALING LIMIT IDENTIFIED**

**Location:** `tiled_128x128/`

**Design:**
- 4×4 tile grid (64 tile multiplications)
- Same 32×32 kernel, 4× tile reuse per dimension

**Performance:**
- **86,057 cycles** (0.861 ms @ 100 MHz)
- **5.25 cyc/element** (72% overhead vs optimal)
- **544 DSPs** (compute kernel maintained)
- **97.2% time in memory** (bottleneck worsening)

**Key Finding:**
- Each tile operation: 1,077 cycles (only 38 cycles compute!)
- 64 operations × 1,077 = 68,928 cycles overhead
- **28× more time managing tiles than computing**

**Verdict:** ⚠️ Tiling doesn't scale efficiently beyond 64×64

---

## Performance Summary

| Implementation | Size | Latency | Cyc/Elem | Overhead | Status |
|----------------|------|---------|----------|----------|--------|
| Tiled 64×64 | 64×64 | 16,881 | **4.12** | +35% | ✅ Efficient |
| ~~Cached 64×64~~ | ~~64×64~~ | ~~16,695~~ | ~~4.08~~ | ~~+33%~~ | ~~❌ Compute collapse~~ |
| ~~Dataflow 64×64~~ | ~~64×64~~ | ~~20,869~~ | ~~5.09~~ | ~~+66%~~ | ~~❌ Overhead increase~~ |
| Tiled 128×128 | 128×128 | 86,057 | **5.25** | +72% | ⚠️ Degrading |

**Baseline:** Pipelined 32×32 = 3.06 cyc/elem (0% overhead)

---

## Architectural Conclusions

### ✅ What Works: Uncached Tiling (64×64)

**Strengths:**
- 35% overhead acceptable for 4× problem size
- Maintains compute kernel efficiency (550 DSPs)
- Simple, predictable behavior
- Sufficient for attention head implementation (Milestone 4)

**Use Cases:**
- Matrices 32×32 to 64×64
- Applications tolerating memory-bound behavior
- Resource-constrained designs

### ❌ What Doesn't Work

**1. Tile Caching:**
- Indirect indexing breaks array partitioning
- Memory gains negated by compute loss
- Not worth the complexity

**2. Coarse Dataflow:**
- Tile-level dataflow adds overhead
- HLS optimized for fine-grain streaming
- Wrong granularity for this problem

**3. Scaling Beyond 128×128:**
- Overhead compounds: 35% → 72% → 100%+
- Memory bottleneck dominates (97%+ time)
- Tile orchestration overhead exceeds compute time

### 🔄 Path Forward: Streaming Architecture

For matrices 128×128+, tiling is insufficient. **Migrate to streaming systolic array in Milestone 5:**

- Element-wise dataflow (not tile-level)
- AXI Stream interfaces
- Continuous data pumping
- Expected: 1.0-1.5 cyc/elem regardless of size

See **[../milestone5_streaming/STREAMING_MATMUL_DESIGN.md](../milestone5_streaming/STREAMING_MATMUL_DESIGN.md)** for complete architecture specification.

---

## Quick Start

**Synthesize tiled 64×64 (recommended):**
```bash
cd tiled_64x64/scripts
./build.sh -synth
```

**Synthesize 128×128 (scaling test):**
```bash
cd tiled_128x128/scripts
./build.sh -synth
```

**View synthesis reports:**
```bash
# For 64×64
cat tiled_64x64/scripts/proj_matmul_tiled_64x64/solution1/syn/report/matmul_csynth.rpt

# For 128×128
cat tiled_128x128/scripts/proj_matmul_tiled_128x128/solution1/syn/report/matmul_csynth.rpt
```

---

## Directory Structure

```
milestone3_scaled_tiling/
├── README.md                    # This file
├── tiled_64x64/                 # ✅ Primary approach (winner)
│   ├── hls/
│   │   ├── src/
│   │   │   ├── matmul.cpp      # 2×2 tile grid implementation
│   │   │   └── matmul.h        # SIZE=64, TILE_SIZE=32
│   │   └── tb/
│   │       └── matmul_tb.cpp   # Testbench with 64×64 vectors
│   ├── scripts/
│   │   ├── build.sh
│   │   └── proj_matmul_tiled_64x64/  # Synthesis results
│   └── test_vectors_64/        # Symlinks to PyTorch golden reference
│
├── tiled_64x64_cached/          # ❌ Failed: Indirect indexing
│   ├── hls/
│   └── scripts/
│
├── tiled_64x64_dataflow/        # ❌ Failed: Coarse dataflow
│   ├── hls/
│   └── scripts/
│
└── tiled_128x128/               # ⚠️ Scaling limit identified
    ├── hls/
    ├── scripts/
    └── test_vectors_128/
```

---

## Test Vectors

Test vectors are generated by PyTorch and shared across milestones:

**Location:** `../milestone2_matmul/models/pytorch/test_vectors/`

**Available:**
- `A_64x64.dat`, `B_64x64.dat`, `C_golden_64x64.dat`
- `A_128x128.dat`, `B_128x128.dat`, `C_golden_128x128.dat`

**Generate new vectors:**
```bash
cd ../milestone2_matmul/models/pytorch
python generate_test_vectors.py --size 64
python generate_test_vectors.py --size 128
```

---

## Key Learnings

1. **Tiling scales efficiently up to 64×64**
   - 35% overhead acceptable
   - Memory-bound but compute maintained

2. **HLS optimization constraints are real**
   - Indirect indexing breaks array partitioning
   - Coarse-grain dataflow adds overhead
   - Direct access mandatory for performance

3. **Empirical testing reveals limits**
   - 128×128: 72% overhead (degrading)
   - Projected 256×256: >100% overhead
   - Data-driven decision: streaming required

4. **Simple is better**
   - Uncached tiling (simple) beats cached (complex)
   - Explicit loops beat dataflow for this pattern
   - Maintainability matters

---

## Next Steps

**Immediate (Milestone 4):**
- Use tiled 64×64 for attention head implementation
- Q×K^T and Attn×V are perfect for this size
- Proven efficient, predictable behavior

**Future (Milestone 5):**
- Implement streaming systolic array
- Target 128×128+ with constant efficiency
- Full redesign with AXI Stream interfaces

---

**Milestone Complete:** February 22, 2026  
**Status:** Ready for Milestone 4 (Attention Head)

For detailed analysis and cross-implementation comparison, see:
**[../milestone2_matmul/RESULTS_LOG.md](../milestone2_matmul/RESULTS_LOG.md)**
